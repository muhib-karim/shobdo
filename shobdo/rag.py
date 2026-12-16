"""Zero-dependency Hybrid Bangla/Banglish/English RAG engine (BM25 + Dense MRL + 1-bit Binary + RRF).

License: Apache-2.0
Zero top-level heavy dependencies: works in pure Python 3.10+ with JSON or SQLite persistence.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any

from shobdo_embed.model import (
    cosine_similarity,
    hamming_similarity,
    normalize_embed_text,
    pack_binary_embedding,
    truncate_and_normalize,
)
from shobdo_embed.runtime import EmbedONNX

_BM25_WORD_RE = re.compile(r"[A-Za-z0-9_\u0980-\u09ff]+")
_RAG_SCHEMA_VERSION = 1


def _sanitize_finite_json(obj: Any, *, path: str = "$") -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float not permitted in strict RAG JSON at {path}: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite_json(v, path=f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite_json(v, path=f"{path}[{i}]") for i, v in enumerate(obj)]
    raise TypeError(f"Unsupported metadata type for strict RAG JSON at {path}: {type(obj).__name__}")


def _tokenize_bm25_bangla(text: str) -> list[str]:
    """Extract Bangla/Banglish-normalized word tokens and compact stem tokens for BM25."""
    norm = normalize_embed_text(text)
    if not norm:
        return []
    words = _BM25_WORD_RE.findall(norm)
    tokens: list[str] = []
    for w in words:
        tokens.append(w)
        # Add 4-char Bangla prefix stem for common inflectional suffixes (e.g., ঢাকায় -> ঢাকা)
        if len(w) >= 5 and any("\u0980" <= ch <= "\u09ff" for ch in w):
            tokens.append(w[:4])
    return tokens


@dataclass
class _RAGDocument:
    doc_id: str
    text: str
    norm_text: str
    tokens: list[str]
    tf: dict[str, int]
    length: int
    embedding: list[float]
    binary_embedding: bytes
    metadata: dict[str, Any]


class _DualLoadDescriptor:
    """Allow `ShobdoRAGIndex.load(path)` on the class AND `idx.load(path)` on an instance."""

    def __init__(self, fn: Callable[..., ShobdoRAGIndex]) -> None:
        self.fn = fn

    def __get__(self, instance: ShobdoRAGIndex | None, owner: type[ShobdoRAGIndex]) -> Callable[..., ShobdoRAGIndex]:
        def _bound(path: str | Path, **kwargs: Any) -> ShobdoRAGIndex:
            return self.fn(owner, instance, path, **kwargs)

        return _bound


class ShobdoRAGIndex:
    """Hybrid Bangla/Banglish/English RAG retrieval index.

    Combines:
    - Bangla-normalized Okapi BM25 lexical scoring
    - `EmbedONNX` Matryoshka dense float cosine retrieval
    - Optional 1-bit binary Hamming shortlist pre-filtering
    - Reciprocal Rank Fusion (RRF) combining lexical + dense rankings
    - Zero-dependency strict-finite JSON and SQLite persistence
    """

    def __init__(
        self,
        *,
        embedder: EmbedONNX | None = None,
        reranker: Any | None = None,
        models_dir: str | Path | None = "web/models",
        threads: int = 1,
        dim: int = 384,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
        use_binary_shortlist: bool = False,
        binary_shortlist_multiplier: int = 4,
    ) -> None:
        self.embedder = embedder if embedder is not None else EmbedONNX(models_dir=models_dir, threads=threads)
        self.reranker = reranker
        self._models_dir = models_dir
        self._threads = int(threads)
        self.default_dim = int(dim)
        if self.default_dim not in self.embedder.config.mrl_dims:
            raise ValueError(
                f"dim={self.default_dim} not in embedder mrl_dims={self.embedder.config.mrl_dims}"
            )
        if float(k1) < 0.0 or not math.isfinite(float(k1)):
            raise ValueError(f"k1 must be finite >= 0, got {k1!r}")
        if not (0.0 <= float(b) <= 1.0):
            raise ValueError(f"b must lie in [0, 1], got {b!r}")
        if int(rrf_k) < 1:
            raise ValueError(f"rrf_k must be >= 1, got {rrf_k!r}")
        self.k1 = float(k1)
        self.b = float(b)
        self.rrf_k = int(rrf_k)
        self.use_binary_shortlist = bool(use_binary_shortlist)
        self.binary_shortlist_multiplier = max(1, int(binary_shortlist_multiplier))

        self._docs: list[_RAGDocument] = []
        self._id_to_idx: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._postings: dict[str, list[int]] = {}
        self._total_len: int = 0
        self._next_auto_id: int = 0
        self._vec_cache_len: int = -1
        self._vec_cache_np: Any = None
        self._bin_cache_np: Any = None

    def count(self) -> int:
        """Return number of indexed documents."""
        return len(self._docs)

    def __len__(self) -> int:
        return len(self._docs)

    def _invalidate_vector_caches(self) -> None:
        self._vec_cache_len = -1
        self._vec_cache_np = None
        self._bin_cache_np = None

    def _ensure_vector_caches(self) -> tuple[Any, Any] | None:
        n_docs = len(self._docs)
        if self._vec_cache_len == n_docs and self._vec_cache_np is not None:
            return self._vec_cache_np, self._bin_cache_np
        try:
            import numpy as np
        except ImportError:
            return None
        if n_docs == 0:
            dim = self.embedder.config.d_model
            self._vec_cache_np = np.empty((0, dim), dtype=np.float32)
            self._bin_cache_np = np.empty((0, (dim + 7) // 8), dtype=np.uint8)
        else:
            self._vec_cache_np = np.asarray([d.embedding for d in self._docs], dtype=np.float32)
            self._bin_cache_np = np.asarray(
                [np.frombuffer(d.binary_embedding, dtype=np.uint8) for d in self._docs],
                dtype=np.uint8,
            )
        self._vec_cache_len = n_docs
        return self._vec_cache_np, self._bin_cache_np

    def _rebuild_lexical_index(self) -> None:
        self._invalidate_vector_caches()
        self._id_to_idx = {}
        self._df = Counter()
        self._postings = {}
        self._total_len = 0
        for idx, doc in enumerate(self._docs):
            self._id_to_idx[doc.doc_id] = idx
            self._total_len += doc.length
            for term in doc.tf:
                self._df[term] += 1
                self._postings.setdefault(term, []).append(idx)

    def _coerce_doc_input(self, raw: Any) -> tuple[str, str, dict[str, Any], list[float] | None]:
        if isinstance(raw, str):
            doc_id = f"doc_{self._next_auto_id}"
            self._next_auto_id += 1
            return doc_id, raw, {}, None
        if isinstance(raw, dict):
            text_val = raw.get("text")
            if text_val is None:
                text_val = raw.get("content")
            if text_val is None:
                text_val = raw.get("body")
            if text_val is None:
                raise ValueError("Document dict must include a 'text', 'content', or 'body' field")
            text = str(text_val)
            if "id" in raw and raw["id"] is not None:
                doc_id = str(raw["id"])
            else:
                doc_id = f"doc_{self._next_auto_id}"
                self._next_auto_id += 1

            meta_raw = raw.get("metadata")
            meta: dict[str, Any] = dict(meta_raw) if isinstance(meta_raw, dict) else {}
            for k, v in raw.items():
                if k not in ("id", "text", "content", "body", "metadata", "embedding"):
                    meta[str(k)] = v
            safe_meta = _sanitize_finite_json(meta)

            pre_emb = raw.get("embedding")
            emb_list: list[float] | None = None
            if pre_emb is not None:
                emb_list = truncate_and_normalize(pre_emb, self.embedder.config.d_model)
            return doc_id, text, safe_meta, emb_list
        raise TypeError(f"Expected str or dict document, got {type(raw).__name__}")

    def add_documents(self, docs: str | dict[str, Any] | Sequence[str | dict[str, Any]]) -> list[str]:
        """Index one or more documents (strings or dicts with `text`, optional `id`/`metadata`)."""
        items: Sequence[Any]
        if isinstance(docs, (str, dict)):
            items = [docs]
        else:
            items = list(docs)
        if not items:
            return []

        parsed = [self._coerce_doc_input(item) for item in items]
        need_encode_indices = [i for i, (_, _, _, emb) in enumerate(parsed) if emb is None]
        if need_encode_indices:
            texts_to_encode = [parsed[i][1] for i in need_encode_indices]
            encoded = self.embedder.encode_batch(
                texts_to_encode, dim=self.embedder.config.d_model, binary=False
            )
            for idx_pos, vec in zip(need_encode_indices, encoded):
                doc_id, text, meta, _ = parsed[idx_pos]
                parsed[idx_pos] = (doc_id, text, meta, [float(x) for x in vec])

        added_ids: list[str] = []
        replaced = False
        for doc_id, text, meta, emb_vec in parsed:
            assert emb_vec is not None
            norm_text = normalize_embed_text(text)
            tokens = _tokenize_bm25_bangla(text)
            tf = dict(Counter(tokens))
            bin_bytes = pack_binary_embedding(emb_vec, dim=self.embedder.config.d_model)
            assert isinstance(bin_bytes, bytes)
            doc_obj = _RAGDocument(
                doc_id=doc_id,
                text=text,
                norm_text=norm_text,
                tokens=tokens,
                tf=tf,
                length=len(tokens),
                embedding=emb_vec,
                binary_embedding=bin_bytes,
                metadata=meta,
            )
            if doc_id in self._id_to_idx:
                self._docs[self._id_to_idx[doc_id]] = doc_obj
                replaced = True
            else:
                idx = len(self._docs)
                self._docs.append(doc_obj)
                self._id_to_idx[doc_id] = idx
                self._total_len += doc_obj.length
                for term in doc_obj.tf:
                    self._df[term] += 1
                    self._postings.setdefault(term, []).append(idx)
            added_ids.append(doc_id)

        if replaced:
            self._rebuild_lexical_index()
        else:
            self._invalidate_vector_caches()
        return added_ids

    def _bm25_scores(self, query: str) -> dict[int, float]:
        n_docs = len(self._docs)
        if n_docs == 0:
            return {}
        q_tokens = _tokenize_bm25_bangla(query)
        if not q_tokens:
            return {}
        avgdl = float(self._total_len) / float(max(n_docs, 1))
        if avgdl <= 0.0:
            avgdl = 1.0
        k1 = self.k1
        b = self.b
        scores: dict[int, float] = {}
        for term in set(q_tokens):
            df = self._df.get(term, 0)
            if df <= 0:
                continue
            idf = math.log(1.0 + (float(n_docs - df) + 0.5) / (float(df) + 0.5))
            for doc_idx in self._postings.get(term, ()):
                doc = self._docs[doc_idx]
                tf = float(doc.tf.get(term, 0))
                if tf <= 0.0:
                    continue
                denom = tf + k1 * (1.0 - b + b * (float(doc.length) / avgdl))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (k1 + 1.0)) / max(denom, 1e-12)
        return scores

    def search(
        self,
        query: str,
        top_k: int = 5,
        dim: int = 384,
        alpha: float = 0.5,
        mode: str = "hybrid",
        *,
        use_binary_shortlist: bool | None = None,
        shortlist_k: int | None = None,
        rerank: bool = False,
        rerank_candidates: int = 20,
    ) -> list[dict[str, Any]]:
        """Search indexed documents using hybrid BM25 + dense float + optional 1-bit binary + RRF."""
        eff_k = int(top_k)
        if eff_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k!r}")
        eff_dim = int(dim)
        if eff_dim not in self.embedder.config.mrl_dims:
            raise ValueError(
                f"dim={eff_dim} not in embedder mrl_dims={self.embedder.config.mrl_dims}"
            )
        eff_alpha = float(alpha)
        if not math.isfinite(eff_alpha) or not (0.0 <= eff_alpha <= 1.0):
            raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha!r}")
        eff_mode = str(mode).strip().lower()
        valid_modes = {"hybrid", "rrf", "bm25", "lexical", "dense", "vector", "binary"}
        if eff_mode not in valid_modes:
            raise ValueError(f"Unsupported search mode {mode!r}; expected one of {sorted(valid_modes)}")

        n_docs = len(self._docs)
        if n_docs == 0 or eff_k == 0:
            return []

        bm25_map = self._bm25_scores(query)
        q_full = self.embedder.encode(str(query), dim=self.embedder.config.d_model, binary=False)
        assert isinstance(q_full, list)
        q_dim = truncate_and_normalize(q_full, eff_dim)
        q_bits = pack_binary_embedding(q_dim, dim=eff_dim)
        n_bytes = (eff_dim + 7) // 8

        eff_shortlist = (
            self.use_binary_shortlist
            if use_binary_shortlist is None
            else bool(use_binary_shortlist)
        )

        # Optional 1-bit binary Hamming shortlist across all docs
        bin_scores: dict[int, float] = {}
        candidate_indices: list[int]
        caches = self._ensure_vector_caches()
        if caches is not None:
            import numpy as np
            from shobdo._core import cosine_topk_fast, hamming_topk_fast

            dense_mat, bin_mat = caches
            sims = None
            if eff_mode == "binary" or eff_shortlist:
                sims = hamming_topk_fast(q_bits, bin_mat[:, :n_bytes], n_bits=eff_dim)
            if eff_shortlist and eff_mode in ("hybrid", "rrf", "dense", "vector") and n_docs > eff_k and sims is not None:
                sl_limit = max(eff_k, int(shortlist_k or eff_k * self.binary_shortlist_multiplier))
                order = np.argsort(-sims, kind="stable")[:sl_limit]
                candidate_indices = [int(i) for i in order.tolist()]
                for idx in candidate_indices:
                    bin_scores[idx] = float(sims[idx])
            else:
                if sims is not None:
                    bin_scores = dict(enumerate(sims.tolist()))
                candidate_indices = list(range(n_docs))

            dense_scores: dict[int, float] = {}
            if eff_mode in ("hybrid", "rrf", "dense", "vector") and candidate_indices:
                sub_mat = dense_mat if len(candidate_indices) == n_docs else dense_mat[candidate_indices]
                cos_arr = cosine_topk_fast(q_dim, sub_mat, dim=eff_dim)
                if cos_arr is not None:
                    dense_scores = dict(zip(candidate_indices, cos_arr.tolist()))
        else:
            if eff_mode == "binary" or eff_shortlist:
                for idx, doc in enumerate(self._docs):
                    bin_scores[idx] = hamming_similarity(
                        q_bits, doc.binary_embedding[:n_bytes], n_bits=eff_dim
                    )
            if eff_shortlist and eff_mode in ("hybrid", "rrf", "dense", "vector") and n_docs > eff_k:
                sl_limit = max(eff_k, int(shortlist_k or eff_k * self.binary_shortlist_multiplier))
                candidate_indices = sorted(
                    range(n_docs),
                    key=lambda i: (-bin_scores[i], i),
                )[:sl_limit]
            else:
                candidate_indices = list(range(n_docs))

            dense_scores = {}
            if eff_mode in ("hybrid", "rrf", "dense", "vector"):
                for idx in candidate_indices:
                    doc = self._docs[idx]
                    d_vec = truncate_and_normalize(doc.embedding, eff_dim)
                    dense_scores[idx] = cosine_similarity(q_dim, d_vec)

        final_scores: dict[int, float] = {}
        if eff_mode in ("bm25", "lexical"):
            for idx in range(n_docs):
                final_scores[idx] = bm25_map.get(idx, 0.0)
        elif eff_mode == "binary":
            for idx in range(n_docs):
                final_scores[idx] = bin_scores[idx]
        elif eff_mode in ("dense", "vector"):
            for idx in candidate_indices:
                final_scores[idx] = dense_scores[idx]
        else:
            # Weighted Reciprocal Rank Fusion (RRF) combining BM25 + Dense MRL
            lex_ranked = sorted(
                (idx for idx, sc in bm25_map.items() if sc > 0.0),
                key=lambda i: (-bm25_map[i], i),
            )
            dense_ranked = sorted(
                candidate_indices,
                key=lambda i: (-dense_scores[i], i),
            )
            lex_rrf_weight = 1.0 - eff_alpha
            dense_rrf_weight = eff_alpha
            for idx in range(n_docs):
                final_scores[idx] = 0.0
            if lex_rrf_weight > 0.0:
                for rank_0, idx in enumerate(lex_ranked, start=1):
                    final_scores[idx] += lex_rrf_weight / float(self.rrf_k + rank_0)
            if dense_rrf_weight > 0.0:
                for rank_0, idx in enumerate(dense_ranked, start=1):
                    final_scores[idx] += dense_rrf_weight / float(self.rrf_k + rank_0)

        # Deterministic descending ranking
        pool = candidate_indices if eff_mode in ("dense", "vector") else list(range(n_docs))
        cand_limit = min(n_docs, max(eff_k, int(rerank_candidates))) if rerank else eff_k
        ranked = sorted(
            pool,
            key=lambda i: (
                -final_scores.get(i, 0.0),
                -dense_scores.get(i, 0.0),
                -bm25_map.get(i, 0.0),
                i,
            ),
        )[:cand_limit]

        rerank_info: dict[int, tuple[float, float]] = {}
        if rerank and ranked:
            rr = self.reranker
            if rr is None:
                from shobdo_rank import RankONNX

                rr = RankONNX(self._models_dir, threads=self._threads)
                self.reranker = rr
            rr_hits = rr.rerank(str(query), [self._docs[idx].text for idx in ranked], top_k=eff_k)
            new_ranked: list[int] = []
            for hit in rr_hits:
                orig_idx = ranked[int(hit["index"])]
                new_ranked.append(orig_idx)
                rerank_info[orig_idx] = (float(hit["score"]), float(hit["prob"]))
            ranked = new_ranked

        results: list[dict[str, Any]] = []
        for idx in ranked:
            doc = self._docs[idx]
            if idx not in bin_scores:
                bin_scores[idx] = hamming_similarity(
                    q_bits, doc.binary_embedding[:n_bytes], n_bits=eff_dim
                )
            if idx not in dense_scores:
                d_vec = truncate_and_normalize(doc.embedding, eff_dim)
                dense_scores[idx] = cosine_similarity(q_dim, d_vec)
            base_score = round(float(final_scores.get(idx, 0.0)), 6)
            entry = {
                "id": doc.doc_id,
                "text": doc.text,
                "score": round(rerank_info[idx][0], 6) if idx in rerank_info else base_score,
                "bm25_score": round(float(bm25_map.get(idx, 0.0)), 6),
                "dense_score": round(float(dense_scores[idx]), 6),
                "binary_score": round(float(bin_scores[idx]), 6),
                "metadata": _sanitize_finite_json(doc.metadata),
            }
            if idx in rerank_info:
                entry["retrieval_score"] = base_score
                entry["rerank_score"] = round(rerank_info[idx][0], 6)
                entry["rerank_prob"] = round(rerank_info[idx][1], 6)
            results.append(entry)
        return results

    def _detect_format(self, path: Path, fmt: str | None) -> str:
        if fmt is not None:
            norm = str(fmt).strip().lower()
            if norm not in ("json", "sqlite"):
                raise ValueError(f"Unsupported RAG format {fmt!r}; expected 'json' or 'sqlite'")
            return norm
        if path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            return "sqlite"
        return "json"

    def _to_json_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": _RAG_SCHEMA_VERSION,
            "config": {
                "default_dim": self.default_dim,
                "d_model": self.embedder.config.d_model,
                "k1": self.k1,
                "b": self.b,
                "rrf_k": self.rrf_k,
                "use_binary_shortlist": self.use_binary_shortlist,
                "binary_shortlist_multiplier": self.binary_shortlist_multiplier,
                "next_auto_id": self._next_auto_id,
            },
            "documents": [
                {
                    "id": d.doc_id,
                    "text": d.text,
                    "norm_text": d.norm_text,
                    "tokens": d.tokens,
                    "embedding": [round(float(x), 7) for x in d.embedding],
                    "binary_hex": d.binary_embedding.hex(),
                    "metadata": d.metadata,
                }
                for d in self._docs
            ],
        }
        return _sanitize_finite_json(payload)

    def _populate_from_records(
        self,
        cfg: dict[str, Any],
        records: Sequence[dict[str, Any]],
    ) -> None:
        self.default_dim = int(cfg.get("default_dim", self.default_dim))
        self.k1 = float(cfg.get("k1", self.k1))
        self.b = float(cfg.get("b", self.b))
        self.rrf_k = int(cfg.get("rrf_k", self.rrf_k))
        self.use_binary_shortlist = bool(cfg.get("use_binary_shortlist", self.use_binary_shortlist))
        self.binary_shortlist_multiplier = int(
            cfg.get("binary_shortlist_multiplier", self.binary_shortlist_multiplier)
        )
        self._next_auto_id = int(cfg.get("next_auto_id", len(records)))

        loaded_docs: list[_RAGDocument] = []
        d_model = self.embedder.config.d_model
        for rec in records:
            text = str(rec["text"])
            norm_text = str(rec.get("norm_text") or normalize_embed_text(text))
            tokens = [str(t) for t in rec.get("tokens", _tokenize_bm25_bangla(text))]
            emb = truncate_and_normalize(rec["embedding"], d_model)
            bin_hex = rec.get("binary_hex")
            if isinstance(bin_hex, str) and bin_hex:
                bin_bytes = bytes.fromhex(bin_hex)
            else:
                packed = pack_binary_embedding(emb, dim=d_model)
                assert isinstance(packed, bytes)
                bin_bytes = packed
            meta = _sanitize_finite_json(rec.get("metadata") or {})
            loaded_docs.append(
                _RAGDocument(
                    doc_id=str(rec["id"]),
                    text=text,
                    norm_text=norm_text,
                    tokens=tokens,
                    tf=dict(Counter(tokens)),
                    length=len(tokens),
                    embedding=emb,
                    binary_embedding=bin_bytes,
                    metadata=meta,
                )
            )
        self._docs = loaded_docs
        self._rebuild_lexical_index()

    def save(self, path: str | Path, *, fmt: str | None = None) -> Path:
        """Persist index atomically to strict finite JSON or zero-dependency SQLite."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_fmt = self._detect_format(target, fmt)
        payload = self._to_json_payload()

        if resolved_fmt == "json":
            serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".rag_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(serialized)
                os.replace(tmp_name, target)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise
            return target

        # SQLite persistence
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".rag_", suffix=".sqlite.tmp")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            conn = sqlite3.connect(str(tmp_path))
            try:
                conn.execute("CREATE TABLE rag_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                conn.execute(
                    """
                    CREATE TABLE rag_docs (
                        seq_idx INTEGER PRIMARY KEY,
                        doc_id TEXT UNIQUE NOT NULL,
                        text TEXT NOT NULL,
                        norm_text TEXT NOT NULL,
                        tokens_json TEXT NOT NULL,
                        embedding_json TEXT NOT NULL,
                        binary_blob BLOB NOT NULL,
                        metadata_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT INTO rag_meta (key, value) VALUES (?, ?)",
                    ("schema_version", str(_RAG_SCHEMA_VERSION)),
                )
                conn.execute(
                    "INSERT INTO rag_meta (key, value) VALUES (?, ?)",
                    ("config", json.dumps(payload["config"], ensure_ascii=False, allow_nan=False)),
                )
                for seq_idx, rec in enumerate(payload["documents"]):
                    conn.execute(
                        """
                        INSERT INTO rag_docs (
                            seq_idx, doc_id, text, norm_text, tokens_json, embedding_json, binary_blob, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            seq_idx,
                            rec["id"],
                            rec["text"],
                            rec["norm_text"],
                            json.dumps(rec["tokens"], ensure_ascii=False, allow_nan=False),
                            json.dumps(rec["embedding"], ensure_ascii=False, allow_nan=False),
                            bytes.fromhex(rec["binary_hex"]),
                            json.dumps(rec["metadata"], ensure_ascii=False, allow_nan=False),
                        ),
                    )
                conn.commit()
            finally:
                conn.close()
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return target

    @staticmethod
    def _load_impl(
        cls: type[ShobdoRAGIndex],
        instance: ShobdoRAGIndex | None,
        path: str | Path,
        *,
        embedder: EmbedONNX | None = None,
        reranker: Any | None = None,
        models_dir: str | Path | None = "web/models",
        threads: int = 1,
        fmt: str | None = None,
    ) -> ShobdoRAGIndex:
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"ShobdoRAGIndex file not found: {src}")

        target = (
            instance
            if instance is not None
            else cls(embedder=embedder, reranker=reranker, models_dir=models_dir, threads=threads)
        )
        resolved_fmt = target._detect_format(src, fmt)
        if resolved_fmt == "json":
            raw_text = src.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
            if not isinstance(payload, dict) or "documents" not in payload:
                raise ValueError(f"Invalid ShobdoRAGIndex JSON structure in {src}")
            cfg = payload.get("config") if isinstance(payload.get("config"), dict) else {}
            target._populate_from_records(cfg, payload["documents"])
            return target

        conn = sqlite3.connect(str(src))
        try:
            meta_rows = dict(conn.execute("SELECT key, value FROM rag_meta").fetchall())
            cfg = json.loads(meta_rows.get("config", "{}"))
            rows = conn.execute(
                """
                SELECT doc_id, text, norm_text, tokens_json, embedding_json, binary_blob, metadata_json
                FROM rag_docs
                ORDER BY seq_idx ASC
                """
            ).fetchall()
        finally:
            conn.close()

        records: list[dict[str, Any]] = []
        for doc_id, text, norm_text, tok_j, emb_j, bin_blob, meta_j in rows:
            records.append(
                {
                    "id": doc_id,
                    "text": text,
                    "norm_text": norm_text,
                    "tokens": json.loads(tok_j),
                    "embedding": json.loads(emb_j),
                    "binary_hex": bytes(bin_blob).hex(),
                    "metadata": json.loads(meta_j),
                }
            )
        target._populate_from_records(cfg, records)
        return target

    load = _DualLoadDescriptor(_load_impl)


__all__ = ["ShobdoRAGIndex"]
