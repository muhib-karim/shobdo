"""Shared pure-Python test fixtures, builders, protobuf/ONNX, media, HTTP, and Node StrictDom helpers."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import http.client
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import threading
import types
from typing import Any, Iterable, Iterator
import urllib.error
import urllib.request
import wave
import xml.etree.ElementTree as ET
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WEB_DIR = REPO_ROOT / "web"
MODELS_DIR = WEB_DIR / "models"
EM_DASH = "\u2014"
BAD_NUMERIC_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b)", re.IGNORECASE)


def ensure_repo_root() -> Path:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return REPO_ROOT


def strict_json_loads(raw: str, *, require_dict: bool = True, check_dump: bool = True) -> Any:
    def _reject(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant rejected: {token!r}")

    parsed = json.loads(raw, parse_constant=_reject)
    if require_dict and not isinstance(parsed, dict):
        raise AssertionError(f"Expected JSON object, got {type(parsed).__name__}")
    if check_dump:
        json.dumps(parsed, allow_nan=False)
    return parsed


def read_strict_json(path: Path, *, require_dict: bool = False) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"), require_dict=require_dict)


def assert_all_numbers_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_numbers_finite(v, f"{path}[{i}]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_latex_comments(raw: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in raw.splitlines())


def load_script_module(path: Path, module_name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def probs_to_logp(rows: Iterable[Iterable[float]]) -> list[list[float]]:
    return [[math.log(max(float(p), 1e-12)) for p in row] for row in rows]


def make_wav_bytes(sample_rate: int = 16000, n_samples: int = 3200, *, amplitude: int = 1200) -> bytes:
    bio = io.BytesIO()
    if amplitude == 0:
        frames = [0] * n_samples
    else:
        pat = [0, amplitude, -amplitude, 0]
        frames = (pat * ((n_samples // 4) + 1))[:n_samples]
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(frames)}h", *frames))
    return bio.getvalue()


def write_wav(path: Path, *, sample_rate: int = 16000, n_frames: int = 800, amplitude: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(make_wav_bytes(sample_rate=sample_rate, n_samples=n_frames, amplitude=amplitude))
    return path


def make_png_bytes(width: int = 1, height: int = 1, rgb: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + _chunk(b"IDAT", zlib.compress(raw_rows)) + _chunk(b"IEND", b"")


def write_png(path: Path, width: int = 1, height: int = 1, rgb: tuple[int, int, int] = (255, 255, 255)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(make_png_bytes(width=width, height=height, rgb=rgb))
    return path


def pb_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def pb_tag(field_num: int, wire_type: int) -> bytes:
    return pb_varint((field_num << 3) | wire_type)


def pb_bytes(field_num: int, payload: bytes) -> bytes:
    return pb_tag(field_num, 2) + pb_varint(len(payload)) + payload


def pb_str(field_num: int, text: str) -> bytes:
    return pb_bytes(field_num, text.encode("utf-8"))


def pb_int(field_num: int, val: int) -> bytes:
    return pb_tag(field_num, 0) + pb_varint(val)


def pb_node(op_type: str, name: str, inputs: Iterable[str] = (), outputs: Iterable[str] = ()) -> bytes:
    body = bytearray()
    for inp in inputs:
        body.extend(pb_str(1, inp))
    for out in outputs:
        body.extend(pb_str(2, out))
    body.extend(pb_str(3, name))
    body.extend(pb_str(4, op_type))
    return bytes(body)


def pb_tensor(name: str, dtype: int, dims: Iterable[int], raw_data: bytes) -> bytes:
    body = bytearray()
    for d in dims:
        body.extend(pb_int(1, d))
    body.extend(pb_int(2, dtype))
    body.extend(pb_str(8, name))
    body.extend(pb_bytes(9, raw_data))
    return bytes(body)


def build_onnx_model(
    nodes: Iterable[bytes | tuple[str, str]],
    initializers: Iterable[bytes] = (),
    inputs: Iterable[str] = (),
    outputs: Iterable[str] = (),
    *,
    graph_name: str = "synthetic_graph",
    opset: int | None = 17,
    ir_version: int | None = 9,
) -> bytes:
    g = bytearray()
    for n in nodes:
        node_msg = pb_node(n[1], n[0]) if isinstance(n, tuple) else n
        g.extend(pb_bytes(1, node_msg))
    if graph_name:
        g.extend(pb_str(2, graph_name))
    for init in initializers:
        g.extend(pb_bytes(5, init))
    for inp in inputs:
        g.extend(pb_bytes(11, pb_str(1, inp)))
    for out in outputs:
        g.extend(pb_bytes(12, pb_str(1, out)))
    model = bytearray()
    if ir_version is not None:
        model.extend(pb_int(1, ir_version))
    model.extend(pb_bytes(7, bytes(g)))
    if opset is not None:
        model.extend(pb_bytes(8, pb_str(1, "") + pb_int(2, opset)))
    return bytes(model)


def serialize_mock_onnx_model(model: Any, *, graph_name: str = "mock_sense_encoder") -> bytes:
    return build_onnx_model(
        nodes=[pb_node(n.op_type, n.name, list(n.input), list(n.output)) for n in model.graph.node],
        initializers=[pb_tensor(t.name, 1, [4], struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)) for t in model.graph.initializer],
        inputs=[vi.name for vi in model.graph.input],
        outputs=[vo.name for vo in model.graph.output],
        graph_name=graph_name,
    )


def make_synthetic_4loop_model(include_conv_integer: bool = False) -> types.SimpleNamespace:
    ns = types.SimpleNamespace
    nodes = [
        ns(op_type="Add", name="/encoder/embed", input=["src_ids", "src_feats"], output=["inp"]),
        ns(op_type="MatMulInteger", name="/loop_0/mm", input=["inp", "w0"], output=["loop_0_hidden"]),
        ns(op_type="MatMulInteger", name="/loop_1/mm", input=["loop_0_hidden", "w1"], output=["loop_1_hidden"]),
        ns(op_type="MatMulInteger", name="/loop_2/mm", input=["loop_1_hidden", "w2"], output=["loop_2_hidden"]),
        ns(op_type="MatMulInteger", name="/loop_3/mm", input=["loop_2_hidden", "w3"], output=["loop_3_hidden"]),
        ns(op_type="Pow", name="/encoder/final_norm/Pow", input=["loop_3_hidden", "c_two"], output=["fn_pow"]),
        ns(op_type="Mul", name="/encoder/final_norm/Mul_1", input=["fn_pow", "model.encoder.final_norm.weight"], output=["fn_scaled"]),
        ns(op_type="Mul", name="/encoder/Mul_5", input=["fn_scaled", "src_mask"], output=["enc_out"]),
        ns(op_type="ConvInteger" if include_conv_integer else "MatMulInteger", name="/cross_k_0/proj", input=["enc_out", "w_ck"], output=["cross_k_0"]),
    ]
    return ns(graph=ns(
        node=nodes,
        initializer=[ns(name=x) for x in ("w0", "w1", "w2", "w3", "c_two", "model.encoder.final_norm.weight", "w_ck")],
        input=[ns(name=x) for x in ("src_ids", "src_feats", "src_mask")],
        output=[ns(name="cross_k_0")],
        value_info=[ns(name="loop_0_hidden"), ns(name="loop_3_hidden")],
    ))


def assert_svg_clean(tc: Any, svg: str, *, viewbox: str | None = None, min_len: int = 0, check_amp: bool = False, label: str = "svg") -> ET.Element:
    tc.assertTrue(len(svg) >= min_len and EM_DASH not in svg, label)
    if check_amp:
        tc.assertIsNone(re.search(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", svg), label)
    root = ET.fromstring(svg)
    tc.assertTrue(root.tag.endswith("svg") and (viewbox is None or root.attrib.get("viewBox") == viewbox), label)
    bad_tok = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)", re.IGNORECASE)
    for elem in root.iter():
        for piece in (elem.text, elem.tail):
            if piece:
                tc.assertIsNone(bad_tok.search(piece), label)
        for k, v in elem.attrib.items():
            tc.assertIsNone(BAD_NUMERIC_RE.search(v), label)
            if k in {"width", "height"}:
                try:
                    tc.assertGreaterEqual(float(v), 0.0, label)
                except ValueError:
                    pass
    return root


def assert_pure_stdlib(tc: Any, path: Path, *, extra: Iterable[str] = (), top_level_only: bool = False) -> None:
    allowed = set(sys.stdlib_module_names) | {"__future__", *extra}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = tree.body if top_level_only else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                tc.assertIn(a.name.split(".")[0], allowed, str(path))
        elif isinstance(node, ast.ImportFrom):
            if top_level_only:
                tc.assertEqual(node.level, 0, str(path))
                assert node.module is not None
            if node.module:
                tc.assertIn(node.module.split(".")[0], allowed, str(path))


def parse_onnx_io_schemas(onnx_path: Path) -> tuple[dict[str, tuple[str, list]], dict[str, tuple[str, list]]]:
    dtypes = {1: "float32", 2: "uint8", 3: "int8", 5: "int16", 6: "int32", 7: "int64", 8: "string", 9: "bool", 10: "float16", 11: "float64"}

    def _rv(buf: bytes, idx: int) -> tuple[int, int]:
        v = s = 0
        while True:
            b = buf[idx]; idx += 1; v |= (b & 0x7F) << s
            if not (b & 0x80):
                return v, idx
            s += 7

    def _it(buf: bytes):
        idx, end = 0, len(buf)
        while idx < end:
            tag, idx = _rv(buf, idx); fn, wt = tag >> 3, tag & 7
            if wt == 0:
                v, idx = _rv(buf, idx); yield fn, wt, v
            elif wt == 1:
                yield fn, wt, buf[idx:idx + 8]; idx += 8
            elif wt == 2:
                l, idx = _rv(buf, idx); yield fn, wt, buf[idx:idx + l]; idx += l
            elif wt == 5:
                yield fn, wt, buf[idx:idx + 4]; idx += 4
            else:
                break

    def _pvi(buf: bytes) -> tuple[str, str, list]:
        name, dt, dims = "", "?", []
        for fn, wt, val in _it(buf):
            if fn == 1 and wt == 2:
                name = val.decode("utf-8", errors="replace")
            elif fn == 2 and wt == 2:
                for tfn, twt, tval in _it(val):
                    if tfn == 1 and twt == 2:
                        for sfn, swt, sval in _it(tval):
                            if sfn == 1 and swt == 0:
                                dt = dtypes.get(sval, str(sval))
                            elif sfn == 2 and swt == 2:
                                for dfn, dwt, dval in _it(sval):
                                    if dfn == 1 and dwt == 2:
                                        dim: int | str = "?"
                                        for xfn, xwt, xval in _it(dval):
                                            if xfn == 1 and xwt == 0:
                                                dim = int(xval)
                                            elif xfn == 2 and xwt == 2:
                                                dim = xval.decode("utf-8", errors="replace")
                                        dims.append(dim)
        return name, dt, dims

    graph = next((v for fn, wt, v in _it(onnx_path.read_bytes()) if fn == 7 and wt == 2), b"")
    inits, ins, outs = set(), {}, {}
    for fn, wt, val in _it(graph):
        if fn == 5 and wt == 2:
            for tfn, twt, tval in _it(val):
                if tfn == 8 and twt == 2:
                    inits.add(tval.decode("utf-8", errors="replace"))
        elif fn == 11 and wt == 2:
            n, dt, dm = _pvi(val); ins[n] = (dt, dm)
        elif fn == 12 and wt == 2:
            n, dt, dm = _pvi(val); outs[n] = (dt, dm)
    return {k: v for k, v in ins.items() if k not in inits}, outs


def http_request(url: str, *, method: str = "GET", data: bytes | None = None, headers: dict[str, str] | None = None, timeout: float = 5.0) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def raw_http_exchange(port: int, raw_request: bytes, timeout: float = 5.0) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall(raw_request)
        resp = http.client.HTTPResponse(sock); resp.begin()
        return resp.status, {k.lower(): v.lower() for k, v in resp.getheaders()}, resp.read()


def build_multipart(parts: list[tuple[str, bytes, str | None, str | None]], *, boundary: str = "ShobdoTestBoundary1234", quote_boundary: bool = False, eol: bytes = b"\r\n") -> tuple[bytes, str]:
    bnd = boundary.encode("ascii"); chunks: list[bytes] = []
    for name, payload, fn, ctype in parts:
        disp = f'Content-Disposition: form-data; name="{name}"' + (f'; filename="{fn}"' if fn is not None else "")
        chunks.extend([b"--" + bnd + eol, disp.encode("utf-8") + eol])
        if ctype is not None: chunks.append(f"Content-Type: {ctype}".encode("utf-8") + eol)
        chunks.extend([eol, payload, eol])
    chunks.append(b"--" + bnd + b"--" + eol)
    return b"".join(chunks), (f'multipart/form-data; boundary="{boundary}"' if quote_boundary else f"multipart/form-data; boundary={boundary}")


@contextmanager
def server_ctx(backend: Any, *, host: str = "127.0.0.1", port: int = 0) -> Iterator[tuple[Any, str]]:
    from shobdo.server import create_server

    srv = create_server(host, port, backend=backend)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield srv, f"http://{host}:{srv.server_address[1]}"
    finally:
        srv.shutdown(); srv.server_close()


STRICT_DOM_HARNESS = r"""
class StrictDomNode {
  constructor(tag) {
    this.tagName = String(tag || '').toUpperCase();
    this.className = ''; this.style = {}; this._text = ''; this.children = []; this.attrs = {}; this.listeners = {}; this.value = '';
    this.classList = {
      _node: this,
      toggle: (cls) => {
        const parts = this.className.split(/\s+/).filter(Boolean), idx = parts.indexOf(cls);
        if (idx >= 0) { parts.splice(idx, 1); this.className = parts.join(' '); return false; }
        parts.push(cls); this.className = parts.join(' '); return true;
      },
    };
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set innerHTML(_) { throw new Error('FORBIDDEN_INNERHTML'); }
  set outerHTML(_) { throw new Error('FORBIDDEN_OUTERHTML'); }
  insertAdjacentHTML() { throw new Error('FORBIDDEN_INSERT_ADJACENT_HTML'); }
  setAttribute(k, v) { const key = String(k); if (/^on[a-z]/i.test(key)) throw new Error('FORBIDDEN_INLINE_HANDLER:' + key); this.attrs[key] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  addEventListener(evt, fn) { (this.listeners[evt] ||= []).push(fn); }
  dispatchEvent(evtName, extra = {}) { for (const fn of this.listeners[evtName] || []) fn({ target: this, currentTarget: this, ...extra }); }
  click() { this.dispatchEvent('click'); }
  appendChild(c) {
    if (c && c.tagName === '#FRAGMENT') { for (const ch of c.children) this.children.push(ch); c.children = []; return c; }
    this.children.push(c); return c;
  }
  append(...nodes) { for (const n of nodes) this.appendChild(n); }
  replaceChildren(...nodes) { this._text = ''; this.children = []; for (const n of nodes) this.appendChild(n); }
  findAll(pred, acc = []) { if (pred(this)) acc.push(this); for (const ch of this.children) ch.findAll(pred, acc); return acc; }
  findOne(pred) { if (pred(this)) return this; for (const ch of this.children) { const h = ch.findOne(pred); if (h) return h; } return null; }
}
globalThis.document = {
  createElement: (tag) => new StrictDomNode(tag),
  createElementNS: (_ns, tag) => new StrictDomNode(tag),
  createTextNode: (txt) => { const n = new StrictDomNode('#text'); n._text = String(txt); return n; },
  createDocumentFragment: () => new StrictDomNode('#fragment'),
  write: () => { throw new Error('FORBIDDEN_DOCUMENT_WRITE'); },
};
function assertCleanText(label, txt) {
  for (const bad of ['NaN', 'undefined', 'Infinity', String.fromCharCode(0x2014)]) {
    if (txt.includes(bad)) throw new Error(`${label} contains forbidden token ${JSON.stringify(bad)}`);
  }
}
"""


def run_node_json(js_code: str, payload: Any = None, *, strict_dom: bool = False, cwd: Path | None = None) -> Any:
    script = (STRICT_DOM_HARNESS + "\n" + js_code) if strict_dom else js_code
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=None if payload is None else json.dumps(payload, ensure_ascii=False),
        cwd=str(cwd or REPO_ROOT), capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node ESM failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout)


def run_node_check(js_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["node", "--check", str(js_path)], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)


class MockSense:
    meta = {"encoder_file": "shobdo-sense-encoder-int8.onnx", "config": {"enc_loops": 4}}

    def __init__(self, prefix_fmt: str = "[{mode}] বাংলা:{text}") -> None:
        self.calls: list[dict[str, Any]] = []
        self.last_telemetry: dict[str, Any] | None = None
        self._fmt = prefix_fmt

    def run_with_details(self, text: str, mode: str = "<bn>", max_new_tokens: int = 128, beam_size: int = 1, mix_bias: float = 1.5, length_penalty: float = 1.0, act_early_exit: bool | None = None, exit_loop: int | None = None) -> dict[str, Any]:
        self.calls.append({"text": text, "mode": mode, "max_new_tokens": max_new_tokens, "beam_size": beam_size, "act_early_exit": act_early_exit, "exit_loop": exit_loop})
        out = self._fmt.format(mode=mode, text=text)
        rl = 2 if mode in ("<g2p>", "<roman>") else 4
        tel = {"text": out, "mode": mode, "enc_loops": 4, "recommended_exit_loop": rl, "estimated_flops_saved_pct": round((4 - rl) / 4.0 * 100.0, 1), "act_exit_loop": exit_loop or rl, "act_sliced_used": rl < 4, "act_realized_flops_saved_pct": round((4 - rl) / 4.0 * 100.0, 1) if rl < 4 else 0.0, "act_encoder_file": f"shobdo-sense-encoder-loop{rl}-int8.onnx" if rl < 4 else "shobdo-sense-encoder-int8.onnx", "encode_ms": 4.2, "decode_ms": 6.8}
        self.last_telemetry = tel
        return tel

    def run(self, text: str, mode: str = "<bn>", **kwargs: Any) -> str:
        return self.run_with_details(text, mode=mode, **kwargs)["text"]
