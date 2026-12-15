# Copyright 2026 Muhib Karim and Shobdo Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-dependency SQLite-WAL enterprise metering, auth, quota & Stripe v2 billing module."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from typing import Any

API_KEY_PREFIX = "sk_shobdo_live_"
BDT_PER_USD = 120.0

USAGE_METRICS: tuple[str, ...] = (
    "asr_audio_sec",
    "tts_1k_chars",
    "ocr_pages",
    "sense_1k_tokens",
    "embed_1k_tokens",
    "guard_scans",
    "rag_queries",
    "doc_extractions",
)

_METRIC_SET = frozenset(USAGE_METRICS)
_TENANT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_DUMMY_HASH_HEX = "0" * 64

# Reference blended cloud GPU/API unit costs (Whisper, ElevenLabs/TTS-HD, GCP Vision, GPT-4o, Cloud Embed/Guard/RAG/DocAI).
CLOUD_BASELINE_RATES_USD: dict[str, float] = {
    "asr_audio_sec": 0.000100,
    "tts_1k_chars": 0.030000,
    "ocr_pages": 0.005000,
    "sense_1k_tokens": 0.005000,
    "embed_1k_tokens": 0.000130,
    "guard_scans": 0.001000,
    "rag_queries": 0.008000,
    "doc_extractions": 0.015000,
}

# Measured 1-thread CPU commodity compute COGS envelope (~$0.04/vCPU-hr + cache/storage amortization).
SHOBDO_CPU_COGS_USD: dict[str, float] = {
    "asr_audio_sec": 0.0000015,
    "tts_1k_chars": 0.0001800,
    "ocr_pages": 0.0000400,
    "sense_1k_tokens": 0.0000150,
    "embed_1k_tokens": 0.0000015,
    "guard_scans": 0.0000060,
    "rag_queries": 0.0000450,
    "doc_extractions": 0.0000900,
}


def _bdt_rates(usd_rates: dict[str, float]) -> dict[str, float]:
    return {metric: round(rate * BDT_PER_USD, 6) for metric, rate in usd_rates.items()}


_FREE_OVERAGE_USD: dict[str, float] = {metric: 0.0 for metric in USAGE_METRICS}

_STARTER_OVERAGE_USD: dict[str, float] = {
    "asr_audio_sec": 0.000040,
    "tts_1k_chars": 0.006000,
    "ocr_pages": 0.001200,
    "sense_1k_tokens": 0.000500,
    "embed_1k_tokens": 0.000050,
    "guard_scans": 0.000250,
    "rag_queries": 0.001500,
    "doc_extractions": 0.003000,
}

_PRO_OVERAGE_USD: dict[str, float] = {
    "asr_audio_sec": 0.000030,
    "tts_1k_chars": 0.004000,
    "ocr_pages": 0.000800,
    "sense_1k_tokens": 0.000350,
    "embed_1k_tokens": 0.000035,
    "guard_scans": 0.000150,
    "rag_queries": 0.001000,
    "doc_extractions": 0.002000,
}

_ENTERPRISE_OVERAGE_USD: dict[str, float] = {
    "asr_audio_sec": 0.000020,
    "tts_1k_chars": 0.002500,
    "ocr_pages": 0.000500,
    "sense_1k_tokens": 0.000200,
    "embed_1k_tokens": 0.000020,
    "guard_scans": 0.000080,
    "rag_queries": 0.000600,
    "doc_extractions": 0.001200,
}

PLAN_TIERS: dict[str, dict[str, Any]] = {
    "free": {
        "name": "free",
        "display_name": "Free Developer",
        "monthly_usd": 0.0,
        "monthly_bdt": 0.0,
        "rpm_limit": 15,
        "allow_overage": False,
        "platform_overhead_usd": 0.0,
        "included_quotas": {
            "asr_audio_sec": 1800.0,
            "tts_1k_chars": 25.0,
            "ocr_pages": 50.0,
            "sense_1k_tokens": 100.0,
            "embed_1k_tokens": 200.0,
            "guard_scans": 500.0,
            "rag_queries": 100.0,
            "doc_extractions": 25.0,
        },
        "overage_rates_usd": dict(_FREE_OVERAGE_USD),
        "overage_rates_bdt": _bdt_rates(_FREE_OVERAGE_USD),
    },
    "starter": {
        "name": "starter",
        "display_name": "Starter",
        "monthly_usd": 49.0,
        "monthly_bdt": 5900.0,
        "rpm_limit": 120,
        "allow_overage": True,
        "platform_overhead_usd": 2.0,
        "included_quotas": {
            "asr_audio_sec": 36000.0,
            "tts_1k_chars": 500.0,
            "ocr_pages": 2000.0,
            "sense_1k_tokens": 5000.0,
            "embed_1k_tokens": 10000.0,
            "guard_scans": 25000.0,
            "rag_queries": 5000.0,
            "doc_extractions": 1000.0,
        },
        "overage_rates_usd": dict(_STARTER_OVERAGE_USD),
        "overage_rates_bdt": _bdt_rates(_STARTER_OVERAGE_USD),
    },
    "pro": {
        "name": "pro",
        "display_name": "Pro",
        "monthly_usd": 299.0,
        "monthly_bdt": 35900.0,
        "rpm_limit": 600,
        "allow_overage": True,
        "platform_overhead_usd": 12.0,
        "included_quotas": {
            "asr_audio_sec": 360000.0,
            "tts_1k_chars": 5000.0,
            "ocr_pages": 20000.0,
            "sense_1k_tokens": 50000.0,
            "embed_1k_tokens": 100000.0,
            "guard_scans": 250000.0,
            "rag_queries": 50000.0,
            "doc_extractions": 10000.0,
        },
        "overage_rates_usd": dict(_PRO_OVERAGE_USD),
        "overage_rates_bdt": _bdt_rates(_PRO_OVERAGE_USD),
    },
    "enterprise": {
        "name": "enterprise",
        "display_name": "Enterprise",
        "monthly_usd": 1999.0,
        "monthly_bdt": 239900.0,
        "rpm_limit": 3000,
        "allow_overage": True,
        "platform_overhead_usd": 75.0,
        "included_quotas": {
            "asr_audio_sec": 3600000.0,
            "tts_1k_chars": 50000.0,
            "ocr_pages": 200000.0,
            "sense_1k_tokens": 500000.0,
            "embed_1k_tokens": 1000000.0,
            "guard_scans": 2500000.0,
            "rag_queries": 500000.0,
            "doc_extractions": 100000.0,
        },
        "overage_rates_usd": dict(_ENTERPRISE_OVERAGE_USD),
        "overage_rates_bdt": _bdt_rates(_ENTERPRISE_OVERAGE_USD),
    },
}


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_month(month: str | None = None, ts: float | None = None) -> str:
    if month is None:
        dt = datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=timezone.utc)
        return dt.strftime("%Y-%m")
    cleaned = str(month).strip()
    if not _MONTH_RE.match(cleaned):
        raise ValueError(f"Invalid billing month {month!r}; expected 'YYYY-MM' (e.g. '2026-12')")
    return cleaned


def _validate_tenant_id(tenant_id: str) -> str:
    cleaned = str(tenant_id or "").strip()
    if not _TENANT_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid tenant_id {tenant_id!r}; expected 1..128 chars matching [A-Za-z0-9._:-]"
        )
    return cleaned


def _validate_plan(plan: str) -> str:
    cleaned = str(plan or "").strip().lower()
    if cleaned not in PLAN_TIERS:
        valid = ", ".join(PLAN_TIERS)
        raise ValueError(f"Unknown plan {plan!r}; expected one of: {valid}")
    return cleaned


def _validate_metric(metric: str) -> str:
    cleaned = str(metric or "").strip()
    if cleaned not in _METRIC_SET:
        valid = ", ".join(USAGE_METRICS)
        raise ValueError(f"Unknown usage metric {metric!r}; expected one of: {valid}")
    return cleaned


def _validate_nonneg_units(units: float, *, allow_zero: bool = True) -> float:
    if isinstance(units, bool):
        raise ValueError(f"units must be numeric, got bool {units!r}")
    val = float(units)
    if not math.isfinite(val):
        raise ValueError(f"units must be finite, got {units!r}")
    if val < 0.0 or (not allow_zero and val <= 0.0):
        raise ValueError(f"units must be non-negative, got {units!r}")
    return val


def _hash_api_key(salt_hex: str, api_key: str) -> str:
    material = f"{salt_hex}:{api_key}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _format_meter_value(units: float) -> str:
    if float(units).is_integer():
        return str(int(units))
    return f"{units:.6f}".rstrip("0").rstrip(".")


class BillingManager:
    """Thread-safe SQLite-WAL billing, auth, sliding-window RPM, quota & Stripe v2 meter manager."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._closed = False
        if db_path is None or str(db_path).strip() == ":memory:":
            self.db_path = ":memory:"
            self.journal_mode = "memory"
            self._conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        else:
            path = Path(db_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(path)
            self._conn = sqlite3.connect(
                self.db_path,
                timeout=10.0,
                check_same_thread=False,
                isolation_level=None,
            )
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            self.journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")

        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def __enter__(self) -> BillingManager:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("BillingManager database connection is closed")

    def _begin(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def _commit(self) -> None:
        self._conn.execute("COMMIT")

    def _rollback(self) -> None:
        try:
            self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tenants (
                    tenant_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    allow_overage INTEGER NOT NULL,
                    spend_limit_usd REAL,
                    stripe_customer_id TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS api_keys (
                    key_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
                    key_prefix TEXT NOT NULL,
                    salt_hex TEXT NOT NULL,
                    key_hash_hex TEXT NOT NULL,
                    label TEXT NOT NULL DEFAULT 'default',
                    created_at TEXT NOT NULL,
                    revoked_at TEXT,
                    last_used_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_api_keys_prefix ON api_keys (key_prefix);
                CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys (tenant_id);

                CREATE TABLE IF NOT EXISTS rpm_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
                    ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_rpm_tenant_ts ON rpm_events (tenant_id, ts);

                CREATE TABLE IF NOT EXISTS monthly_usage (
                    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
                    month TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    units REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, month, metric)
                );

                CREATE TABLE IF NOT EXISTS usage_events (
                    event_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
                    month TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    units REAL NOT NULL,
                    ts_epoch REAL NOT NULL,
                    ts_iso TEXT NOT NULL,
                    request_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    exported_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_usage_events_tenant_month
                    ON usage_events (tenant_id, month, ts_epoch);
                """
            )

    def _row_to_tenant_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "tenant_id": row["tenant_id"],
            "name": row["name"],
            "plan": row["plan"],
            "status": row["status"],
            "allow_overage": bool(row["allow_overage"]),
            "spend_limit_usd": row["spend_limit_usd"],
            "stripe_customer_id": row["stripe_customer_id"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _require_tenant_row(self, tenant_id: str) -> sqlite3.Row:
        tid = _validate_tenant_id(tenant_id)
        row = self._conn.execute("SELECT * FROM tenants WHERE tenant_id = ?", (tid,)).fetchone()
        if row is None:
            raise KeyError(f"Tenant {tid!r} does not exist; call create_tenant({tid!r}, ...) first")
        return row

    def create_tenant(
        self,
        tenant_id: str,
        *,
        name: str = "",
        plan: str = "free",
        stripe_customer_id: str | None = None,
        allow_overage: bool | None = None,
        spend_limit_usd: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register a new tenant on a PLAN_TIERS plan."""
        tid = _validate_tenant_id(tenant_id)
        plan_name = _validate_plan(plan)
        tier = PLAN_TIERS[plan_name]
        eff_overage = bool(tier["allow_overage"]) if allow_overage is None else bool(allow_overage)
        eff_spend_limit: float | None = None
        if spend_limit_usd is not None:
            eff_spend_limit = _validate_nonneg_units(spend_limit_usd, allow_zero=True)
        cus_id = str(stripe_customer_id or f"cus_shobdo_{tid}").strip()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False, allow_nan=False)
        now_iso = _utc_iso()

        with self._lock:
            self._require_open()
            existing = self._conn.execute(
                "SELECT tenant_id FROM tenants WHERE tenant_id = ?", (tid,)
            ).fetchone()
            if existing is not None:
                raise ValueError(f"Tenant {tid!r} already exists")
            self._begin()
            try:
                self._conn.execute(
                    """
                    INSERT INTO tenants (
                        tenant_id, name, plan, status, allow_overage, spend_limit_usd,
                        stripe_customer_id, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tid,
                        str(name or tid),
                        plan_name,
                        1 if eff_overage else 0,
                        eff_spend_limit,
                        cus_id,
                        meta_json,
                        now_iso,
                        now_iso,
                    ),
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
            row = self._require_tenant_row(tid)
            return self._row_to_tenant_dict(row)

    def get_tenant(self, tenant_id: str) -> dict[str, Any] | None:
        tid = _validate_tenant_id(tenant_id)
        with self._lock:
            self._require_open()
            row = self._conn.execute("SELECT * FROM tenants WHERE tenant_id = ?", (tid,)).fetchone()
            return self._row_to_tenant_dict(row) if row is not None else None

    def update_tenant_plan(
        self,
        tenant_id: str,
        plan: str,
        *,
        allow_overage: bool | None = None,
        spend_limit_usd: float | None = None,
    ) -> dict[str, Any]:
        tid = _validate_tenant_id(tenant_id)
        plan_name = _validate_plan(plan)
        tier = PLAN_TIERS[plan_name]
        eff_overage = bool(tier["allow_overage"]) if allow_overage is None else bool(allow_overage)
        eff_spend: float | None = None
        if spend_limit_usd is not None:
            eff_spend = _validate_nonneg_units(spend_limit_usd, allow_zero=True)
        now_iso = _utc_iso()

        with self._lock:
            self._require_open()
            self._require_tenant_row(tid)
            self._begin()
            try:
                self._conn.execute(
                    """
                    UPDATE tenants
                    SET plan = ?, allow_overage = ?, spend_limit_usd = ?, updated_at = ?
                    WHERE tenant_id = ?
                    """,
                    (plan_name, 1 if eff_overage else 0, eff_spend, now_iso, tid),
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
            return self._row_to_tenant_dict(self._require_tenant_row(tid))

    def issue_key(self, tenant_id: str, *, label: str = "default") -> dict[str, Any]:
        """Issue a new salted SHA-256 hashed API key (`sk_shobdo_live_<token>`).

        Returns the plaintext `api_key` once; only the salt and SHA-256 digest are stored.
        """
        with self._lock:
            self._require_open()
            tenant_row = self._require_tenant_row(tenant_id)
            tid = tenant_row["tenant_id"]
            if tenant_row["status"] != "active":
                raise ValueError(f"Cannot issue key for inactive tenant {tid!r} (status={tenant_row['status']!r})")

            token = secrets.token_hex(24)
            api_key = f"{API_KEY_PREFIX}{token}"
            key_id = f"key_{secrets.token_hex(8)}"
            key_prefix = api_key[: len(API_KEY_PREFIX) + 8]
            salt_hex = secrets.token_hex(16)
            hash_hex = _hash_api_key(salt_hex, api_key)
            now_iso = _utc_iso()

            self._begin()
            try:
                self._conn.execute(
                    """
                    INSERT INTO api_keys (
                        key_id, tenant_id, key_prefix, salt_hex, key_hash_hex, label, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (key_id, tid, key_prefix, salt_hex, hash_hex, str(label or "default"), now_iso),
                )
                self._commit()
            except Exception:
                self._rollback()
                raise

            return {
                "key_id": key_id,
                "tenant_id": tid,
                "plan": tenant_row["plan"],
                "key_prefix": key_prefix,
                "label": str(label or "default"),
                "api_key": api_key,
                "created_at": now_iso,
            }

    def revoke_key(self, key_id_or_api_key: str) -> dict[str, Any]:
        """Revoke an API key by `key_id` or raw `sk_shobdo_live_...` secret."""
        target = str(key_id_or_api_key or "").strip()
        if not target:
            raise ValueError("key_id_or_api_key cannot be empty")
        now_iso = _utc_iso()

        with self._lock:
            self._require_open()
            matched_row: sqlite3.Row | None = None
            if target.startswith(API_KEY_PREFIX):
                prefix = target[: len(API_KEY_PREFIX) + 8]
                cands = self._conn.execute(
                    "SELECT * FROM api_keys WHERE key_prefix = ?", (prefix,)
                ).fetchall()
                for row in cands:
                    cand_hash = _hash_api_key(row["salt_hex"], target)
                    if hmac.compare_digest(cand_hash, row["key_hash_hex"]):
                        matched_row = row
                        break
            else:
                matched_row = self._conn.execute(
                    "SELECT * FROM api_keys WHERE key_id = ?", (target,)
                ).fetchone()

            if matched_row is None:
                raise KeyError(f"API key {target[:24]!r} not found")

            effective_revoked = matched_row["revoked_at"] or now_iso
            if matched_row["revoked_at"] is None:
                self._begin()
                try:
                    self._conn.execute(
                        "UPDATE api_keys SET revoked_at = ? WHERE key_id = ?",
                        (effective_revoked, matched_row["key_id"]),
                    )
                    self._commit()
                except Exception:
                    self._rollback()
                    raise

            return {
                "key_id": matched_row["key_id"],
                "tenant_id": matched_row["tenant_id"],
                "key_prefix": matched_row["key_prefix"],
                "revoked": True,
                "revoked_at": effective_revoked,
            }

    def verify_key(self, api_key: str) -> dict[str, Any]:
        """Verify an API key using salted SHA-256 and constant-time `hmac.compare_digest`."""
        raw = str(api_key or "").strip()
        if not raw.startswith(API_KEY_PREFIX) or len(raw) <= len(API_KEY_PREFIX) + 8:
            hmac.compare_digest(_DUMMY_HASH_HEX, _DUMMY_HASH_HEX)
            return {"valid": False, "status_code": 401, "reason": "invalid_key_format"}

        prefix = raw[: len(API_KEY_PREFIX) + 8]
        with self._lock:
            self._require_open()
            rows = self._conn.execute(
                """
                SELECT k.*, t.plan, t.status AS tenant_status
                FROM api_keys k
                JOIN tenants t ON t.tenant_id = k.tenant_id
                WHERE k.key_prefix = ?
                """,
                (prefix,),
            ).fetchall()

            matched: sqlite3.Row | None = None
            for row in rows:
                computed = _hash_api_key(row["salt_hex"], raw)
                if hmac.compare_digest(computed, row["key_hash_hex"]):
                    matched = row
                    break

            if matched is None:
                hmac.compare_digest(_DUMMY_HASH_HEX, _DUMMY_HASH_HEX)
                return {"valid": False, "status_code": 401, "reason": "invalid_api_key"}

            if matched["revoked_at"] is not None:
                return {
                    "valid": False,
                    "status_code": 401,
                    "reason": "revoked_key",
                    "key_id": matched["key_id"],
                    "tenant_id": matched["tenant_id"],
                }

            if matched["tenant_status"] != "active":
                return {
                    "valid": False,
                    "status_code": 403,
                    "reason": "inactive_tenant",
                    "key_id": matched["key_id"],
                    "tenant_id": matched["tenant_id"],
                }

            now_iso = _utc_iso()
            self._begin()
            try:
                self._conn.execute(
                    "UPDATE api_keys SET last_used_at = ? WHERE key_id = ?",
                    (now_iso, matched["key_id"]),
                )
                self._commit()
            except Exception:
                self._rollback()
                raise

            return {
                "valid": True,
                "status_code": 200,
                "key_id": matched["key_id"],
                "tenant_id": matched["tenant_id"],
                "plan": matched["plan"],
                "key_prefix": matched["key_prefix"],
                "label": matched["label"],
            }

    def list_keys(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._require_open()
            tid = self._require_tenant_row(tenant_id)["tenant_id"]
            rows = self._conn.execute(
                """
                SELECT key_id, tenant_id, key_prefix, label, created_at, revoked_at, last_used_at
                FROM api_keys WHERE tenant_id = ? ORDER BY created_at ASC
                """,
                (tid,),
            ).fetchall()
            return [
                {
                    "key_id": r["key_id"],
                    "tenant_id": r["tenant_id"],
                    "key_prefix": r["key_prefix"],
                    "label": r["label"],
                    "created_at": r["created_at"],
                    "revoked_at": r["revoked_at"],
                    "last_used_at": r["last_used_at"],
                    "active": r["revoked_at"] is None,
                }
                for r in rows
            ]

    def check_rate_limit(
        self,
        tenant_id: str,
        *,
        now: float | None = None,
        consume: bool = True,
    ) -> dict[str, Any]:
        """Enforce sliding-window 60-second per-tenant RPM limit.

        Returns HTTP 429 info with `retry_after_s` when the sliding window is exhausted.
        """
        ts = time.time() if now is None else float(now)
        if not math.isfinite(ts):
            raise ValueError(f"now must be finite, got {now!r}")
        window_s = 60.0
        cutoff = ts - window_s

        with self._lock:
            self._require_open()
            tenant_row = self._require_tenant_row(tenant_id)
            tid = tenant_row["tenant_id"]
            rpm_limit = int(PLAN_TIERS[tenant_row["plan"]]["rpm_limit"])

            self._begin()
            try:
                self._conn.execute(
                    "DELETE FROM rpm_events WHERE tenant_id = ? AND ts <= ?",
                    (tid, cutoff),
                )
                stat = self._conn.execute(
                    "SELECT COUNT(*) AS cnt, MIN(ts) AS min_ts FROM rpm_events WHERE tenant_id = ? AND ts > ?",
                    (tid, cutoff),
                ).fetchone()
                count = int(stat["cnt"]) if stat else 0
                min_ts = stat["min_ts"] if stat else None

                if count >= rpm_limit:
                    self._commit()
                    retry_after = 1.0 if min_ts is None else max(0.001, (float(min_ts) + window_s) - ts)
                    return {
                        "allowed": False,
                        "status_code": 429,
                        "error": "rate_limit_exceeded",
                        "tenant_id": tid,
                        "plan": tenant_row["plan"],
                        "limit_rpm": rpm_limit,
                        "current_rpm": count,
                        "remaining_rpm": 0,
                        "retry_after_s": round(retry_after, 3),
                        "window_seconds": 60,
                    }

                if consume:
                    self._conn.execute(
                        "INSERT INTO rpm_events (tenant_id, ts) VALUES (?, ?)",
                        (tid, ts),
                    )
                    count += 1
                self._commit()
            except Exception:
                self._rollback()
                raise

            return {
                "allowed": True,
                "status_code": 200,
                "tenant_id": tid,
                "plan": tenant_row["plan"],
                "limit_rpm": rpm_limit,
                "current_rpm": count,
                "remaining_rpm": max(0, rpm_limit - count),
                "retry_after_s": 0.0,
                "window_seconds": 60,
            }

    def _get_monthly_usage_map(self, tid: str, month_str: str) -> dict[str, float]:
        rows = self._conn.execute(
            "SELECT metric, units FROM monthly_usage WHERE tenant_id = ? AND month = ?",
            (tid, month_str),
        ).fetchall()
        out = {m: 0.0 for m in USAGE_METRICS}
        for r in rows:
            if r["metric"] in out:
                out[r["metric"]] = float(r["units"])
        return out

    def check_quota(
        self,
        tenant_id: str,
        metric: str,
        units: float = 1.0,
        *,
        month: str | None = None,
        enforce_included: bool = False,
    ) -> dict[str, Any]:
        """Check monthly included quota (and optional spend limit); returns 402 info when blocked."""
        m_name = _validate_metric(metric)
        req_units = _validate_nonneg_units(units, allow_zero=True)
        month_str = _resolve_month(month)

        with self._lock:
            self._require_open()
            tenant_row = self._require_tenant_row(tenant_id)
            tid = tenant_row["tenant_id"]
            plan_name = tenant_row["plan"]
            tier = PLAN_TIERS[plan_name]
            allow_overage = bool(tenant_row["allow_overage"])
            spend_limit_usd = tenant_row["spend_limit_usd"]
            usage_map = self._get_monthly_usage_map(tid, month_str)

            used = usage_map[m_name]
            included = float(tier["included_quotas"][m_name])
            projected = used + req_units
            remaining_before = max(0.0, included - used)
            in_overage = projected > included

            if in_overage and (not allow_overage or enforce_included):
                return {
                    "allowed": False,
                    "status_code": 402,
                    "error": "monthly_quota_exceeded",
                    "tenant_id": tid,
                    "plan": plan_name,
                    "month": month_str,
                    "metric": m_name,
                    "used": round(used, 6),
                    "requested": round(req_units, 6),
                    "included_quota": included,
                    "quota_remaining": round(remaining_before, 6),
                    "in_overage": True,
                    "overage_allowed": allow_overage,
                }

            if in_overage and spend_limit_usd is not None:
                projected_map = dict(usage_map)
                projected_map[m_name] = projected
                projected_subtotal = float(tier["monthly_usd"])
                for k in USAGE_METRICS:
                    ov_u = max(0.0, projected_map[k] - float(tier["included_quotas"][k]))
                    projected_subtotal += ov_u * float(tier["overage_rates_usd"][k])
                if projected_subtotal > float(spend_limit_usd):
                    return {
                        "allowed": False,
                        "status_code": 402,
                        "error": "spend_limit_exceeded",
                        "tenant_id": tid,
                        "plan": plan_name,
                        "month": month_str,
                        "metric": m_name,
                        "used": round(used, 6),
                        "requested": round(req_units, 6),
                        "included_quota": included,
                        "quota_remaining": round(remaining_before, 6),
                        "projected_subtotal_usd": round(projected_subtotal, 6),
                        "spend_limit_usd": float(spend_limit_usd),
                        "in_overage": True,
                        "overage_allowed": allow_overage,
                    }

            return {
                "allowed": True,
                "status_code": 200,
                "tenant_id": tid,
                "plan": plan_name,
                "month": month_str,
                "metric": m_name,
                "used": round(used, 6),
                "requested": round(req_units, 6),
                "included_quota": included,
                "quota_remaining": round(max(0.0, included - projected), 6),
                "in_overage": in_overage,
                "overage_allowed": allow_overage,
            }

    def record_usage(
        self,
        tenant_id: str,
        metric: str,
        units: float,
        *,
        month: str | None = None,
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Atomically record usage units into SQLite monthly aggregates and meter event log."""
        m_name = _validate_metric(metric)
        val = _validate_nonneg_units(units, allow_zero=True)
        ts_epoch = time.time() if timestamp is None else float(timestamp)
        if not math.isfinite(ts_epoch):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        month_str = _resolve_month(month, ts=ts_epoch)
        ts_iso = _utc_iso(ts_epoch)
        event_id = f"evt_shobdo_{secrets.token_hex(12)}"
        meta_json = json.dumps(metadata or {}, ensure_ascii=False, allow_nan=False)

        with self._lock:
            self._require_open()
            tenant_row = self._require_tenant_row(tenant_id)
            tid = tenant_row["tenant_id"]

            self._begin()
            try:
                self._conn.execute(
                    """
                    INSERT INTO monthly_usage (tenant_id, month, metric, units, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, month, metric) DO UPDATE SET
                        units = monthly_usage.units + excluded.units,
                        updated_at = excluded.updated_at
                    """,
                    (tid, month_str, m_name, val, ts_iso),
                )
                self._conn.execute(
                    """
                    INSERT INTO usage_events (
                        event_id, tenant_id, month, metric, units, ts_epoch, ts_iso, request_id, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (event_id, tid, month_str, m_name, val, ts_epoch, ts_iso, request_id, meta_json),
                )
                row = self._conn.execute(
                    "SELECT units FROM monthly_usage WHERE tenant_id = ? AND month = ? AND metric = ?",
                    (tid, month_str, m_name),
                ).fetchone()
                total_used = float(row["units"]) if row else val
                self._commit()
            except Exception:
                self._rollback()
                raise

            return {
                "event_id": event_id,
                "tenant_id": tid,
                "month": month_str,
                "metric": m_name,
                "recorded_units": round(val, 6),
                "total_month_units": round(total_used, 6),
                "timestamp": ts_iso,
                "request_id": request_id,
            }

    def authorize_request(
        self,
        api_key: str,
        metric: str,
        units: float = 1.0,
        *,
        now: float | None = None,
        month: str | None = None,
        record: bool = True,
        request_id: str | None = None,
        enforce_included: bool = False,
    ) -> dict[str, Any]:
        """Run full auth -> sliding-window RPM -> monthly quota gate (and optionally record usage)."""
        auth = self.verify_key(api_key)
        if not auth["valid"]:
            return {
                "allowed": False,
                "status_code": auth["status_code"],
                "error": auth["reason"],
                "auth": auth,
            }

        tid = auth["tenant_id"]
        rpm = self.check_rate_limit(tid, now=now, consume=True)
        if not rpm["allowed"]:
            return {
                "allowed": False,
                "status_code": 429,
                "error": rpm["error"],
                "retry_after_s": rpm["retry_after_s"],
                "tenant_id": tid,
                "plan": auth["plan"],
                "rate_limit": rpm,
            }

        quota = self.check_quota(
            tid,
            metric,
            units,
            month=month,
            enforce_included=enforce_included,
        )
        if not quota["allowed"]:
            return {
                "allowed": False,
                "status_code": 402,
                "error": quota["error"],
                "tenant_id": tid,
                "plan": auth["plan"],
                "rate_limit": rpm,
                "quota": quota,
            }

        recorded = None
        if record:
            recorded = self.record_usage(
                tid,
                metric,
                units,
                month=month,
                request_id=request_id,
                timestamp=now,
            )

        return {
            "allowed": True,
            "status_code": 200,
            "tenant_id": tid,
            "plan": auth["plan"],
            "key_id": auth["key_id"],
            "rate_limit": rpm,
            "quota": quota,
            "recorded": recorded,
        }

    def get_usage_summary(self, tenant_id: str, month: str | None = None) -> dict[str, Any]:
        """Compute monthly USD & BDT invoice, remaining quotas, and gross margin vs cloud baseline."""
        month_str = _resolve_month(month)

        with self._lock:
            self._require_open()
            tenant_row = self._require_tenant_row(tenant_id)
            tid = tenant_row["tenant_id"]
            plan_name = tenant_row["plan"]
            tier = PLAN_TIERS[plan_name]
            usage_map = self._get_monthly_usage_map(tid, month_str)

            base_usd = float(tier["monthly_usd"])
            base_bdt = float(tier["monthly_bdt"])
            overage_usd_total = 0.0
            overage_bdt_total = 0.0
            cloud_baseline_total = 0.0
            variable_cogs_total = 0.0

            per_metric: dict[str, dict[str, Any]] = {}
            quota_remaining: dict[str, float] = {}

            for metric in USAGE_METRICS:
                used = float(usage_map[metric])
                included = float(tier["included_quotas"][metric])
                remaining = max(0.0, included - used)
                overage_units = max(0.0, used - included)

                rate_usd = float(tier["overage_rates_usd"][metric])
                rate_bdt = float(tier["overage_rates_bdt"][metric])
                ov_usd = overage_units * rate_usd
                ov_bdt = overage_units * rate_bdt

                cloud_cost = used * float(CLOUD_BASELINE_RATES_USD[metric])
                cpu_cogs = used * float(SHOBDO_CPU_COGS_USD[metric])

                overage_usd_total += ov_usd
                overage_bdt_total += ov_bdt
                cloud_baseline_total += cloud_cost
                variable_cogs_total += cpu_cogs
                quota_remaining[metric] = round(remaining, 6)

                per_metric[metric] = {
                    "used": round(used, 6),
                    "included_quota": included,
                    "quota_remaining": round(remaining, 6),
                    "overage_units": round(overage_units, 6),
                    "unit_rate_usd": rate_usd,
                    "unit_rate_bdt": rate_bdt,
                    "overage_usd": round(ov_usd, 6),
                    "overage_bdt": round(ov_bdt, 4),
                    "cloud_baseline_usd": round(cloud_cost, 6),
                    "shobdo_cogs_usd": round(cpu_cogs, 6),
                }

            subtotal_usd = base_usd + overage_usd_total
            subtotal_bdt = base_bdt + overage_bdt_total
            shobdo_compute_cost_usd = variable_cogs_total + float(tier["platform_overhead_usd"])
            gross_margin_usd = subtotal_usd - shobdo_compute_cost_usd
            gross_margin_pct = (
                (gross_margin_usd / subtotal_usd) * 100.0 if subtotal_usd > 0.0 else 0.0
            )
            customer_savings_usd = cloud_baseline_total - subtotal_usd
            customer_savings_pct = (
                (customer_savings_usd / cloud_baseline_total) * 100.0
                if cloud_baseline_total > 0.0
                else 0.0
            )

            return {
                "tenant_id": tid,
                "name": tenant_row["name"],
                "plan": plan_name,
                "month": month_str,
                "bdt_per_usd": BDT_PER_USD,
                "rpm_limit": int(tier["rpm_limit"]),
                "allow_overage": bool(tenant_row["allow_overage"]),
                "base_fee_usd": round(base_usd, 2),
                "base_fee_bdt": round(base_bdt, 2),
                "overage_usd": round(overage_usd_total, 6),
                "overage_bdt": round(overage_bdt_total, 4),
                "subtotal_usd": round(subtotal_usd, 6),
                "subtotal_bdt": round(subtotal_bdt, 4),
                "quota_remaining": quota_remaining,
                "usage": per_metric,
                "cloud_baseline_usd": round(cloud_baseline_total, 6),
                "shobdo_compute_cost_usd": round(shobdo_compute_cost_usd, 6),
                "gross_margin_usd": round(gross_margin_usd, 6),
                "gross_margin_pct": round(gross_margin_pct, 2),
                "gross_margin_vs_cloud_baseline": {
                    "shobdo_cost_usd": round(shobdo_compute_cost_usd, 6),
                    "cloud_baseline_usd": round(cloud_baseline_total, 6),
                    "customer_savings_usd": round(customer_savings_usd, 6),
                    "customer_savings_pct": round(customer_savings_pct, 2),
                    "shobdo_gross_margin_usd": round(gross_margin_usd, 6),
                    "shobdo_gross_margin_pct": round(gross_margin_pct, 2),
                },
            }

    def export_stripe_meter_events(
        self,
        tenant_id: str | None = None,
        *,
        month: str | None = None,
        unexported_only: bool = False,
        mark_exported: bool = False,
    ) -> list[dict[str, Any]]:
        """Emit Stripe v2 Billing Meter Event JSON objects (`POST /v2/billing/meter_events` contract)."""
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            clauses.append("e.tenant_id = ?")
            params.append(_validate_tenant_id(tenant_id))
        if month is not None:
            clauses.append("e.month = ?")
            params.append(_resolve_month(month))
        if unexported_only:
            clauses.append("e.exported_at IS NULL")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock:
            self._require_open()
            if tenant_id is not None:
                self._require_tenant_row(tenant_id)

            rows = self._conn.execute(
                f"""
                SELECT e.event_id, e.tenant_id, e.month, e.metric, e.units, e.ts_iso,
                       t.plan, t.stripe_customer_id
                FROM usage_events e
                JOIN tenants t ON t.tenant_id = e.tenant_id
                {where_sql}
                ORDER BY e.ts_epoch ASC, e.rowid ASC
                """,
                tuple(params),
            ).fetchall()

            events: list[dict[str, Any]] = []
            event_ids: list[str] = []
            for row in rows:
                eid = row["event_id"]
                event_ids.append(eid)
                events.append(
                    {
                        "object": "v2.billing.meter_event",
                        "event_name": f"shobdo.{row['metric']}",
                        "identifier": eid,
                        "timestamp": row["ts_iso"],
                        "payload": {
                            "stripe_customer_id": row["stripe_customer_id"],
                            "value": _format_meter_value(float(row["units"])),
                            "tenant_id": row["tenant_id"],
                            "metric": row["metric"],
                            "plan": row["plan"],
                            "month": row["month"],
                        },
                    }
                )

            if mark_exported and event_ids:
                now_iso = _utc_iso()
                self._begin()
                try:
                    self._conn.executemany(
                        "UPDATE usage_events SET exported_at = ? WHERE event_id = ?",
                        [(now_iso, eid) for eid in event_ids],
                    )
                    self._commit()
                except Exception:
                    self._rollback()
                    raise

            return events


__all__ = [
    "API_KEY_PREFIX",
    "BDT_PER_USD",
    "BillingManager",
    "CLOUD_BASELINE_RATES_USD",
    "PLAN_TIERS",
    "SHOBDO_CPU_COGS_USD",
    "USAGE_METRICS",
]
