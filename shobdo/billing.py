# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0

"""Zero-dependency SQLite-WAL enterprise metering, auth, quota & Stripe v2 billing module."""

from __future__ import annotations

from contextlib import contextmanager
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
from typing import Any, Iterator

API_KEY_PREFIX, BDT_PER_USD = "sk_shobdo_live_", 120.0
USAGE_METRICS: tuple[str, ...] = (
    "asr_audio_sec", "tts_1k_chars", "ocr_pages", "sense_1k_tokens",
    "embed_1k_tokens", "guard_scans", "rag_queries", "doc_extractions",
)
_METRIC_SET, _DUMMY_HASH_HEX = frozenset(USAGE_METRICS), "0" * 64
_TENANT_ID_RE, _MONTH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"), re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")

_BY_METRIC = lambda vals: dict(zip(USAGE_METRICS, vals))
CLOUD_BASELINE_RATES_USD: dict[str, float] = _BY_METRIC((0.000100, 0.030000, 0.005000, 0.005000, 0.000130, 0.001000, 0.008000, 0.015000))
SHOBDO_CPU_COGS_USD: dict[str, float] = _BY_METRIC((0.0000015, 0.0001800, 0.0000400, 0.0000150, 0.0000015, 0.0000060, 0.0000450, 0.0000900))

_TIER_SPECS = (
    ("free", "Free Developer", 0.0, 0.0, 15, False, 0.0, (1800.0, 25.0, 50.0, 100.0, 200.0, 500.0, 100.0, 25.0), (0.0,) * 8),
    ("starter", "Starter", 49.0, 5900.0, 120, True, 2.0, (36000.0, 500.0, 2000.0, 5000.0, 10000.0, 25000.0, 5000.0, 1000.0), (0.000040, 0.006000, 0.001200, 0.000500, 0.000050, 0.000250, 0.001500, 0.003000)),
    ("pro", "Pro", 299.0, 35900.0, 600, True, 12.0, (360000.0, 5000.0, 20000.0, 50000.0, 100000.0, 250000.0, 50000.0, 10000.0), (0.000030, 0.004000, 0.000800, 0.000350, 0.000035, 0.000150, 0.001000, 0.002000)),
    ("enterprise", "Enterprise", 1999.0, 239900.0, 3000, True, 75.0, (3600000.0, 50000.0, 200000.0, 500000.0, 1000000.0, 2500000.0, 500000.0, 100000.0), (0.000020, 0.002500, 0.000500, 0.000200, 0.000020, 0.000080, 0.000600, 0.001200)),
)
PLAN_TIERS: dict[str, dict[str, Any]] = {
    n: {"name": n, "display_name": dn, "monthly_usd": mu, "monthly_bdt": mb, "rpm_limit": rpm, "allow_overage": ao,
        "platform_overhead_usd": po, "included_quotas": _BY_METRIC(iq),
        "overage_rates_usd": (ov := _BY_METRIC(or_)), "overage_rates_bdt": {k: round(v * BDT_PER_USD, 6) for k, v in ov.items()}}
    for n, dn, mu, mb, rpm, ao, po, iq, or_ in _TIER_SPECS
}


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_month(month: str | None = None, ts: float | None = None) -> str:
    if month is None:
        return datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=timezone.utc).strftime("%Y-%m")
    if not _MONTH_RE.match(c := str(month).strip()):
        raise ValueError(f"Invalid billing month {month!r}; expected 'YYYY-MM' (e.g. '2026-12')")
    return c


def _validate_tenant_id(tenant_id: str) -> str:
    if not _TENANT_ID_RE.match(c := str(tenant_id or "").strip()):
        raise ValueError(f"Invalid tenant_id {tenant_id!r}; expected 1..128 chars matching [A-Za-z0-9._:-]")
    return c


def _validate_plan(plan: str) -> str:
    if (c := str(plan or "").strip().lower()) not in PLAN_TIERS:
        raise ValueError(f"Unknown plan {plan!r}; expected one of: {', '.join(PLAN_TIERS)}")
    return c


def _validate_metric(metric: str) -> str:
    if (c := str(metric or "").strip()) not in _METRIC_SET:
        raise ValueError(f"Unknown usage metric {metric!r}; expected one of: {', '.join(USAGE_METRICS)}")
    return c


def _validate_nonneg_units(units: float, *, allow_zero: bool = True) -> float:
    if isinstance(units, bool):
        raise ValueError(f"units must be numeric, got bool {units!r}")
    val = float(units)
    if not math.isfinite(val) or val < 0.0 or (not allow_zero and val <= 0.0):
        raise ValueError(f"units must be finite non-negative, got {units!r}")
    return val


def _hash_api_key(salt_hex: str, api_key: str) -> str:
    return hashlib.sha256(f"{salt_hex}:{api_key}".encode("utf-8")).hexdigest()


def _format_meter_value(units: float) -> str:
    return str(int(units)) if float(units).is_integer() else f"{units:.6f}".rstrip("0").rstrip(".")


class BillingManager:
    """Thread-safe SQLite-WAL billing, auth, sliding-window RPM, quota & Stripe v2 meter manager."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock, self._closed = threading.RLock(), False
        if db_path is None or str(db_path).strip() == ":memory:":
            self.db_path, self.journal_mode = ":memory:", "memory"
            self._conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        else:
            p = Path(db_path).expanduser(); p.parent.mkdir(parents=True, exist_ok=True); self.db_path = str(p)
            self._conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False, isolation_level=None)
            row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            self.journal_mode = str(row[0]).lower() if row else "unknown"
            self._conn.execute("PRAGMA synchronous=NORMAL;"); self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON;")
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS tenants (tenant_id TEXT PRIMARY KEY, name TEXT NOT NULL, plan TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active', allow_overage INTEGER NOT NULL, spend_limit_usd REAL,
                    stripe_customer_id TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS api_keys (key_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
                    key_prefix TEXT NOT NULL, salt_hex TEXT NOT NULL, key_hash_hex TEXT NOT NULL, label TEXT NOT NULL DEFAULT 'default',
                    created_at TEXT NOT NULL, revoked_at TEXT, last_used_at TEXT);
                CREATE INDEX IF NOT EXISTS idx_api_keys_prefix ON api_keys (key_prefix);
                CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys (tenant_id);
                CREATE TABLE IF NOT EXISTS rpm_events (id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE, ts REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS idx_rpm_tenant_ts ON rpm_events (tenant_id, ts);
                CREATE TABLE IF NOT EXISTS monthly_usage (tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
                    month TEXT NOT NULL, metric TEXT NOT NULL, units REAL NOT NULL DEFAULT 0.0, updated_at TEXT NOT NULL, PRIMARY KEY (tenant_id, month, metric));
                CREATE TABLE IF NOT EXISTS usage_events (event_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
                    month TEXT NOT NULL, metric TEXT NOT NULL, units REAL NOT NULL, ts_epoch REAL NOT NULL, ts_iso TEXT NOT NULL,
                    request_id TEXT, metadata_json TEXT NOT NULL DEFAULT '{}', exported_at TEXT);
                CREATE INDEX IF NOT EXISTS idx_usage_events_tenant_month ON usage_events (tenant_id, month, ts_epoch);
            """)

    def __enter__(self) -> BillingManager: return self
    def __exit__(self, *_: Any) -> None: self.close()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close(); self._closed = True

    @contextmanager
    def _tx(self) -> Iterator[None]:
        if self._closed: raise RuntimeError("BillingManager database connection is closed")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except Exception:
            try: self._conn.execute("ROLLBACK")
            except sqlite3.Error: pass
            raise

    def _require_open(self) -> None:
        if self._closed: raise RuntimeError("BillingManager database connection is closed")

    def _row_to_tenant_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {k: row[k] for k in ("tenant_id", "name", "plan", "status", "spend_limit_usd", "stripe_customer_id", "created_at", "updated_at")} | {
            "allow_overage": bool(row["allow_overage"]), "metadata": json.loads(row["metadata_json"])
        }

    def _require_tenant_row(self, tenant_id: str) -> sqlite3.Row:
        tid = _validate_tenant_id(tenant_id)
        if (row := self._conn.execute("SELECT * FROM tenants WHERE tenant_id = ?", (tid,)).fetchone()) is None:
            raise KeyError(f"Tenant {tid!r} does not exist; call create_tenant({tid!r}, ...) first")
        return row

    def create_tenant(self, tenant_id: str, *, name: str = "", plan: str = "free", stripe_customer_id: str | None = None,
                      allow_overage: bool | None = None, spend_limit_usd: float | None = None, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        tid, pname = _validate_tenant_id(tenant_id), _validate_plan(plan)
        eff_ov = bool(PLAN_TIERS[pname]["allow_overage"]) if allow_overage is None else bool(allow_overage)
        eff_lim = _validate_nonneg_units(spend_limit_usd, allow_zero=True) if spend_limit_usd is not None else None
        cus_id, meta_j, now = str(stripe_customer_id or f"cus_shobdo_{tid}").strip(), json.dumps(metadata or {}, ensure_ascii=False, allow_nan=False), _utc_iso()
        with self._lock:
            self._require_open()
            if self._conn.execute("SELECT tenant_id FROM tenants WHERE tenant_id = ?", (tid,)).fetchone() is not None:
                raise ValueError(f"Tenant {tid!r} already exists")
            with self._tx():
                self._conn.execute(
                    "INSERT INTO tenants (tenant_id, name, plan, status, allow_overage, spend_limit_usd, stripe_customer_id, metadata_json, created_at, updated_at) VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)",
                    (tid, str(name or tid), pname, int(eff_ov), eff_lim, cus_id, meta_j, now, now),
                )
            return self._row_to_tenant_dict(self._require_tenant_row(tid))

    def get_tenant(self, tenant_id: str) -> dict[str, Any] | None:
        tid = _validate_tenant_id(tenant_id)
        with self._lock:
            self._require_open()
            row = self._conn.execute("SELECT * FROM tenants WHERE tenant_id = ?", (tid,)).fetchone()
            return self._row_to_tenant_dict(row) if row is not None else None

    def update_tenant_plan(self, tenant_id: str, plan: str, *, allow_overage: bool | None = None, spend_limit_usd: float | None = None) -> dict[str, Any]:
        tid, pname = _validate_tenant_id(tenant_id), _validate_plan(plan)
        eff_ov = bool(PLAN_TIERS[pname]["allow_overage"]) if allow_overage is None else bool(allow_overage)
        eff_lim = _validate_nonneg_units(spend_limit_usd, allow_zero=True) if spend_limit_usd is not None else None
        with self._lock:
            self._require_open(); self._require_tenant_row(tid)
            with self._tx():
                self._conn.execute("UPDATE tenants SET plan = ?, allow_overage = ?, spend_limit_usd = ?, updated_at = ? WHERE tenant_id = ?", (pname, int(eff_ov), eff_lim, _utc_iso(), tid))
            return self._row_to_tenant_dict(self._require_tenant_row(tid))

    def issue_key(self, tenant_id: str, *, label: str = "default") -> dict[str, Any]:
        with self._lock:
            self._require_open()
            trow = self._require_tenant_row(tenant_id)
            tid = trow["tenant_id"]
            if trow["status"] != "active": raise ValueError(f"Cannot issue key for inactive tenant {tid!r} (status={trow['status']!r})")
            api_key = f"{API_KEY_PREFIX}{secrets.token_hex(24)}"
            kid, kpref, salt, now = f"key_{secrets.token_hex(8)}", api_key[: len(API_KEY_PREFIX) + 8], secrets.token_hex(16), _utc_iso()
            with self._tx():
                self._conn.execute("INSERT INTO api_keys (key_id, tenant_id, key_prefix, salt_hex, key_hash_hex, label, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                   (kid, tid, kpref, salt, _hash_api_key(salt, api_key), str(label or "default"), now))
            return {"key_id": kid, "tenant_id": tid, "plan": trow["plan"], "key_prefix": kpref, "label": str(label or "default"), "api_key": api_key, "created_at": now}

    def revoke_key(self, key_id_or_api_key: str) -> dict[str, Any]:
        if not (target := str(key_id_or_api_key or "").strip()): raise ValueError("key_id_or_api_key cannot be empty")
        with self._lock:
            self._require_open()
            if target.startswith(API_KEY_PREFIX):
                cands = self._conn.execute("SELECT * FROM api_keys WHERE key_prefix = ?", (target[: len(API_KEY_PREFIX) + 8],)).fetchall()
                row = next((r for r in cands if hmac.compare_digest(_hash_api_key(r["salt_hex"], target), r["key_hash_hex"])), None)
            else:
                row = self._conn.execute("SELECT * FROM api_keys WHERE key_id = ?", (target,)).fetchone()
            if row is None: raise KeyError(f"API key {target[:24]!r} not found")
            rev_at = row["revoked_at"] or _utc_iso()
            if row["revoked_at"] is None:
                with self._tx():
                    self._conn.execute("UPDATE api_keys SET revoked_at = ? WHERE key_id = ?", (rev_at, row["key_id"]))
            return {"key_id": row["key_id"], "tenant_id": row["tenant_id"], "key_prefix": row["key_prefix"], "revoked": True, "revoked_at": rev_at}

    def verify_key(self, api_key: str) -> dict[str, Any]:
        raw = str(api_key or "").strip()
        if not raw.startswith(API_KEY_PREFIX) or len(raw) <= len(API_KEY_PREFIX) + 8:
            hmac.compare_digest(_DUMMY_HASH_HEX, _DUMMY_HASH_HEX)
            return {"valid": False, "status_code": 401, "reason": "invalid_key_format"}
        pref = raw[: len(API_KEY_PREFIX) + 8]
        with self._lock:
            self._require_open()
            rows = self._conn.execute("SELECT k.*, t.plan, t.status AS tenant_status FROM api_keys k JOIN tenants t ON t.tenant_id = k.tenant_id WHERE k.key_prefix = ?", (pref,)).fetchall()
            matched = next((r for r in rows if hmac.compare_digest(_hash_api_key(r["salt_hex"], raw), r["key_hash_hex"])), None)
            if matched is None:
                hmac.compare_digest(_DUMMY_HASH_HEX, _DUMMY_HASH_HEX)
                return {"valid": False, "status_code": 401, "reason": "invalid_api_key"}
            if matched["revoked_at"] is not None:
                return {"valid": False, "status_code": 401, "reason": "revoked_key", "key_id": matched["key_id"], "tenant_id": matched["tenant_id"]}
            if matched["tenant_status"] != "active":
                return {"valid": False, "status_code": 403, "reason": "inactive_tenant", "key_id": matched["key_id"], "tenant_id": matched["tenant_id"]}
            with self._tx():
                self._conn.execute("UPDATE api_keys SET last_used_at = ? WHERE key_id = ?", (_utc_iso(), matched["key_id"]))
            return {"valid": True, "status_code": 200, "key_id": matched["key_id"], "tenant_id": matched["tenant_id"],
                    "plan": matched["plan"], "key_prefix": matched["key_prefix"], "label": matched["label"]}

    def list_keys(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._require_open(); tid = self._require_tenant_row(tenant_id)["tenant_id"]
            rows = self._conn.execute("SELECT key_id, tenant_id, key_prefix, label, created_at, revoked_at, last_used_at FROM api_keys WHERE tenant_id = ? ORDER BY created_at ASC", (tid,)).fetchall()
            return [{**{k: r[k] for k in ("key_id", "tenant_id", "key_prefix", "label", "created_at", "revoked_at", "last_used_at")}, "active": r["revoked_at"] is None} for r in rows]

    def check_rate_limit(self, tenant_id: str, *, now: float | None = None, consume: bool = True) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        if not math.isfinite(ts): raise ValueError(f"now must be finite, got {now!r}")
        cutoff = ts - 60.0
        with self._lock:
            self._require_open(); trow = self._require_tenant_row(tenant_id); tid = trow["tenant_id"]
            rpm_limit = int(PLAN_TIERS[trow["plan"]]["rpm_limit"])
            with self._tx():
                self._conn.execute("DELETE FROM rpm_events WHERE tenant_id = ? AND ts <= ?", (tid, cutoff))
                stat = self._conn.execute("SELECT COUNT(*) AS cnt, MIN(ts) AS min_ts FROM rpm_events WHERE tenant_id = ? AND ts > ?", (tid, cutoff)).fetchone()
                count, min_ts = int(stat["cnt"]) if stat else 0, stat["min_ts"] if stat else None
                if count >= rpm_limit:
                    retry = 1.0 if min_ts is None else max(0.001, (float(min_ts) + 60.0) - ts)
                    return {"allowed": False, "status_code": 429, "error": "rate_limit_exceeded", "tenant_id": tid, "plan": trow["plan"],
                            "limit_rpm": rpm_limit, "current_rpm": count, "remaining_rpm": 0, "retry_after_s": round(retry, 3), "window_seconds": 60}
                if consume:
                    self._conn.execute("INSERT INTO rpm_events (tenant_id, ts) VALUES (?, ?)", (tid, ts)); count += 1
            return {"allowed": True, "status_code": 200, "tenant_id": tid, "plan": trow["plan"], "limit_rpm": rpm_limit,
                    "current_rpm": count, "remaining_rpm": max(0, rpm_limit - count), "retry_after_s": 0.0, "window_seconds": 60}

    def _get_monthly_usage_map(self, tid: str, month_str: str) -> dict[str, float]:
        out = {m: 0.0 for m in USAGE_METRICS}
        for r in self._conn.execute("SELECT metric, units FROM monthly_usage WHERE tenant_id = ? AND month = ?", (tid, month_str)).fetchall():
            if r["metric"] in out: out[r["metric"]] = float(r["units"])
        return out

    def check_quota(self, tenant_id: str, metric: str, units: float = 1.0, *, month: str | None = None, enforce_included: bool = False) -> dict[str, Any]:
        m_name, req_u, month_str = _validate_metric(metric), _validate_nonneg_units(units, allow_zero=True), _resolve_month(month)
        with self._lock:
            self._require_open(); trow = self._require_tenant_row(tenant_id); tid, pname = trow["tenant_id"], trow["plan"]
            tier, allow_ov, spend_lim = PLAN_TIERS[pname], bool(trow["allow_overage"]), trow["spend_limit_usd"]
            umap = self._get_monthly_usage_map(tid, month_str)
            used, inc = umap[m_name], float(tier["included_quotas"][m_name])
            proj = used + req_u; in_ov = proj > inc
            base = {"tenant_id": tid, "plan": pname, "month": month_str, "metric": m_name, "used": round(used, 6),
                    "requested": round(req_u, 6), "included_quota": inc, "in_overage": in_ov, "overage_allowed": allow_ov}
            if in_ov and (not allow_ov or enforce_included):
                return {**base, "allowed": False, "status_code": 402, "error": "monthly_quota_exceeded", "quota_remaining": round(max(0.0, inc - used), 6)}
            if in_ov and spend_lim is not None:
                pmap = {**umap, m_name: proj}
                proj_sub = float(tier["monthly_usd"]) + sum(max(0.0, pmap[k] - float(tier["included_quotas"][k])) * float(tier["overage_rates_usd"][k]) for k in USAGE_METRICS)
                if proj_sub > float(spend_lim):
                    return {**base, "allowed": False, "status_code": 402, "error": "spend_limit_exceeded",
                            "quota_remaining": round(max(0.0, inc - used), 6), "projected_subtotal_usd": round(proj_sub, 6), "spend_limit_usd": float(spend_lim)}
            return {**base, "allowed": True, "status_code": 200, "quota_remaining": round(max(0.0, inc - proj), 6)}

    def record_usage(self, tenant_id: str, metric: str, units: float, *, month: str | None = None,
                     request_id: str | None = None, metadata: dict[str, Any] | None = None, timestamp: float | None = None) -> dict[str, Any]:
        m_name, val = _validate_metric(metric), _validate_nonneg_units(units, allow_zero=True)
        ts_ep = time.time() if timestamp is None else float(timestamp)
        if not math.isfinite(ts_ep): raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        month_str, ts_iso, eid, meta_j = _resolve_month(month, ts=ts_ep), _utc_iso(ts_ep), f"evt_shobdo_{secrets.token_hex(12)}", json.dumps(metadata or {}, ensure_ascii=False, allow_nan=False)
        with self._lock:
            self._require_open(); tid = self._require_tenant_row(tenant_id)["tenant_id"]
            with self._tx():
                self._conn.execute(
                    "INSERT INTO monthly_usage (tenant_id, month, metric, units, updated_at) VALUES (?, ?, ?, ?, ?) ON CONFLICT(tenant_id, month, metric) DO UPDATE SET units = monthly_usage.units + excluded.units, updated_at = excluded.updated_at",
                    (tid, month_str, m_name, val, ts_iso),
                )
                self._conn.execute(
                    "INSERT INTO usage_events (event_id, tenant_id, month, metric, units, ts_epoch, ts_iso, request_id, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (eid, tid, month_str, m_name, val, ts_ep, ts_iso, request_id, meta_j),
                )
                row = self._conn.execute("SELECT units FROM monthly_usage WHERE tenant_id = ? AND month = ? AND metric = ?", (tid, month_str, m_name)).fetchone()
                tot = float(row["units"]) if row else val
            return {"event_id": eid, "tenant_id": tid, "month": month_str, "metric": m_name, "recorded_units": round(val, 6), "total_month_units": round(tot, 6), "timestamp": ts_iso, "request_id": request_id}

    def authorize_request(self, api_key: str, metric: str, units: float = 1.0, *, now: float | None = None,
                          month: str | None = None, record: bool = True, request_id: str | None = None, enforce_included: bool = False) -> dict[str, Any]:
        if not (auth := self.verify_key(api_key))["valid"]:
            return {"allowed": False, "status_code": auth["status_code"], "error": auth["reason"], "auth": auth}
        tid, plan = auth["tenant_id"], auth["plan"]
        if not (rpm := self.check_rate_limit(tid, now=now, consume=True))["allowed"]:
            return {"allowed": False, "status_code": 429, "error": rpm["error"], "retry_after_s": rpm["retry_after_s"], "tenant_id": tid, "plan": plan, "rate_limit": rpm}
        if not (quota := self.check_quota(tid, metric, units, month=month, enforce_included=enforce_included))["allowed"]:
            return {"allowed": False, "status_code": 402, "error": quota["error"], "tenant_id": tid, "plan": plan, "rate_limit": rpm, "quota": quota}
        rec = self.record_usage(tid, metric, units, month=month, request_id=request_id, timestamp=now) if record else None
        return {"allowed": True, "status_code": 200, "tenant_id": tid, "plan": plan, "key_id": auth["key_id"], "rate_limit": rpm, "quota": quota, "recorded": rec}

    def get_usage_summary(self, tenant_id: str, month: str | None = None) -> dict[str, Any]:
        month_str = _resolve_month(month)
        with self._lock:
            self._require_open(); trow = self._require_tenant_row(tenant_id); tid, pname = trow["tenant_id"], trow["plan"]
            tier, umap = PLAN_TIERS[pname], self._get_monthly_usage_map(tid, month_str)
            base_u, base_b = float(tier["monthly_usd"]), float(tier["monthly_bdt"])
            ov_u_tot = ov_b_tot = cloud_tot = cogs_tot = 0.0
            per_metric, quota_rem = {}, {}
            for m in USAGE_METRICS:
                used, inc = float(umap[m]), float(tier["included_quotas"][m])
                rem, ov = max(0.0, inc - used), max(0.0, used - inc)
                ru, rb = float(tier["overage_rates_usd"][m]), float(tier["overage_rates_bdt"][m])
                ov_u, ov_b, cc, cg = ov * ru, ov * rb, used * float(CLOUD_BASELINE_RATES_USD[m]), used * float(SHOBDO_CPU_COGS_USD[m])
                ov_u_tot += ov_u; ov_b_tot += ov_b; cloud_tot += cc; cogs_tot += cg; quota_rem[m] = round(rem, 6)
                per_metric[m] = {"used": round(used, 6), "included_quota": inc, "quota_remaining": round(rem, 6), "overage_units": round(ov, 6),
                                 "unit_rate_usd": ru, "unit_rate_bdt": rb, "overage_usd": round(ov_u, 6), "overage_bdt": round(ov_b, 4),
                                 "cloud_baseline_usd": round(cc, 6), "shobdo_cogs_usd": round(cg, 6)}
            sub_u, sub_b = base_u + ov_u_tot, base_b + ov_b_tot
            comp_cost = cogs_tot + float(tier["platform_overhead_usd"])
            gm_u, sav_u = sub_u - comp_cost, cloud_tot - sub_u
            gm_pct = (gm_u / sub_u) * 100.0 if sub_u > 0.0 else 0.0
            sav_pct = (sav_u / cloud_tot) * 100.0 if cloud_tot > 0.0 else 0.0
            return {
                "tenant_id": tid, "name": trow["name"], "plan": pname, "month": month_str, "bdt_per_usd": BDT_PER_USD,
                "rpm_limit": int(tier["rpm_limit"]), "allow_overage": bool(trow["allow_overage"]),
                "base_fee_usd": round(base_u, 2), "base_fee_bdt": round(base_b, 2),
                "overage_usd": round(ov_u_tot, 6), "overage_bdt": round(ov_b_tot, 4),
                "subtotal_usd": round(sub_u, 6), "subtotal_bdt": round(sub_b, 4), "quota_remaining": quota_rem, "usage": per_metric,
                "cloud_baseline_usd": round(cloud_tot, 6), "shobdo_compute_cost_usd": round(comp_cost, 6),
                "gross_margin_usd": round(gm_u, 6), "gross_margin_pct": round(gm_pct, 2),
                "gross_margin_vs_cloud_baseline": {"shobdo_cost_usd": round(comp_cost, 6), "cloud_baseline_usd": round(cloud_tot, 6),
                                                   "customer_savings_usd": round(sav_u, 6), "customer_savings_pct": round(sav_pct, 2),
                                                   "shobdo_gross_margin_usd": round(gm_u, 6), "shobdo_gross_margin_pct": round(gm_pct, 2)},
            }

    def export_stripe_meter_events(self, tenant_id: str | None = None, *, month: str | None = None,
                                   unexported_only: bool = False, mark_exported: bool = False) -> list[dict[str, Any]]:
        clauses, params = [], []
        if tenant_id is not None: clauses.append("e.tenant_id = ?"); params.append(_validate_tenant_id(tenant_id))
        if month is not None: clauses.append("e.month = ?"); params.append(_resolve_month(month))
        if unexported_only: clauses.append("e.exported_at IS NULL")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            self._require_open()
            if tenant_id is not None: self._require_tenant_row(tenant_id)
            rows = self._conn.execute(
                f"SELECT e.event_id, e.tenant_id, e.month, e.metric, e.units, e.ts_iso, t.plan, t.stripe_customer_id FROM usage_events e JOIN tenants t ON t.tenant_id = e.tenant_id {where_sql} ORDER BY e.ts_epoch ASC, e.rowid ASC",
                tuple(params),
            ).fetchall()
            events = [{
                "object": "v2.billing.meter_event", "event_name": f"shobdo.{r['metric']}", "identifier": r["event_id"], "timestamp": r["ts_iso"],
                "payload": {"stripe_customer_id": r["stripe_customer_id"], "value": _format_meter_value(float(r["units"])),
                            "tenant_id": r["tenant_id"], "metric": r["metric"], "plan": r["plan"], "month": r["month"]},
            } for r in rows]
            if mark_exported and rows:
                now = _utc_iso()
                with self._tx():
                    self._conn.executemany("UPDATE usage_events SET exported_at = ? WHERE event_id = ?", [(now, r["event_id"]) for r in rows])
            return events


__all__ = ["API_KEY_PREFIX", "BDT_PER_USD", "BillingManager", "CLOUD_BASELINE_RATES_USD", "PLAN_TIERS", "SHOBDO_CPU_COGS_USD", "USAGE_METRICS"]
