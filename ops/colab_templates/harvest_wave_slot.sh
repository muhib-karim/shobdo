#!/usr/bin/env bash
# Reattach & harvest a live Colab wave session cleanly (zero idle burn on completion or failure).
set -euo pipefail

SESSION_NAME="${1:?Usage: harvest_wave_slot.sh <session> <slot-cfg> <out-dir> <files-csv> [max-wait-sec]}"
SLOT_CFG="${2:?Missing slot config path}"
OUT_DIR="${3:?Missing local output dir}"
FILES_CSV="${4:?Missing comma-separated output filenames}"
MAX_WAIT="${5:-14400}"

export HOME="/home/ubuntu"
mkdir -p "${OUT_DIR}"
IFS=',' read -ra FILES <<< "${FILES_CSV}"

stop_vm() {
  set +e
  for attempt in 1 2 3; do
    colab --config "${SLOT_CFG}" stop -s "${SESSION_NAME}" </dev/null >/dev/null 2>&1 && break
    sleep 2
  done
  echo "[shobdo-harvest] Stopped ${SESSION_NAME}." >&2
}

download_and_verify() {
  for f in "${FILES[@]}"; do
    mkdir -p "$(dirname "${OUT_DIR}/${f}")"
    echo "[shobdo-harvest] Downloading /content/shobdo/out/${f} -> ${OUT_DIR}/${f}"
    colab --config "${SLOT_CFG}" download -s "${SESSION_NAME}" "/content/shobdo/out/${f}" "${OUT_DIR}/${f}" </dev/null
    if [[ ! -s "${OUT_DIR}/${f}" ]]; then
      echo "[shobdo-harvest] ERROR: downloaded file is empty: ${OUT_DIR}/${f}" >&2
      return 1
    fi
  done
  return 0
}

START_TS="$(date +%s)"
IDLE_MISS_COUNT=0
LAST_LOG_TS=0

while true; do
  NOW_TS="$(date +%s)"
  ELAPSED=$((NOW_TS - START_TS))
  if (( ELAPSED > MAX_WAIT )); then
    echo "[shobdo-harvest] Timeout after ${ELAPSED}s waiting for ${SESSION_NAME}." >&2
    exit 124
  fi

  STATUS_OUT="$(colab --config "${SLOT_CFG}" status -s "${SESSION_NAME}" </dev/null 2>&1 || true)"
  LS_OUT="$(colab --config "${SLOT_CFG}" ls -s "${SESSION_NAME}" /content/shobdo/out </dev/null 2>&1 || true)"

  ALL_PRESENT=1
  for f in "${FILES[@]}"; do
    if ! grep -Fqx "${f}" <<< "${LS_OUT}"; then
      ALL_PRESENT=0
      break
    fi
  done

  if (( ALL_PRESENT == 1 )); then
    # Brief settle so final file flush completes if kernel is finishing print()
    if grep -q "Status: BUSY" <<< "${STATUS_OUT}"; then
      sleep 5
    fi
    echo "[shobdo-harvest] All outputs detected in /content/shobdo/out for ${SESSION_NAME} (${ELAPSED}s)."
    if download_and_verify; then
      stop_vm
      echo "[shobdo-harvest] Harvested ${SESSION_NAME} cleanly."
      exit 0
    fi
    echo "[shobdo-harvest] Download verification failed; retrying in 10s..." >&2
    sleep 10
    continue
  fi

  if grep -q "Status: IDLE" <<< "${STATUS_OUT}"; then
    IDLE_MISS_COUNT=$((IDLE_MISS_COUNT + 1))
    if (( IDLE_MISS_COUNT >= 2 )); then
      echo "[shobdo-harvest] ${SESSION_NAME} went IDLE without expected outputs! Capturing remote traceback..." >&2
      colab --config "${SLOT_CFG}" exec -s "${SESSION_NAME}" --timeout 60 </dev/null <<'PYEOF' || true
import os, sys, traceback
from pathlib import Path
if hasattr(sys, "last_value"):
    print("=== REMOTE EXCEPTION ===", flush=True)
    traceback.print_exception(type(sys.last_value), sys.last_value, sys.last_traceback)
for p in sorted(Path("/content/shobdo").rglob("*")):
    if p.is_file() and p.name in ("metrics.jsonl", "summary.json", "sense_summary.json"):
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"=== TAIL {p} ({len(lines)} lines) ===", flush=True)
        for ln in lines[-5:]:
            print(ln, flush=True)
print("=== /content/shobdo/out ===", [x.name for x in Path("/content/shobdo/out").glob("*")] if Path("/content/shobdo/out").is_dir() else "missing", flush=True)
PYEOF
      stop_vm
      exit 1
    fi
    sleep 5
    continue
  fi

  if grep -qiE "No session named|not found|404" <<< "${STATUS_OUT}"; then
    echo "[shobdo-harvest] Session ${SESSION_NAME} no longer exists on Colab." >&2
    exit 2
  fi

  IDLE_MISS_COUNT=0
  if (( NOW_TS - LAST_LOG_TS >= 120 )); then
    STATE_LINE="$(grep -E "Status:" <<< "${STATUS_OUT}" | head -n 1 || echo "Status: unknown")"
    echo "[shobdo-harvest] ${SESSION_NAME} (${ELAPSED}s): ${STATE_LINE}"
    LAST_LOG_TS="${NOW_TS}"
  fi
  sleep 20
done
