#!/usr/bin/env bash
# Reattach & harvest a live Colab wave session cleanly (holds live Jupyter WS keep-alive + zero idle burn on exit/failure).
set -euo pipefail

SESSION_NAME="${1:?Usage: harvest_wave_slot.sh <session> <slot-cfg> <out-dir> <files-csv> [max-wait-sec]}"
SLOT_CFG="${2:?Missing slot config path}"
OUT_DIR="${3:?Missing local output dir}"
FILES_CSV="${4:?Missing comma-separated output filenames}"
MAX_WAIT="${5:-14400}"

export HOME="/home/ubuntu"
command -v colab >/dev/null 2>&1 || export PATH="${PATH}:/home/ubuntu/.local/bin"
mkdir -p "${OUT_DIR}"
IFS=',' read -ra FILES <<< "${FILES_CSV}"

SENTINEL_LOG="$(dirname "${SLOT_CFG}")/${SESSION_NAME}.sentinel.log"
SENTINEL_PID=""

cleanup_local() {
  if [[ -n "${SENTINEL_PID}" ]]; then
    kill "${SENTINEL_PID}" 2>/dev/null || true
    wait "${SENTINEL_PID}" 2>/dev/null || true
  fi
}
trap 'cleanup_local' EXIT

stop_vm() {
  cleanup_local
  SENTINEL_PID=""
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

all_outputs_present() {
  local ls_out="$1"
  for f in "${FILES[@]}"; do
    if ! grep -Fqx "${f}" <<< "${ls_out}"; then
      return 1
    fi
  done
  return 0
}

spawn_sentinel() {
  : > "${SENTINEL_LOG}"
  colab --config "${SLOT_CFG}" exec -s "${SESSION_NAME}" --timeout 0 <<'PYEOF' >"${SENTINEL_LOG}" 2>&1 &
import sys, traceback
from pathlib import Path
print("[shobdo-harvest-sentinel] KERNEL_IDLE_AFTER_CELL", flush=True)
if hasattr(sys, "last_value") and sys.last_value is not None:
    print("=== REMOTE EXCEPTION ===", flush=True)
    traceback.print_exception(type(sys.last_value), sys.last_value, sys.last_traceback)
for p in sorted(Path("/content/shobdo").rglob("*")):
    if p.is_file() and p.name in ("metrics.jsonl", "summary.json", "sense_summary.json"):
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"=== TAIL {p} ({len(lines)} lines) ===", flush=True)
        for ln in lines[-3:]:
            print(ln, flush=True)
out_dir = Path("/content/shobdo/out")
print("=== /content/shobdo/out ===", sorted(x.name for x in out_dir.glob("*")) if out_dir.is_dir() else "missing", flush=True)
PYEOF
  SENTINEL_PID=$!
  echo "[shobdo-harvest] Attached live WS keep-alive sentinel (pid=${SENTINEL_PID}) to ${SESSION_NAME}."
}

START_TS="$(date +%s)"
LAST_LOG_TS=0
REATTACH_FAILS=0

# Refresh proxy token via ls before attaching live WS sentinel
LS_INIT="$(colab --config "${SLOT_CFG}" ls -s "${SESSION_NAME}" /content/shobdo/out </dev/null 2>&1 || true)"
if all_outputs_present "${LS_INIT}"; then
  echo "[shobdo-harvest] All outputs already present for ${SESSION_NAME}."
  if download_and_verify; then
    stop_vm
    echo "[shobdo-harvest] Harvested ${SESSION_NAME} cleanly."
    exit 0
  fi
fi

spawn_sentinel
sleep 5

while true; do
  NOW_TS="$(date +%s)"
  ELAPSED=$((NOW_TS - START_TS))
  if (( ELAPSED > MAX_WAIT )); then
    echo "[shobdo-harvest] Timeout after ${ELAPSED}s waiting for ${SESSION_NAME}; stopping VM to prevent idle burn." >&2
    stop_vm
    exit 124
  fi

  LS_OUT="$(colab --config "${SLOT_CFG}" ls -s "${SESSION_NAME}" /content/shobdo/out </dev/null 2>&1 || true)"
  if all_outputs_present "${LS_OUT}"; then
    # Wait briefly for running cell + sentinel to flush and finish cleanly
    for _ in 1 2 3 4; do
      if [[ -n "${SENTINEL_PID}" ]] && ! kill -0 "${SENTINEL_PID}" 2>/dev/null; then
        break
      fi
      sleep 5
    done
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

  if [[ -n "${SENTINEL_PID}" ]] && ! kill -0 "${SENTINEL_PID}" 2>/dev/null; then
    set +e
    wait "${SENTINEL_PID}"
    S_RC=$?
    set -e
    SENTINEL_PID=""

    if grep -Fq "[shobdo-harvest-sentinel] KERNEL_IDLE_AFTER_CELL" "${SENTINEL_LOG}" 2>/dev/null; then
      # The previous cell finished and our queued sentinel ran!
      sleep 2
      LS_POST="$(colab --config "${SLOT_CFG}" ls -s "${SESSION_NAME}" /content/shobdo/out </dev/null 2>&1 || true)"
      if all_outputs_present "${LS_POST}"; then
        echo "[shobdo-harvest] Cell finished and all outputs detected for ${SESSION_NAME} (${ELAPSED}s)."
        if download_and_verify; then
          stop_vm
          echo "[shobdo-harvest] Harvested ${SESSION_NAME} cleanly."
          exit 0
        fi
      fi
      echo "[shobdo-harvest] ${SESSION_NAME} kernel went IDLE without expected outputs! Sentinel log:" >&2
      cat "${SENTINEL_LOG}" >&2 || true
      stop_vm
      exit 1
    fi

    # Sentinel exited before kernel went idle (e.g. token refresh / transient WS drop / kernel crash / VM reaped)
    echo "[shobdo-harvest] Sentinel exited (rc=${S_RC}) for ${SESSION_NAME} at ${ELAPSED}s:" >&2
    tail -n 10 "${SENTINEL_LOG}" >&2 || true

    STATUS_OUT="$(colab --config "${SLOT_CFG}" status -s "${SESSION_NAME}" </dev/null 2>&1 || true)"
    if grep -qiE "No session named|not found|404" <<< "${STATUS_OUT}"; then
      echo "[shobdo-harvest] Session ${SESSION_NAME} no longer exists on Colab." >&2
      exit 2
    fi
    if grep -qiE "Kernel dead|Kernel restarting" "${SENTINEL_LOG}" 2>/dev/null; then
      echo "[shobdo-harvest] Remote kernel died/restarted (likely OOM); stopping ${SESSION_NAME}." >&2
      stop_vm
      exit 1
    fi
    REATTACH_FAILS=$((REATTACH_FAILS + 1))
    if (( REATTACH_FAILS >= 6 )); then
      echo "[shobdo-harvest] Too many sentinel disconnects (${REATTACH_FAILS}); stopping ${SESSION_NAME} safely." >&2
      stop_vm
      exit 1
    fi
    sleep 5
    # Refresh token then reattach live WS keep-alive
    colab --config "${SLOT_CFG}" ls -s "${SESSION_NAME}" /content/shobdo/out </dev/null >/dev/null 2>&1 || true
    spawn_sentinel
    sleep 5
    continue
  fi

  REATTACH_FAILS=0
  if (( NOW_TS - LAST_LOG_TS >= 180 )); then
    echo "[shobdo-harvest] ${SESSION_NAME} (${ELAPSED}s): WS keep-alive active (pid=${SENTINEL_PID})."
    LAST_LOG_TS="${NOW_TS}"
  fi
  sleep 25
done
