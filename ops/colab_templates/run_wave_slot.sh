#!/usr/bin/env bash
# Zero-idle-burn 1-slot Colab wave runner: trap teardown -> provision -> upload src -> exec -> download JSONs -> stop.
set -euo pipefail

SESSION_NAME="${1:?Usage: run_wave_slot.sh <session> <T4|L4|A100|CPU[,fallback...]> <slot-cfg> <src-tarball> <script-rel-path> <out-dir> <json-names-csv>}"
GPU_TIERS="${2:?Missing GPU tier(s)}"
SLOT_CFG="${3:?Missing slot config path}"
SRC_TAR="${4:?Missing source tarball}"
SCRIPT_REL="${5:?Missing script relative path inside repo}"
OUT_DIR="${6:?Missing local telemetry out dir}"
JSON_CSV="${7:?Missing comma-separated JSON outputs to download}"

IFS=',' read -ra TIER_LIST <<< "${GPU_TIERS}"
for _t in "${TIER_LIST[@]}"; do
  case "${_t}" in
    T4|L4|A100|CPU) ;;
    *) echo "[shobdo-wave] Disallowed GPU tier: ${_t}" >&2; exit 2 ;;
  esac
done

export HOME="/home/ubuntu"
mkdir -p "$(dirname "${SLOT_CFG}")" "${OUT_DIR}"

cleanup_session() {
  local rc=$?
  set +e
  for attempt in 1 2 3; do
    colab --config "${SLOT_CFG}" stop -s "${SESSION_NAME}" </dev/null >/dev/null 2>&1 && break
    sleep 2
  done
  echo "[shobdo-wave] Stopped ${SESSION_NAME} (exit=${rc})." >&2
  exit "${rc}"
}

# Unconditional teardown registered BEFORE provisioning any billable VM
trap 'cleanup_session' EXIT INT TERM HUP

PROVISIONED_TIER=""
for _t in "${TIER_LIST[@]}"; do
  echo "[shobdo-wave] Provisioning ${SESSION_NAME} (${_t})..."
  if [[ "${_t}" == "CPU" ]]; then
    if timeout 90 colab --config "${SLOT_CFG}" new -s "${SESSION_NAME}" </dev/null; then
      PROVISIONED_TIER="${_t}"
      break
    fi
  else
    if timeout 90 colab --config "${SLOT_CFG}" new -s "${SESSION_NAME}" --gpu "${_t}" </dev/null; then
      PROVISIONED_TIER="${_t}"
      break
    fi
  fi
  colab --config "${SLOT_CFG}" stop -s "${SESSION_NAME}" </dev/null >/dev/null 2>&1 || true
  echo "[shobdo-wave] Tier ${_t} unavailable for ${SESSION_NAME}, trying next fallback..." >&2
done
if [[ -z "${PROVISIONED_TIER}" ]]; then
  echo "[shobdo-wave] All requested tiers (${GPU_TIERS}) unavailable." >&2
  exit 1
fi
echo "[shobdo-wave] Provisioned ${SESSION_NAME} on ${PROVISIONED_TIER}."

echo "[shobdo-wave] Uploading source tarball ($(du -h "${SRC_TAR}" | cut -f1))..."
UPLOAD_OK=0
for attempt in 1 2 3 4 5; do
  if colab --config "${SLOT_CFG}" upload -s "${SESSION_NAME}" "${SRC_TAR}" /content/shobdo_src.tar.gz </dev/null; then
    UPLOAD_OK=1
    break
  fi
  echo "[shobdo-wave] Upload attempt ${attempt}/5 failed for ${SESSION_NAME}; waiting $((attempt * 4))s for Jupyter proxy..." >&2
  sleep $((attempt * 4))
done
if [[ "${UPLOAD_OK}" -ne 1 ]]; then
  echo "[shobdo-wave] Upload failed after 5 attempts for ${SESSION_NAME}." >&2
  exit 1
fi

echo "[shobdo-wave] Waiting for ${SESSION_NAME} Jupyter kernel readiness..."
for k_att in 1 2 3 4 5; do
  if timeout --kill-after=5 25 colab --config "${SLOT_CFG}" exec -s "${SESSION_NAME}" --timeout 20 <<< 'print("KERNEL_READY")' 2>/dev/null | grep -q "KERNEL_READY"; then
    break
  fi
  echo "[shobdo-wave] Kernel warmup attempt ${k_att}/5 for ${SESSION_NAME}; sleeping 5s..." >&2
  sleep 5
done

echo "[shobdo-wave] Extracting repo and running ${SCRIPT_REL}..."
EXEC_SCRIPT="$(cat <<PYEOF
import os, subprocess, sys, tarfile, threading, time
os.makedirs("/content/shobdo/repo", exist_ok=True)
with tarfile.open("/content/shobdo_src.tar.gz", "r:gz") as tf:
    tf.extractall("/content/shobdo/repo")
os.chdir("/content/shobdo/repo")
env = {**os.environ, "PYTHONPATH": "/content/shobdo/repo", "PYTHONUNBUFFERED": "1"}
stop_hb = threading.Event()
t_start = time.monotonic()
def _hb():
    while not stop_hb.wait(20.0):
        print(f"[shobdo-wave-hb] running {int(time.monotonic() - t_start)}s...", flush=True)
threading.Thread(target=_hb, daemon=True).start()
proc = subprocess.Popen(
    [sys.executable, "${SCRIPT_REL}"],
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
stop_hb.set()
if rc != 0:
    print(f"[shobdo-wave-remote] FAILED rc={rc}", flush=True)
    raise RuntimeError(f"Remote wave script exited with {rc}")
PYEOF
)"

EXEC_OK=0
for attempt in 1 2; do
  EXEC_LOG="/tmp/shobdo_exec_${SESSION_NAME}_$$.log"
  if timeout --kill-after=15 "$(( ${EXEC_TIMEOUT:-14400} + 60 ))" colab --config "${SLOT_CFG}" exec -s "${SESSION_NAME}" --timeout "${EXEC_TIMEOUT:-14400}" <<< "${EXEC_SCRIPT}" 2>&1 | tee "${EXEC_LOG}"; then
    if ! grep -q "RuntimeError: Connection was lost\." "${EXEC_LOG}" 2>/dev/null; then
      rm -f "${EXEC_LOG}"
      EXEC_OK=1
      break
    fi
  fi
  if grep -q "RuntimeError: Connection was lost\." "${EXEC_LOG}" 2>/dev/null && [[ "${attempt}" -lt 2 ]]; then
    echo "[shobdo-wave] Initial WS handshake lost on ${SESSION_NAME}; retrying exec in 5s..." >&2
    rm -f "${EXEC_LOG}"
    sleep 5
    continue
  fi
  rm -f "${EXEC_LOG}"
  exit 1
done
if [[ "${EXEC_OK}" -ne 1 ]]; then
  exit 1
fi

IFS=',' read -ra FILES <<< "${JSON_CSV}"
for f in "${FILES[@]}"; do
  mkdir -p "$(dirname "${OUT_DIR}/${f}")"
  echo "[shobdo-wave] Downloading /content/shobdo/out/${f} -> ${OUT_DIR}/${f}"
  DL_OK=0
  for attempt in 1 2 3 4 5; do
    DL_LOG="/tmp/shobdo_dl_${SESSION_NAME}_$$.log"
    if colab --config "${SLOT_CFG}" download -s "${SESSION_NAME}" "/content/shobdo/out/${f}" "${OUT_DIR}/${f}" </dev/null 2>&1 | tee "${DL_LOG}"; then
      rm -f "${DL_LOG}"
      DL_OK=1
      break
    fi
    if grep -qi "File or directory not found" "${DL_LOG}" 2>/dev/null; then
      rm -f "${DL_LOG}"
      echo "[shobdo-wave] Remote output /content/shobdo/out/${f} missing (script failed); skipping retries." >&2
      exit 1
    fi
    rm -f "${DL_LOG}"
    echo "[shobdo-wave] Download attempt ${attempt}/5 failed for ${f}; retrying in $((attempt * 4))s..." >&2
    sleep $((attempt * 4))
  done
  if [[ "${DL_OK}" -ne 1 ]]; then
    echo "[shobdo-wave] Download failed for ${f} after 5 attempts." >&2
    exit 1
  fi
done
echo "[shobdo-wave] Completed ${SESSION_NAME} cleanly."
