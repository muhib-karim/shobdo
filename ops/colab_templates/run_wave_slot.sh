#!/usr/bin/env bash
# Zero-idle-burn 1-slot Colab wave runner: trap teardown -> provision -> upload src -> exec -> download JSONs -> stop.
set -euo pipefail

SESSION_NAME="${1:?Usage: run_wave_slot.sh <session> <T4|L4|A100|CPU> <slot-cfg> <src-tarball> <script-rel-path> <out-dir> <json-names-csv>}"
GPU_TIER="${2:?Missing GPU tier}"
SLOT_CFG="${3:?Missing slot config path}"
SRC_TAR="${4:?Missing source tarball}"
SCRIPT_REL="${5:?Missing script relative path inside repo}"
OUT_DIR="${6:?Missing local telemetry out dir}"
JSON_CSV="${7:?Missing comma-separated JSON outputs to download}"

case "${GPU_TIER}" in
  T4|L4|A100|CPU) ;;
  *) echo "[shobdo-wave] Disallowed GPU tier: ${GPU_TIER}" >&2; exit 2 ;;
esac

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

echo "[shobdo-wave] Provisioning ${SESSION_NAME} (${GPU_TIER})..."
if [[ "${GPU_TIER}" == "CPU" ]]; then
  colab --config "${SLOT_CFG}" new -s "${SESSION_NAME}" </dev/null
else
  colab --config "${SLOT_CFG}" new -s "${SESSION_NAME}" --gpu "${GPU_TIER}" </dev/null
fi

echo "[shobdo-wave] Uploading source tarball ($(du -h "${SRC_TAR}" | cut -f1))..."
colab --config "${SLOT_CFG}" upload -s "${SESSION_NAME}" "${SRC_TAR}" /content/shobdo_src.tar.gz </dev/null

echo "[shobdo-wave] Extracting repo and running ${SCRIPT_REL}..."
colab --config "${SLOT_CFG}" exec -s "${SESSION_NAME}" </dev/null <<PYEOF
import os, subprocess, sys, tarfile
os.makedirs("/content/shobdo/repo", exist_ok=True)
with tarfile.open("/content/shobdo_src.tar.gz", "r:gz") as tf:
    tf.extractall("/content/shobdo/repo")
os.chdir("/content/shobdo/repo")
env = {**os.environ, "PYTHONPATH": "/content/shobdo/repo", "PYTHONUNBUFFERED": "1"}
subprocess.check_call([sys.executable, "${SCRIPT_REL}"], env=env)
PYEOF

IFS=',' read -ra FILES <<< "${JSON_CSV}"
for f in "${FILES[@]}"; do
  echo "[shobdo-wave] Downloading /content/shobdo/out/${f} -> ${OUT_DIR}/${f}"
  colab --config "${SLOT_CFG}" download -s "${SESSION_NAME}" "/content/shobdo/out/${f}" "${OUT_DIR}/${f}" </dev/null
done
echo "[shobdo-wave] Completed ${SESSION_NAME} cleanly."
