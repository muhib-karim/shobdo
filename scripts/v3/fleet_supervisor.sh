#!/usr/bin/env bash
# Shobdo 1000x fleet supervisor: restarts the autoresearch daemon if it exits.
# The daemon adopts live shobdo-* Colab sessions on startup, so a crash does not
# lose in-flight training jobs.
set -u

REPO_ROOT="${SHOBDO_REPO_ROOT:-/home/ubuntu/workspace/shobdo-v2}"
PYTHON_BIN="${SHOBDO_PYTHON:-/tmp/shobdo_eval_venv/bin/python}"
FLEET_DIR="${SHOBDO_FLEET_DIR:-/tmp/shobdo-fleet/v3}"
LOG_PATH="${FLEET_DIR}/autoresearch_v3_daemon.log"
PID_PATH="${FLEET_DIR}/autoresearch_v3.pid"
SUPERVISOR_PID_PATH="${FLEET_DIR}/fleet_supervisor.pid"

mkdir -p "${FLEET_DIR}"
echo "$$" > "${SUPERVISOR_PID_PATH}"

export SHOBDO_MIN_CU_RESERVE="${SHOBDO_MIN_CU_RESERVE:-90}"
export SHOBDO_LOW_CU_ALERT="${SHOBDO_LOW_CU_ALERT:-150}"
export SHOBDO_MAX_CONCURRENT_VMS="${SHOBDO_MAX_CONCURRENT_VMS:-10}"
export SHOBDO_MAX_PER_ACCOUNT="${SHOBDO_MAX_PER_ACCOUNT:-5}"

while true; do
  # On a daemon restart, drop stale local launchers so the fresh daemon can
  # re-adopt every live remote session without duplicate pollers.
  for pid in $(pgrep -f 'launch_v3_job[.]py' 2>/dev/null || true); do
    kill -9 "${pid}" 2>/dev/null || true
  done

  echo "[fleet-supervisor] starting daemon at $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "${LOG_PATH}"
  cd "${REPO_ROOT}" || exit 1
  "${PYTHON_BIN}" -u scripts/v3/autoresearch_v3.py \
    --adopt-active \
    --max-experiments 9999 \
    --poll-interval 90 \
    --min-cu-reserve "${SHOBDO_MIN_CU_RESERVE}" \
    --low-cu-alert "${SHOBDO_LOW_CU_ALERT}" >> "${LOG_PATH}" 2>&1 &
  daemon_pid=$!
  echo "${daemon_pid}" > "${PID_PATH}"
  wait "${daemon_pid}"
  rc=$?
  echo "[fleet-supervisor] daemon exited rc=${rc} at $(date -u +%Y-%m-%dT%H:%M:%SZ); restarting in 20s" >> "${LOG_PATH}"
  sleep 20
done
