#!/usr/bin/env bash
# Zero-idle-burn Colab GPU bootstrapper with unconditional trap teardown and GPU allowlist.
set -euo pipefail

SESSION_NAME="${1:?Usage: bootstrap.sh <session-name> <T4|L4|G4|A100|H100|CPU> <slot-config-json> <script.py> [args...]}"
GPU_TIER="${2:?Missing GPU tier (T4|L4|G4|A100|H100|CPU)}"
SLOT_CFG="${3:?Missing slot config path}"
SCRIPT_PATH="${4:?Missing Python script path}"
shift 4

case "${GPU_TIER}" in
  T4|L4|G4|A100|H100|CPU) ;;
  *)
    echo "[shobdo-fleet] ERROR: Disallowed GPU tier '${GPU_TIER}'. Allowed: T4, L4, G4, A100, H100, CPU." >&2
    exit 2
    ;;
esac

if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "[shobdo-fleet] ERROR: Script not found: ${SCRIPT_PATH}" >&2
  exit 2
fi

# Detect pre-authenticated Colab keyring home when running inside isolated agent shells
if [[ -z "${COLAB_HOME:-}" && ! -f "${HOME}/.local/share/python_keyring/keyring_pass.cfg" && -d "/home/ubuntu/.config/colab-cli" ]]; then
  export HOME="/home/ubuntu"
fi
command -v colab >/dev/null 2>&1 || export PATH="${PATH}:/home/ubuntu/.local/bin"

mkdir -p "$(dirname "${SLOT_CFG}")"

cleanup_session() {
  local rc=$?
  set +e
  for attempt in 1 2 3; do
    colab --config "${SLOT_CFG}" stop -s "${SESSION_NAME}" </dev/null >/dev/null 2>&1 && break
    sleep 2
  done
  echo "[shobdo-fleet] Cleanup complete for ${SESSION_NAME} (exit=${rc})." >&2
  exit "${rc}"
}

# Unconditional teardown registered BEFORE provisioning any billable VM
trap 'cleanup_session' EXIT INT TERM HUP

if [[ "${GPU_TIER}" == "CPU" ]]; then
  colab --config "${SLOT_CFG}" new -s "${SESSION_NAME}" </dev/null
else
  colab --config "${SLOT_CFG}" new -s "${SESSION_NAME}" --gpu "${GPU_TIER}" </dev/null
fi

colab --config "${SLOT_CFG}" exec -s "${SESSION_NAME}" -f "${SCRIPT_PATH}" </dev/null "$@"
