#!/usr/bin/env bash
# Zero-idle-burn 1-slot Colab wave runner: trap teardown -> provision -> upload src -> exec -> download JSONs -> stop.
set -euo pipefail

SESSION_NAME="${1:?Usage: run_wave_slot.sh <session> <T4|L4|G4|A100|H100|CPU[,fallback...]> <slot-cfg> <src-tarball> <script-rel-path> <out-dir> <json-names-csv>}"
GPU_TIERS="${2:?Missing GPU tier(s)}"
SLOT_CFG="${3:?Missing slot config path}"
SRC_TAR="${4:?Missing source tarball}"
SCRIPT_REL="${5:?Missing script relative path inside repo}"
OUT_DIR="${6:?Missing local telemetry out dir}"
JSON_CSV="${7:?Missing comma-separated JSON outputs to download}"
COLAB_HIGH_MEM="${COLAB_HIGH_MEM:-0}"

IFS=',' read -ra TIER_LIST <<< "${GPU_TIERS}"
for _t in "${TIER_LIST[@]}"; do
  case "${_t}" in
    T4|L4|G4|A100|H100|CPU) ;;
    *) echo "[shobdo-wave] Disallowed GPU tier: ${_t}" >&2; exit 2 ;;
  esac
done

export HOME="/home/ubuntu"
command -v colab >/dev/null 2>&1 || export PATH="${PATH}:/home/ubuntu/.local/bin"
mkdir -p "$(dirname "${SLOT_CFG}")" "${OUT_DIR}"

# Persist all runner & remote exec logs to OUT_DIR and survive closed/deleted PTYs (EIO / SIGPIPE / SIGHUP).
WAVE_LOG="${OUT_DIR}/wave_runner_${SESSION_NAME}.log"
: >> "${WAVE_LOG}" 2>/dev/null || true

log_out() {
  printf '%s\n' "$*" >> "${WAVE_LOG}" 2>/dev/null || true
  printf '%s\n' "$*" 2>/dev/null || true
}

log_err() {
  printf '%s\n' "$*" >> "${WAVE_LOG}" 2>/dev/null || true
  printf '%s\n' "$*" >&2 2>/dev/null || true
}

# Run a command with stdout/stderr routed to a regular file so a dead controlling PTY
# (which raises EIO / Errno 5 in Python CLIs) can never crash provision/upload/download.
run_logged() {
  local tmp_log rc=0
  tmp_log="$(mktemp "/tmp/shobdo_cmd_${SESSION_NAME}_XXXXXX.log")"
  "$@" </dev/null >"${tmp_log}" 2>&1 || rc=$?
  cat "${tmp_log}" >> "${WAVE_LOG}" 2>/dev/null || true
  cat "${tmp_log}" 2>/dev/null || true
  rm -f "${tmp_log}"
  return "${rc}"
}

cleanup_session() {
  local rc=$?
  set +e
  for attempt in 1 2 3; do
    colab --config "${SLOT_CFG}" stop -s "${SESSION_NAME}" </dev/null >/dev/null 2>&1 && break
    sleep 2
  done
  log_err "[shobdo-wave] Stopped ${SESSION_NAME} (${COLAB_ACCOUNT:-muhib}, exit=${rc})."
  exit "${rc}"
}

# Ignore broken pipes and controlling-TTY hangup so detached waves finish & harvest cleanly;
# unconditional teardown registered BEFORE provisioning any billable VM.
trap '' PIPE HUP
trap 'cleanup_session' EXIT INT TERM

export COLAB_CLI_ASSIGN_RETRIES="${COLAB_CLI_ASSIGN_RETRIES:-1}"
export COLAB_CLI_REQUEST_TIMEOUT="${COLAB_CLI_REQUEST_TIMEOUT:-45}"

log_out "[shobdo-wave] Account=${COLAB_ACCOUNT:-muhib} Session=${SESSION_NAME} Tiers=${GPU_TIERS}"
PROVISIONED_TIER=""
for _t in "${TIER_LIST[@]}"; do
  log_out "[shobdo-wave] Provisioning ${SESSION_NAME} (${_t})..."
  _new_args=(new -s "${SESSION_NAME}")
  if [[ "${_t}" != "CPU" ]]; then
    _new_args+=(--gpu "${_t}")
  fi
  if [[ "${COLAB_HIGH_MEM}" == "1" && "${_t}" != "L4" ]]; then
    _new_args+=(--high-mem)
  fi
  if run_logged timeout 150 colab --config "${SLOT_CFG}" "${_new_args[@]}"; then
    PROVISIONED_TIER="${_t}"
    break
  fi
  colab --config "${SLOT_CFG}" stop -s "${SESSION_NAME}" </dev/null >/dev/null 2>&1 || true
  log_err "[shobdo-wave] Tier ${_t} unavailable for ${SESSION_NAME}, trying next fallback..."
done
if [[ -z "${PROVISIONED_TIER}" ]]; then
  log_err "[shobdo-wave] All requested tiers (${GPU_TIERS}) unavailable."
  exit 1
fi
log_out "[shobdo-wave] Provisioned ${SESSION_NAME} on ${PROVISIONED_TIER}."

log_out "[shobdo-wave] Uploading source tarball ($(du -h "${SRC_TAR}" | cut -f1))..."
SRC_BYTES="$(stat -c%s "${SRC_TAR}")"
CHUNK_DIR=""
upload_one_file() {
  local local_f="$1" remote_f="$2"
  for attempt in 1 2 3 4 5; do
    if run_logged colab --config "${SLOT_CFG}" upload -s "${SESSION_NAME}" "${local_f}" "${remote_f}"; then
      return 0
    fi
    log_err "[shobdo-wave] Upload attempt ${attempt}/5 failed for ${remote_f}; waiting $((attempt * 4))s..."
    sleep $((attempt * 4))
  done
  return 1
}

if [[ "${SRC_BYTES}" -gt 12582912 ]]; then
  CHUNK_DIR="$(mktemp -d /tmp/shobdo_chunks_${SESSION_NAME}_XXXXXX)"
  split -b 10485760 -d -a 3 "${SRC_TAR}" "${CHUNK_DIR}/part_"
  log_out "[shobdo-wave] Large tarball ($((SRC_BYTES / 1048576)) MB) split into $(ls -1 "${CHUNK_DIR}" | wc -l) x 10MB chunks..."
  for cf in "${CHUNK_DIR}"/part_*; do
    upload_one_file "${cf}" "/content/shobdo_src.$(basename "${cf}")" || { rm -rf "${CHUNK_DIR}"; exit 1; }
  done
  rm -rf "${CHUNK_DIR}"
  IS_CHUNKED=1
else
  upload_one_file "${SRC_TAR}" /content/shobdo_src.tar.gz || exit 1
  IS_CHUNKED=0
fi

log_out "[shobdo-wave] Waiting for ${SESSION_NAME} Jupyter kernel readiness..."
for k_att in 1 2 3 4 5; do
  if timeout --kill-after=5 25 colab --config "${SLOT_CFG}" exec -s "${SESSION_NAME}" --timeout 20 <<< 'print("KERNEL_READY")' 2>/dev/null | grep -q "KERNEL_READY"; then
    break
  fi
  log_err "[shobdo-wave] Kernel warmup attempt ${k_att}/5 for ${SESSION_NAME}; sleeping 5s..."
  sleep 5
done

log_out "[shobdo-wave] Extracting repo and running ${SCRIPT_REL} (WS-reconnect detached remote runner)..."
EXEC_SCRIPT="$(cat <<PYEOF
import glob, os, shlex, subprocess, sys, tarfile, time

STATE_DIR = "/content/shobdo"
PID_FILE = os.path.join(STATE_DIR, "remote_job.pid")
RC_FILE = os.path.join(STATE_DIR, "remote_job.rc")
LOG_FILE = os.path.join(STATE_DIR, "remote_job.log")
OFF_FILE = os.path.join(STATE_DIR, "remote_job.offset")
os.makedirs(STATE_DIR, exist_ok=True)

def _pid_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as sf:
            parts = sf.read().rsplit(")", 1)
            if len(parts) == 2 and parts[1].strip().startswith("Z"):
                return False
        os.kill(pid, 0)
        return True
    except OSError:
        return False

if not os.path.exists(PID_FILE):
    if ${IS_CHUNKED} and not os.path.exists("/content/shobdo_src.tar.gz"):
        parts = sorted(glob.glob("/content/shobdo_src.part_*"))
        with open("/content/shobdo_src.tar.gz", "wb") as out_f:
            for p in parts:
                with open(p, "rb") as in_f:
                    out_f.write(in_f.read())
                os.remove(p)
    if not os.path.isdir("/content/shobdo/repo"):
        os.makedirs("/content/shobdo/repo", exist_ok=True)
        with tarfile.open("/content/shobdo_src.tar.gz", "r:gz") as tf:
            tf.extractall("/content/shobdo/repo")
    for f in (RC_FILE, OFF_FILE):
        if os.path.exists(f):
            os.remove(f)
    cmd = [sys.executable, "${SCRIPT_REL}", *shlex.split("""${SCRIPT_ARGS:-}""")]
    wrapper = (
        "import os, subprocess, sys; "
        "os.chdir('/content/shobdo/repo'); "
        "env = {**os.environ, 'PYTHONPATH': '/content/shobdo/repo', 'PYTHONUNBUFFERED': '1'}; "
        f"rc = subprocess.call({cmd!r}, env=env); "
        f"open({RC_FILE!r}, 'w').write(str(rc))"
    )
    log_fh = open(LOG_FILE, "ab", buffering=0)
    proc = subprocess.Popen(
        [sys.executable, "-c", wrapper],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    with open(PID_FILE, "w") as pf:
        pf.write(str(proc.pid))
    print(f"[shobdo-wave-remote] Launched detached PID {proc.pid}", flush=True)
else:
    print(f"[shobdo-wave-remote] Re-attached to detached PID {open(PID_FILE).read().strip()}", flush=True)

pid = int(open(PID_FILE).read().strip())
offset = int(open(OFF_FILE).read().strip()) if os.path.exists(OFF_FILE) else 0
t_start = time.monotonic()
last_hb = t_start

while True:
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "rb") as lf:
            lf.seek(offset)
            chunk = lf.read(131072)
            if chunk:
                offset += len(chunk)
                with open(OFF_FILE, "w") as of:
                    of.write(str(offset))
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
    if os.path.exists(RC_FILE):
        time.sleep(0.5)
        # Drain any trailing bytes written right before exit
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "rb") as lf:
                lf.seek(offset)
                tail = lf.read()
                if tail:
                    offset += len(tail)
                    with open(OFF_FILE, "w") as of:
                        of.write(str(offset))
                    sys.stdout.write(tail.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
        rc = int(open(RC_FILE).read().strip() or "1")
        if rc != 0:
            if os.path.exists(LOG_FILE):
                try:
                    tail_lines = open(LOG_FILE, "r", encoding="utf-8", errors="replace").read().splitlines()[-80:]
                    if tail_lines:
                        print("[shobdo-wave-remote] --- LAST 80 LOG LINES ---\n" + "\n".join(tail_lines), flush=True)
                except Exception:
                    pass
            print(f"[shobdo-wave-remote] FAILED rc={rc}", flush=True)
            raise RuntimeError(f"Remote wave script exited with {rc}")
        print("[shobdo-wave-remote] DONE rc=0", flush=True)
        break
    if not _pid_alive(pid) and not os.path.exists(RC_FILE):
        raise RuntimeError(f"Remote detached PID {pid} vanished without writing rc file")
    now = time.monotonic()
    if now - last_hb >= 20.0:
        print(f"[shobdo-wave-hb] running {int(now - t_start)}s...", flush=True)
        last_hb = now
    time.sleep(1.5)
PYEOF
)"

EXEC_OK=0
: > "${OUT_DIR}/wave_exec_${SESSION_NAME}.log"
for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
  EXEC_LOG="/tmp/shobdo_exec_${SESSION_NAME}_$$_${attempt}.log"
  : > "${EXEC_LOG}"
  timeout --kill-after=15 "$(( ${EXEC_TIMEOUT:-14400} + 60 ))" colab --config "${SLOT_CFG}" exec -s "${SESSION_NAME}" --timeout "${EXEC_TIMEOUT:-14400}" <<< "${EXEC_SCRIPT}" >"${EXEC_LOG}" 2>&1 &
  EXEC_PID=$!
  tail -n +1 -f "${EXEC_LOG}" 2>/dev/null &
  TAIL_PID=$!
  WS_DEAD=0
  while kill -0 "${EXEC_PID}" 2>/dev/null; do
    if grep -q "RuntimeError: Connection was lost\." "${EXEC_LOG}" 2>/dev/null; then
      WS_DEAD=1
      log_err "[shobdo-wave] Detected colab-cli WS disconnect on ${SESSION_NAME} (attempt ${attempt}/12); force-killing client PID ${EXEC_PID} and re-attaching..."
      pkill -9 -P "${EXEC_PID}" 2>/dev/null || true
      kill -9 "${EXEC_PID}" 2>/dev/null || true
      break
    fi
    sleep 2
  done
  EXEC_RC=0
  wait "${EXEC_PID}" 2>/dev/null || EXEC_RC=$?
  sleep 1
  kill "${TAIL_PID}" 2>/dev/null || true
  wait "${TAIL_PID}" 2>/dev/null || true
  cat "${EXEC_LOG}" >> "${OUT_DIR}/wave_exec_${SESSION_NAME}.log" 2>/dev/null || true
  if grep -q "\[shobdo-wave-remote\] FAILED rc=" "${EXEC_LOG}" 2>/dev/null; then
    log_err "[shobdo-wave] Remote script exited non-zero on ${SESSION_NAME}; aborting cleanly."
    rm -f "${EXEC_LOG}"
    exit 1
  fi
  if [[ "${WS_DEAD}" -eq 0 && "${EXEC_RC}" -eq 0 ]] && ! grep -q "RuntimeError: Connection was lost\." "${EXEC_LOG}" 2>/dev/null; then
    rm -f "${EXEC_LOG}"
    EXEC_OK=1
    break
  fi
  if [[ "${WS_DEAD}" -eq 1 ]] || grep -q "RuntimeError: Connection was lost\." "${EXEC_LOG}" 2>/dev/null; then
    rm -f "${EXEC_LOG}"
    if [[ "${attempt}" -lt 12 ]]; then
      log_err "[shobdo-wave] WS token/stream dropped on ${SESSION_NAME}; re-attaching to detached remote job in 6s (attempt $((attempt + 1))/12)..."
      sleep 6
      continue
    fi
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
  log_out "[shobdo-wave] Downloading /content/shobdo/out/${f} -> ${OUT_DIR}/${f}"
  DL_OK=0
  for attempt in 1 2 3 4 5; do
    DL_LOG="/tmp/shobdo_dl_${SESSION_NAME}_$$.log"
    DL_RC=0
    colab --config "${SLOT_CFG}" download -s "${SESSION_NAME}" "/content/shobdo/out/${f}" "${OUT_DIR}/${f}" </dev/null >"${DL_LOG}" 2>&1 || DL_RC=$?
    cat "${DL_LOG}" >> "${WAVE_LOG}" 2>/dev/null || true
    cat "${DL_LOG}" 2>/dev/null || true
    if [[ "${DL_RC}" -eq 0 ]]; then
      rm -f "${DL_LOG}"
      DL_OK=1
      break
    fi
    if grep -qi "File or directory not found" "${DL_LOG}" 2>/dev/null; then
      rm -f "${DL_LOG}"
      log_err "[shobdo-wave] Remote output /content/shobdo/out/${f} missing (script failed); skipping retries."
      exit 1
    fi
    rm -f "${DL_LOG}"
    log_err "[shobdo-wave] Download attempt ${attempt}/5 failed for ${f}; retrying in $((attempt * 4))s..."
    sleep $((attempt * 4))
  done
  if [[ "${DL_OK}" -ne 1 ]]; then
    log_err "[shobdo-wave] Download failed for ${f} after 5 attempts."
    exit 1
  fi
done
log_out "[shobdo-wave] Completed ${SESSION_NAME} cleanly."
