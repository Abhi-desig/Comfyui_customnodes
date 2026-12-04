#!/usr/bin/env bash
# ops/pod_entrypoint.sh
#
# Start command for a host WITHOUT systemd (a RunPod pod: PID 1 is the image's
# entrypoint, so none of deploy/*.service ever runs and, before this script,
# no layer of the dead-man's switch was armed -- H6).
#
# Set it as the pod template's container start command:
#   bash /opt/comfy-controller/ops/pod_entrypoint.sh
# If the image's own /start.sh (SSH, Jupyter) should also run, it is started
# in the background first; it must NOT start a ComfyUI of its own -- the
# controller starts ComfyUI itself (POD_RUN_START_SH=0 skips it).
#
# It arms the same two layers systemd arms elsewhere, using the same scripts:
#   layer 1 -- `deadman.sh terminate "layer1 ceiling"` once the pod has been
#              up DEADMAN_HARD_CEILING_MIN. Counted from POD_STARTED_FILE,
#              written once per pod, so a container restart can't push the
#              deadline later. (Not /proc/uptime: inside a container that is
#              the HOST's uptime.)
#   layer 2 -- `deadman.sh check-heartbeat` every 2 minutes.
# Then it runs the controller and hands its exit code to the same stop hook
# systemd uses, so the teardown rule lives in one place.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="${COMFY_CONFIG_DIR:-/etc/comfy-controller}"

for f in comfy.env deadman.env; do
    # shellcheck source=/dev/null
    [ -r "${CONFIG_DIR}/${f}" ] && { set -a; . "${CONFIG_DIR}/${f}"; set +a; }
done

COMFYCTL_BIN="${COMFYCTL_BIN:-/opt/comfy-controller/.venv/bin/comfyctl}"
COMFYCTL_ARGS="${COMFYCTL_ARGS:---config ${CONFIG_DIR}/controller.yaml ${CONFIG_DIR}/manifest.yaml}"
POD_STARTED_FILE="${POD_STARTED_FILE:-/opt/comfy-controller/.comfy_supervisor/pod_started_at}"
DEADMAN_HARD_CEILING_MIN="${DEADMAN_HARD_CEILING_MIN:-660}"
LOG_DIR="${LOG_DIR:-/var/log/comfy-controller}"

log() { printf '[pod_entrypoint] %s\n' "$*" >&2; }

mkdir -p "${LOG_DIR}" "$(dirname "${POD_STARTED_FILE}")"

if [ "${POD_RUN_START_SH:-1}" = 1 ] && [ -x /start.sh ]; then
    /start.sh >>"${LOG_DIR}/start_sh.log" 2>&1 &
fi

# ---- layer 1: the ceiling, from the first start of this pod
[ -s "${POD_STARTED_FILE}" ] || date +%s > "${POD_STARTED_FILE}"
started_at="$(cat "${POD_STARTED_FILE}")"
remaining_s=$(( started_at + DEADMAN_HARD_CEILING_MIN * 60 - $(date +%s) ))
[ "${remaining_s}" -gt 0 ] || remaining_s=0
setsid bash -c "sleep ${remaining_s}; exec '${SCRIPT_DIR}/deadman.sh' terminate 'layer1 ceiling'" \
    </dev/null >>"${LOG_DIR}/deadman.log" 2>&1 &
log "layer 1 armed: terminate in ${remaining_s}s (pod started at ${started_at})"

# ---- layer 2: the heartbeat check
setsid bash -c "while sleep 120; do '${SCRIPT_DIR}/deadman.sh' check-heartbeat || true; done" \
    </dev/null >>"${LOG_DIR}/deadman.log" 2>&1 &
log "layer 2 armed: heartbeat check every 120s"

# ---- the controller
rc=0
# shellcheck disable=SC2086 # COMFYCTL_ARGS is a word list
"${COMFYCTL_BIN}" run ${COMFYCTL_ARGS} || rc=$?
log "controller exited with ${rc}"
EXIT_CODE=exited EXIT_STATUS="${rc}" "${SCRIPT_DIR}/on_controller_stop.sh" || log "stop hook failed (rc=$?)"

# Not torn down (a crash or a stop request): keep the container -- and the two
# layers above -- alive, so the heartbeat goes stale and layer 2 ends the bill
# unless someone steps in.
while :; do sleep 3600; done
