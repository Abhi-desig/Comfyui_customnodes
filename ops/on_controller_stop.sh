#!/usr/bin/env bash
# ops/on_controller_stop.sh
#
# The ONE place that decides whether a stopped controller means "tear the box
# down". Called as ExecStopPost= by deploy/comfy-controller.service (as root:
# the unit uses the `+` prefix, since shutdown and the provider key need it),
# and by ops/pod_entrypoint.sh on hosts without systemd.
#
# Tear down only when the controller itself exited on purpose:
#   exit 0 -- every asset reached a final state (batch finished)
#   exit 3 -- the run halted early (budget, restart limit); the controller
#             already sent the alert and nobody is awake to resume it
# Everything else is left running, on purpose:
#   143 / killed by a signal -- `systemctl stop|restart`, an operator, a
#             deploy. systemd calls a SIGTERM death "success", so checking
#             SERVICE_RESULT alone deleted the pod on a plain restart (H2).
#   any other non-zero -- a crash Restart=on-failure may recover from; the
#             dead-man's switch (stale heartbeat, 11 h ceiling) is the
#             backstop if it doesn't.
#
# Exits non-zero if termination genuinely fails, so the unit shows `failed`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="${COMFY_CONFIG_DIR:-/etc/comfy-controller}"
SERVICE_USER="${COMFY_SERVICE_USER:-comfy}"

log() { printf '[on_controller_stop] %s\n' "$*" >&2; }

log "controller stopped: SERVICE_RESULT=${SERVICE_RESULT:-unknown} EXIT_CODE=${EXIT_CODE:-unknown} EXIT_STATUS=${EXIT_STATUS:-unknown}"

if [ "${EXIT_CODE:-}" != "exited" ]; then
    log "stopped by a signal, not by its own exit -- leaving the instance running"
    exit 0
fi
case "${EXIT_STATUS:-}" in
    0) reason="batch finished" ;;
    3) reason="run halted early (the controller already sent the alert)" ;;
    *) log "exit status ${EXIT_STATUS:-unknown} is a stop request or a crash -- leaving the instance running"
       exit 0 ;;
esac

# The provider key and sync settings live in root-only env files; this hook
# runs as root, the controller (which no longer needs the key) does not.
for f in deadman.env comfy.env; do
    # shellcheck source=/dev/null
    [ -r "${CONFIG_DIR}/${f}" ] && { set -a; . "${CONFIG_DIR}/${f}"; set +a; }
done

log "${reason} -- final sync (outputs, database, logs), then terminating the instance"
sync_cmd=("${SCRIPT_DIR}/sync_outputs.sh" --once --state)
if [ "$(id -u)" -eq 0 ] && id "${SERVICE_USER}" >/dev/null 2>&1; then
    sync_cmd=(runuser -u "${SERVICE_USER}" -- "${sync_cmd[@]}")  # comfy's rclone config, comfy-owned files
fi
if ! "${sync_cmd[@]}"; then
    log "final sync failed (best-effort) -- terminating anyway; some output may not have left the box"
fi

exec "${SCRIPT_DIR}/deadman.sh" terminate "comfy-controller: ${reason}"
