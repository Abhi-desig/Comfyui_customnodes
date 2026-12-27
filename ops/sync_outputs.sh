#!/usr/bin/env bash
# ops/sync_outputs.sh
#
# Streams generated outputs off the box AS THEY ARE PRODUCED, not at the end
# of the run. Without a network volume, a RunPod pod's local disk is gone
# the instant the pod is preempted or stopped -- there is no "it's already
# rendered, just grab it later." This script is what turns "preemption
# loses the whole night" into "preemption loses at most one in-flight
# asset."
#
# Backends: rclone (default; works with R2, S3, and dozens of others via an
# rclone remote) or the `aws` CLI's `s3 sync` directly. Pick whichever is
# already configured on the box.
#
# Safe to re-run: sync operations are idempotent (both backends only
# transfer new/changed files), and a lock file prevents two loops from
# hammering the same destination concurrently.
#
# Usage:
#   ops/sync_outputs.sh                  # watch loop (default)
#   ops/sync_outputs.sh --once           # single pass then exit; waits for a
#                                         # running pass instead of skipping
#   ops/sync_outputs.sh --once --state   # also copy a snapshot of the SQLite
#                                         # database and the logs to
#                                         # $SYNC_DEST/_state (final flush), so
#                                         # `comfyctl report` works after the
#                                         # box is gone (M12)

set -euo pipefail

# --------------------------------------------------------------------------
# Configuration (override via environment; see ops/env/*.env.example)

SYNC_BACKEND="${SYNC_BACKEND:-rclone}"           # rclone | s3
# COMFYCTL_COMFY_OUTPUT_DIR is the one output-path name: the controller reads
# it, and ops/launch_comfyui.sh passes it to ComfyUI as --output-directory.
SYNC_SRC="${SYNC_SRC:-${COMFYCTL_COMFY_OUTPUT_DIR:-/opt/comfy-controller/output}}"
# rclone: "remote:bucket/prefix"   e.g. "r2:my-bucket/overnight-run"
# s3:     "s3://bucket/prefix"
SYNC_DEST="${SYNC_DEST:?set SYNC_DEST -- e.g. r2:my-bucket/prefix (rclone) or s3://my-bucket/prefix (s3)}"
SYNC_INTERVAL_S="${SYNC_INTERVAL_S:-30}"
# NOT /tmp: world-writable, so any local user could hold this lock and stall
# off-box syncing all night. Lives under the same state directory the
# controller/deadman scripts already use (/opt/comfy-controller), owned by
# the service user (`User=` in deploy/comfy-outputs-sync.service).
SYNC_LOCK_FILE="${SYNC_LOCK_FILE:-/opt/comfy-controller/.comfy_sync/sync-outputs.lock}"
SYNC_LOG_FILE="${SYNC_LOG_FILE:-/var/log/comfy-controller/sync-outputs.log}"
SYNC_ONCE_WAIT_S="${SYNC_ONCE_WAIT_S:-300}"   # --once waits this long for a running pass
COMFYCTL_DB_PATH="${COMFYCTL_DB_PATH:-/opt/comfy-controller/comfy_controller.db}"
SYNC_RCLONE_EXTRA_ARGS="${SYNC_RCLONE_EXTRA_ARGS:-}"   # e.g. "--transfers=4"
SYNC_S3_EXTRA_ARGS="${SYNC_S3_EXTRA_ARGS:-}"

log() {
    mkdir -p "$(dirname "${SYNC_LOG_FILE}")" 2>/dev/null || true
    # `|| true`: an unwritable log file must never kill a sync (H3).
    printf '[sync_outputs] %s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "${SYNC_LOG_FILE}" >&2 || true
}
die() { log "FATAL: $*"; exit 1; }

[ -d "${SYNC_SRC}" ] || die "SYNC_SRC does not exist: ${SYNC_SRC}"

case "${SYNC_BACKEND}" in
    rclone) command -v rclone >/dev/null 2>&1 || die "SYNC_BACKEND=rclone but rclone is not installed" ;;
    s3)     command -v aws >/dev/null 2>&1 || die "SYNC_BACKEND=s3 but the aws CLI is not installed" ;;
    *)      die "unknown SYNC_BACKEND=${SYNC_BACKEND} (want rclone or s3)" ;;
esac

# --------------------------------------------------------------------------

copy_to() {  # copy_to <src dir> <dest>
    case "${SYNC_BACKEND}" in
        rclone)
            # shellcheck disable=SC2086 # intentional word-splitting of extra args
            rclone copy "$1" "$2" \
                --create-empty-src-dirs=false \
                ${SYNC_RCLONE_EXTRA_ARGS}
            ;;
        s3)
            # shellcheck disable=SC2086
            aws s3 sync "$1" "$2" \
                ${SYNC_S3_EXTRA_ARGS}
            ;;
    esac
}

sync_once() { copy_to "${SYNC_SRC}" "${SYNC_DEST}"; }

# A consistent copy of the live database (SQLite's backup API, safe while the
# file is open) plus the logs, so the morning report survives the box.
sync_state() {
    snap="$(mktemp -d "${TMPDIR:-/tmp}/comfy-state.XXXXXX")" || { log "state snapshot skipped: no temp dir"; return 0; }
    if [ -f "${COMFYCTL_DB_PATH}" ]; then
        python3 -c 'import sqlite3, sys; sqlite3.connect(sys.argv[1]).backup(sqlite3.connect(sys.argv[2]))' \
            "${COMFYCTL_DB_PATH}" "${snap}/$(basename "${COMFYCTL_DB_PATH}")" \
            || log "database snapshot failed: ${COMFYCTL_DB_PATH}"
    fi
    cp -r "$(dirname "${SYNC_LOG_FILE}")" "${snap}/logs" 2>/dev/null || true
    # One folder per run, so the next night doesn't overwrite this one's record.
    copy_to "${snap}" "${SYNC_DEST%/}/_state/$(date -u +%Y%m%dT%H%M%SZ)" || log "state sync failed"
    rm -rf "${snap}"
}

sync_once_locked() {
    if command -v flock >/dev/null 2>&1; then
        mkdir -p "$(dirname "${SYNC_LOCK_FILE}")"
        # Fixed FD (not the bash-4.1+ `{fd}` auto-allocation form) so this
        # also works under older bash on a minimal container image.
        exec 200>"${SYNC_LOCK_FILE}"
        # The watch loop skips a pass if one is running; --once (the final
        # flush) waits for it instead, or the last outputs never leave (M12).
        if [ "${ONCE}" = 1 ]; then lock_args=(-w "${SYNC_ONCE_WAIT_S}"); else lock_args=(-n); fi
        if ! flock "${lock_args[@]}" 200; then
            log "another sync is already in flight (lock: ${SYNC_LOCK_FILE})"
            # The final flush syncs anyway: overlapping copies are safe, and the
            # box is about to be deleted.
            [ "${ONCE}" = 1 ] || return 0
        fi
        # Keep sync_once's status: callers use `||`, which turns off set -e here.
        rc=0
        sync_once || rc=$?
        flock -u 200
        return "${rc}"
    else
        # flock not available (e.g. minimal container image): fall back to
        # running unlocked. rclone/aws are safe to overlap; this just risks
        # doing some redundant work, never corruption.
        sync_once
    fi
}

# --------------------------------------------------------------------------

ONCE=0
STATE=0
for arg in "$@"; do
    case "${arg}" in
        --once)  ONCE=1 ;;
        --state) STATE=1 ;;
        *)       die "unknown argument: ${arg} (want --once and/or --state)" ;;
    esac
done

log "starting: backend=${SYNC_BACKEND} src=${SYNC_SRC} dest=${SYNC_DEST}"

if [ "${ONCE}" = 1 ]; then
    rc=0
    sync_once_locked || { rc=1; log "outputs pass failed"; }
    # Snapshot the database even when an output copy failed.
    if [ "${STATE}" = 1 ]; then sync_state; fi
    log "single pass complete"
    exit "${rc}"
fi

trap 'log "stopping watch loop"; exit 0' TERM INT

while true; do
    sync_once_locked || log "sync pass failed (backend=${SYNC_BACKEND}); will retry next interval"
    sleep "${SYNC_INTERVAL_S}"
done
