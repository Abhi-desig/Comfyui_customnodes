"""When does the box get torn down? ops/on_controller_stop.sh is the one place
that decides (H2, M13), and ops/pod_entrypoint.sh arms the safety switch on a
host with no systemd (H6). Both run as real subprocesses with `curl`,
`shutdown` and (on macOS) `setsid` stubbed on PATH -- no real network call or
shutdown ever happens."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from test_deadman_providers import _stub_bin_dir

OPS = Path(__file__).resolve().parent.parent / "ops"


def _env(tmp_path: Path) -> dict[str, str]:
    bin_dir = _stub_bin_dir(tmp_path, shutdown_marker=tmp_path / "shutdown_called")
    setsid = bin_dir / "setsid"
    setsid.write_text('#!/bin/sh\nexec "$@"\n')
    setsid.chmod(0o755)
    rclone = bin_dir / "rclone"
    rclone.write_text(f"#!/bin/sh\necho \"$*\" >> '{tmp_path / 'rclone_calls'}'\n")
    rclone.chmod(0o755)
    env = dict(os.environ)
    env.update({
        "PATH": f"{bin_dir}:{env['PATH']}",
        "COMFY_CONFIG_DIR": str(tmp_path / "etc"),  # no env files: everything comes from here
        "COMFY_SERVICE_USER": "nobody-such-user",
        "DEADMAN_PROVIDER": "runpod", "RUNPOD_API_KEY": "test-key", "RUNPOD_POD_ID": "pod-123",
        "DEADMAN_LOG_FILE": str(tmp_path / "deadman.log"),
        "COMFYCTL_HEARTBEAT_FILE": str(tmp_path / "hb"),
        "CURL_STUB_LOG": str(tmp_path / "curl.log"),
        "SYNC_DEST": str(tmp_path / "dest"), "SYNC_BACKEND": "rclone", "SYNC_INTERVAL_S": "1",
        "COMFYCTL_COMFY_OUTPUT_DIR": str(tmp_path / "out"),
        "SYNC_LOG_FILE": str(tmp_path / "sync.log"), "SYNC_LOCK_FILE": str(tmp_path / "sync.lock"),
    })
    return env


def _terminate_calls(tmp_path: Path) -> list[list[str]]:
    log = tmp_path / "curl.log"
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return [c for c in calls if "DELETE" in c and any("pod-123" in a for a in c)]


@pytest.mark.parametrize(
    ("exit_code", "exit_status", "tears_down"),
    [
        ("exited", "0", True),     # batch finished
        ("exited", "3", True),     # halted early, already alerted
        ("exited", "143", False),  # SIGTERM handled: systemctl stop/restart
        ("killed", "TERM", False), # SIGTERM with no handler: systemd still calls this "success"
        ("exited", "1", False),    # crash: Restart=on-failure and the switch handle it
    ],
)
def test_stop_hook_tears_down_only_on_finish_or_halt(tmp_path, exit_code, exit_status, tears_down):
    env = _env(tmp_path) | {"SERVICE_RESULT": "success", "EXIT_CODE": exit_code, "EXIT_STATUS": exit_status}
    subprocess.run([str(OPS / "on_controller_stop.sh")], env=env, capture_output=True, timeout=30)
    assert bool(_terminate_calls(tmp_path)) is tears_down


def test_stop_hook_keeps_the_provider_key_out_of_the_comfy_sync(tmp_path):
    # The sync runs as comfy and inherits the hook's environment; the key is
    # read by deadman.sh itself, from the root-only deadman.env.
    env = _env(tmp_path) | {"EXIT_CODE": "exited", "EXIT_STATUS": "0"}
    del env["RUNPOD_API_KEY"]
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc" / "deadman.env").write_text("RUNPOD_API_KEY=key-from-deadman-env\n")
    (tmp_path / "out").mkdir()
    rclone = tmp_path / "stub_bin" / "rclone"
    rclone.write_text(f"#!/bin/sh\nenv >> '{tmp_path / 'rclone_env'}'\n")
    rclone.chmod(0o755)

    subprocess.run([str(OPS / "on_controller_stop.sh")], env=env, capture_output=True, timeout=30)

    assert "key-from-deadman-env" not in (tmp_path / "rclone_env").read_text()  # sync ran, without the key
    calls = _terminate_calls(tmp_path)
    assert calls and any("key-from-deadman-env" in a for a in calls[0])  # deadman.sh still found it


def test_final_sync_reports_a_failed_copy_and_still_snapshots_the_database(tmp_path):
    env = _env(tmp_path) | {"COMFYCTL_DB_PATH": str(tmp_path / "c.db")}
    (tmp_path / "out").mkdir()
    (tmp_path / "c.db").write_bytes(b"")
    rclone = tmp_path / "stub_bin" / "rclone"
    rclone.write_text(f"#!/bin/sh\necho \"$*\" >> '{tmp_path / 'rclone_calls'}'\nexit 1\n")
    rclone.chmod(0o755)
    proc = subprocess.run([str(OPS / "sync_outputs.sh"), "--once", "--state"], env=env,
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 1  # the stop hook's "final sync failed" warning can fire
    calls = (tmp_path / "rclone_calls").read_text().splitlines()
    assert len(calls) == 2 and "_state/" in calls[1]  # outputs, then the state snapshot anyway


def test_deadman_env_with_windows_line_endings_still_terminates(tmp_path):
    # A CRLF file used to stop deadman.sh at its first blank line (a lone "\r"
    # runs as a command under set -e), so no layer could ever terminate.
    env = _env(tmp_path) | {"EXIT_CODE": "exited", "EXIT_STATUS": "0"}
    for key in ("RUNPOD_API_KEY", "DEADMAN_PROVIDER"):
        del env[key]
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc" / "deadman.env").write_bytes(
        b"# from a Windows editor\r\n\r\nDEADMAN_PROVIDER=runpod\r\nRUNPOD_API_KEY=crlf-test-value\r\n")
    subprocess.run([str(OPS / "deadman.sh"), "terminate", "test"], env=env, capture_output=True, timeout=30)
    assert _terminate_calls(tmp_path)


def _run_entrypoint(tmp_path: Path, *, controller_exit: int, controller_sleep: float, started_ago_s: int,
                    ceiling_min: str = "660"):
    controller = tmp_path / "comfyctl"
    controller.write_text(f"#!/bin/sh\nsleep {controller_sleep}\nexit {controller_exit}\n")
    controller.chmod(0o755)
    started = tmp_path / "pod_started_at"
    started.write_text(str(int(time.time()) - started_ago_s))
    env = _env(tmp_path) | {
        "COMFYCTL_BIN": str(controller), "COMFYCTL_ARGS": "", "POD_STARTED_FILE": str(started),
        "LOG_DIR": str(tmp_path / "logs"), "POD_RUN_START_SH": "0", "DEADMAN_HARD_CEILING_MIN": ceiling_min,
    }
    return subprocess.Popen(["bash", str(OPS / "pod_entrypoint.sh")], env=env, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _wait_for(pred, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.1)
    return pred()


def _stop(proc: subprocess.Popen) -> None:
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)


@pytest.mark.parametrize("ceiling_min", ["660", "660min"])  # a typo falls back to the default, still armed
def test_pod_entrypoint_ceiling_counts_from_pod_start_and_calls_the_provider(tmp_path, ceiling_min):
    # The pod started 11 h minus 1 s ago: the ceiling must fire in about a
    # second, through the provider API, while the controller is still running.
    proc = _run_entrypoint(tmp_path, controller_exit=0, controller_sleep=60, started_ago_s=660 * 60 - 1,
                           ceiling_min=ceiling_min)
    try:
        assert _wait_for(lambda: _terminate_calls(tmp_path), timeout=10)
        assert "layer1 ceiling" in (tmp_path / "deadman.log").read_text()
    finally:
        _stop(proc)


def test_pod_entrypoint_hands_the_exit_code_to_the_stop_hook(tmp_path):
    proc = _run_entrypoint(tmp_path, controller_exit=0, controller_sleep=0, started_ago_s=0)
    try:
        assert _wait_for(lambda: _terminate_calls(tmp_path), timeout=15)  # finished -> torn down
        assert "batch finished" in (tmp_path / "deadman.log").read_text()
    finally:
        _stop(proc)


def test_pod_entrypoint_keeps_the_pod_after_a_stop_request(tmp_path):
    proc = _run_entrypoint(tmp_path, controller_exit=143, controller_sleep=0, started_ago_s=0)
    try:
        # The output sync loop runs on a fresh pod (its source folder didn't exist yet).
        # Wait for it: on a busy machine the first pass can take over 2 s to start.
        assert _wait_for((tmp_path / "rclone_calls").exists, timeout=30)
        time.sleep(2.0)
        assert _terminate_calls(tmp_path) == []
        assert proc.poll() is None  # still alive, so layer 2 can still act
    finally:
        _stop(proc)
