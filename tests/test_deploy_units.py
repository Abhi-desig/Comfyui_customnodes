"""The unit files are config, but a typo in them lost whole nights before (R4:
ExecStart had no --config or manifest, so the service could never start)."""

from __future__ import annotations

import configparser
import shlex
from pathlib import Path

import pytest

from comfy_controller.cli import build_parser
from comfy_controller.config import AppConfig

ROOT = Path(__file__).resolve().parent.parent


def _unit(name: str) -> configparser.ConfigParser:
    cp = configparser.ConfigParser(strict=False, interpolation=None)
    cp.optionxform = str  # keep key case
    cp.read(ROOT / "deploy" / name)
    return cp


def test_controller_execstart_parses_with_the_real_cli():
    argv = shlex.split(_unit("comfy-controller.service")["Service"]["ExecStart"])[1:]
    args = build_parser().parse_args(argv)
    assert args.config and args.manifest


def test_example_controller_config_loads(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    cfg = AppConfig.load(str(ROOT / "config" / "controller.example.yaml"))
    assert cfg.supervisor.launch_argv and cfg.heartbeat_file


@pytest.mark.parametrize("name", ["comfy-controller.service", "comfy-outputs-sync.service"])
def test_comfy_units_own_their_log_dir(name):
    # H3: root must never be the first to create /var/log/comfy-controller.
    assert _unit(name)["Service"]["LogsDirectory"] == "comfy-controller"


def test_provider_key_only_in_the_deadman_env_template():
    comfy_env = (ROOT / "ops" / "env" / "comfy.env.example").read_text()
    assert "RUNPOD_API_KEY" not in comfy_env and "LAMBDA_API_KEY" not in comfy_env
    assert "RUNPOD_API_KEY" in (ROOT / "ops" / "env" / "deadman.env.example").read_text()
