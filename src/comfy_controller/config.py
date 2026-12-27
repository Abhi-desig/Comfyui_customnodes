"""Pydantic settings for the batch controller: YAML file + environment overrides.

Secrets (the Anthropic API key, Slack tokens) come from environment variables
ONLY -- never from the YAML file, and never logged. `AppConfig.load()` is the
single entry point every CLI command uses to get a validated config.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import structlog
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .manifest import DEFAULT_MAX_FRAME_COUNT

log = structlog.get_logger(__name__)

# Keys that must never appear anywhere in the YAML file (checked recursively,
# case-insensitively) -- if a secret leaks into a committed config file, that
# defeats the whole point of keeping it in the environment.
_SECRET_YAML_KEYS = {
    "anthropic_api_key",
    "slack_bot_token",
    "slack_webhook_url",
    "api_key",
    "token",
    "bot_token",
    "webhook_url",
}

_ENV_PREFIX = "COMFYCTL_"
# Same prefix, but read elsewhere: ops/pod_entrypoint.sh and the fake-judge switch.
_ENV_NOT_CONFIG = {"COMFYCTL_BIN", "COMFYCTL_ARGS", "COMFYCTL_ALLOW_FAKE_JUDGE"}


class ConfigError(RuntimeError):
    """Raised for a malformed config file, or a secret found where it must
    never be (the YAML file)."""


class BudgetLimits(BaseModel):
    """Hard caps enforced by the runner itself. Defence in depth: the real
    dead-man's switch lives outside this process (ops/deadman.sh); this is what
    stops a runaway batch *before* that switch fires."""

    model_config = ConfigDict(extra="forbid")

    max_wall_clock_s: float | None = None
    max_gpu_seconds: float | None = None
    max_judge_usd: float | None = None


class SupervisorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stall_timeout: float = 600.0
    canary_timeout: float = 30.0
    hard_ceiling: float = 2700.0
    hysteresis_n: int = 2
    backoff_base: float = 10.0
    backoff_cap: float = 300.0
    # The one crash limit: this many ComfyUI restarts inside the window stops
    # the run (the supervisor "holds").
    intensity_max_restarts: int = 3
    intensity_window: float = 600.0
    launch_argv: list[str] | None = None


class BreakerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    failure_threshold: int = 5
    cooldown_s: float = 300.0


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comfy_base_url: str = "http://127.0.0.1:8188"
    db_path: str = "comfy_controller.db"
    model_version: str = "default"
    workflow_dir: str | None = None
    comfy_output_dir: str | None = None

    notifier: Literal["console", "slack"] = "console"
    slack_channel: str | None = None  # the channel name isn't secret; the token is

    judge_backend: Literal["claude", "fake"] = "claude"
    rubric_path: str = "config/rubric.yaml"

    # Cross-frame consistency checking for SEQUENCE assets, configured under
    # `frame_consistency:` in the rubric file. On by default -- it is pure
    # numpy/Pillow unless the optional torch/CLIP/LPIPS extra is installed.
    frame_consistency: bool = True
    # Ceiling on a manifest row's `frame_count`; one ComfyUI job per frame.
    max_frame_count: int = DEFAULT_MAX_FRAME_COUNT

    await_outcome_timeout_s: float = 1800.0
    concurrency: int = 4
    tick_interval_s: float = 30.0
    stall_alert_s: float = 900.0
    milestone_fractions: tuple[float, ...] = (0.25, 0.5, 0.75)

    # ops/deadman.sh layer 2 reads this file's mtime; see that script's
    # header comment and docs/runbook.md's "Heartbeat contract". The default
    # here matches HealthSupervisor's own `marker_dir` default
    # (".comfy_supervisor") so a bare local/dev run needs no extra config --
    # a real deployment sets `COMFYCTL_HEARTBEAT_FILE`, the same variable
    # ops/deadman.sh reads (see ops/env/comfy.env.example). Set to an empty string
    # to disable heartbeat writing entirely.
    heartbeat_file: str = ".comfy_supervisor/heartbeat"
    heartbeat_interval_s: float = 30.0

    budget: BudgetLimits = Field(default_factory=BudgetLimits)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
    breaker: BreakerConfig = Field(default_factory=BreakerConfig)

    # Populated only in `load()`, only from the environment. Never set these
    # directly from a YAML mapping.
    anthropic_api_key: str | None = Field(default=None, exclude=True, repr=False)
    slack_bot_token: str | None = Field(default=None, exclude=True, repr=False)
    slack_webhook_url: str | None = Field(default=None, exclude=True, repr=False)

    @classmethod
    def load(cls, path: str | Path) -> AppConfig:
        path = Path(path)
        try:
            raw = yaml.safe_load(path.read_text()) or {}
        except OSError as exc:
            raise ConfigError(f"could not read config file {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: top-level YAML must be a mapping")

        found_secrets = _SECRET_YAML_KEYS & _all_keys(raw)
        if found_secrets:
            raise ConfigError(
                f"{path}: secret key(s) {sorted(found_secrets)} must never appear in the config "
                "file -- set them as environment variables instead (e.g. ANTHROPIC_API_KEY, "
                "SLACK_BOT_TOKEN, SLACK_WEBHOOK_URL)."
            )

        _apply_env_overrides(raw)

        try:
            cfg = cls.model_validate(raw)
        except Exception as exc:
            raise ConfigError(f"{path}: {exc}") from exc

        cfg.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
        cfg.slack_bot_token = os.environ.get("SLACK_BOT_TOKEN")
        cfg.slack_webhook_url = os.environ.get("SLACK_WEBHOOK_URL")

        return cfg

    def require_secrets(self) -> None:
        """Only run, resume and preflight call this: the other commands never
        reach the judge or Slack, so they must work without the keys."""
        if self.judge_backend == "claude" and not self.anthropic_api_key:
            raise ConfigError("judge_backend=claude requires ANTHROPIC_API_KEY to be set in the environment")
        if self.notifier == "slack" and not (self.slack_bot_token or self.slack_webhook_url):
            raise ConfigError(
                "notifier=slack requires SLACK_BOT_TOKEN or SLACK_WEBHOOK_URL to be set in the environment"
            )


def _all_keys(node: Any, acc: set[str] | None = None) -> set[str]:
    acc = acc if acc is not None else set()
    if isinstance(node, dict):
        for k, v in node.items():
            acc.add(str(k).lower())
            _all_keys(v, acc)
    elif isinstance(node, list):
        for item in node:
            _all_keys(item, acc)
    return acc


def _apply_env_overrides(raw: dict[str, Any]) -> None:
    """Overrides such as `COMFYCTL_DB_PATH=/tmp/x.db`, for top-level scalar
    fields only: the nested sections and the secrets (`exclude=True`) are not
    settable this way. Anything else is named in a warning and skipped, so a
    stray variable cannot stop every command."""
    settable = {
        name
        for name, f in AppConfig.model_fields.items()
        if not f.exclude and isinstance(f.default, (str, int, float, type(None)))
    }
    for key, value in os.environ.items():
        if not key.startswith(_ENV_PREFIX) or key in _ENV_NOT_CONFIG:
            continue
        field_name = key[len(_ENV_PREFIX) :].lower()
        if field_name in settable:
            raw[field_name] = value
        else:
            log.warning("config_env_var_ignored", variable=key, reason="not a setting that can come from the environment")
