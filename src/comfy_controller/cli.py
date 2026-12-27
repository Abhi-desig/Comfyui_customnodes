"""argparse CLI: run / resume / status / approve / report.

`resume` is deliberately not a separate code path: startup reconciliation in
`BatchRunner.run()` is what makes "run again against an existing DB" safe, so
`resume` calls the exact same entry point `run` does, just with the manifest
argument optional (idempotent `load_batch` means passing it again is also
safe -- `resume` differs only in not requiring it).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import structlog

from .adapters.comfy_http import ComfyHTTP
from .adapters.console_notifier import ConsoleNotifier
from .adapters.slack_notifier import SlackNotifier
from .adapters.sqlite_store import SQLiteStore
from .config import AppConfig, ConfigError
from .core.policy import CircuitBreaker, RetryPolicy
from .core.sequence import SequenceRepairPlanner
from .manifest import ManifestError, load_manifest
from .models import AssetState
from .planner import PlanError
from .ports import NotifierPort
from .runner import BatchRunner, BudgetLimits, RunnerConfig, read_all_records
from .supervisor import HealthSupervisor
from .testing.fake_judge import FakeJudge

log = structlog.get_logger(__name__)


# ------------------------------------------------------------------ logging


def configure_logging(*, level: int = logging.INFO, json_logs: bool | None = None) -> None:
    """Configure structlog once, at process startup.

    Every module in `src/` does `structlog.get_logger(__name__)` and nothing
    ever called `structlog.configure()`, so the whole controller ran on
    structlog's implicit defaults: a lazy proxy that only binds on first use,
    no level filtering, and a console renderer regardless of whether a human
    or a log collector is reading. For an unattended overnight batch the
    *logs are the post-mortem*, so this pins the processor chain explicitly
    and routes it through stdlib `logging` so third-party libraries
    (aiohttp, anthropic, slack_sdk) land in the same stream.

    `json_logs` defaults to "JSON when stderr is not a TTY" -- readable when
    an operator is watching, machine-parseable under systemd/cron.
    """
    if json_logs is None:
        json_logs = not sys.stderr.isatty()

    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)
    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]
    renderer = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )

    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=level, force=True)
    handler = logging.getLogger().handlers[0]
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ], foreign_pre_chain=shared)
    )

    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


# ------------------------------------------------------------------- wiring


def _build_notifier(cfg: AppConfig) -> NotifierPort:
    if cfg.notifier == "slack":
        return SlackNotifier(
            bot_token=cfg.slack_bot_token,
            webhook_url=cfg.slack_webhook_url,
            channel=cfg.slack_channel,
        )
    return ConsoleNotifier()


def _build_judge(cfg: AppConfig):
    if cfg.judge_backend == "fake":
        # For dry runs/dev only: it passes every image without looking.
        if os.environ.get("COMFYCTL_ALLOW_FAKE_JUDGE") != "1":
            raise ConfigError(
                "judge_backend=fake passes every image without looking at it. Use judge_backend: claude, "
                "or set COMFYCTL_ALLOW_FAKE_JUDGE=1 if this is only a dry run."
            )
        log.warning("fake_judge_in_use", detail="every image passes without being looked at")
        return FakeJudge()
    from .adapters.claude_judge import ClaudeJudge, RubricConfig, build_client

    rubric = RubricConfig.from_yaml(cfg.rubric_path)
    return ClaudeJudge(build_client(cfg.anthropic_api_key), rubric)


def build_runner(cfg: AppConfig) -> tuple[BatchRunner, SQLiteStore, ComfyHTTP]:
    store = SQLiteStore(cfg.db_path)
    comfy = ComfyHTTP(cfg.comfy_base_url)
    judge = _build_judge(cfg)
    notifier = _build_notifier(cfg)
    supervisor = HealthSupervisor(
        comfy,
        stall_timeout=cfg.supervisor.stall_timeout,
        canary_timeout=cfg.supervisor.canary_timeout,
        hard_ceiling=cfg.supervisor.hard_ceiling,
        hysteresis_n=cfg.supervisor.hysteresis_n,
        backoff_base=cfg.supervisor.backoff_base,
        backoff_cap=cfg.supervisor.backoff_cap,
        intensity_max_restarts=cfg.supervisor.intensity_max_restarts,
        intensity_window=cfg.supervisor.intensity_window,
        launch_argv=cfg.supervisor.launch_argv,
    )
    runner_config = RunnerConfig(
        model_version=cfg.model_version,
        await_outcome_timeout_s=cfg.await_outcome_timeout_s,
        concurrency=cfg.concurrency,
        tick_interval_s=cfg.tick_interval_s,
        stall_alert_s=cfg.stall_alert_s,
        milestone_fractions=cfg.milestone_fractions,
        comfy_output_dir=Path(cfg.comfy_output_dir) if cfg.comfy_output_dir else None,
        heartbeat_file=Path(cfg.heartbeat_file) if cfg.heartbeat_file else None,
        heartbeat_interval_s=cfg.heartbeat_interval_s,
        budget=BudgetLimits(
            max_wall_clock_s=cfg.budget.max_wall_clock_s,
            max_gpu_seconds=cfg.budget.max_gpu_seconds,
            max_judge_usd=cfg.budget.max_judge_usd,
        ),
    )
    breaker = CircuitBreaker(
        now=time.monotonic, failure_threshold=cfg.breaker.failure_threshold, cooldown_s=cfg.breaker.cooldown_s
    )
    def _judge_cost_usd() -> float:
        # ClaudeJudge exposes a `.cost` CostTracker; FakeJudge doesn't track
        # spend at all, so default to 0.0 (no judge-cost budget to enforce).
        return getattr(getattr(judge, "cost", None), "total_usd", 0.0)

    runner = BatchRunner(
        comfy=comfy,
        store=store,
        judge=judge,
        supervisor=supervisor,
        notifier=notifier,
        config=runner_config,
        breaker=breaker,
        retry_policy=RetryPolicy(),
        seq_planner=SequenceRepairPlanner(),
        frame_consistency=_build_frame_consistency(cfg),
        judge_cost_usd_fn=_judge_cost_usd,
    )
    return runner, store, comfy


def _build_frame_consistency(cfg: AppConfig):
    """Construct the cross-frame consistency checker for SEQUENCE assets.

    `BatchRunner` takes this as an optional dependency and nothing ever
    supplied one, so `config/rubric.yaml`'s whole `frame_consistency:` section
    configured a code path that could not run and "the product changed between
    frame 4 and 5" went undetected. Disabled explicitly via
    `frame_consistency: false` in the config; otherwise built from the rubric
    file, falling back to the checker's own defaults if that file has no such
    section. Construction probes for optional torch/CLIP/LPIPS backends, so a
    failure here degrades to "no cross-frame checking" rather than refusing to
    start the batch.
    """
    if not cfg.frame_consistency:
        return None
    from .adapters.frame_consistency import ConsistencyConfig, FrameConsistencyChecker

    try:
        consistency_cfg = (
            ConsistencyConfig.from_yaml(cfg.rubric_path)
            if Path(cfg.rubric_path).exists()
            else ConsistencyConfig()
        )
        return FrameConsistencyChecker(consistency_cfg)
    except Exception:
        log.exception("frame_consistency_unavailable", rubric_path=cfg.rubric_path)
        return None


# --------------------------------------------------------------------- commands


async def _aclose_quietly(obj: object, method: str) -> None:
    """Best-effort shutdown of one component. A teardown failure must never
    mask the run's own outcome, nor stop the remaining components closing."""
    fn = getattr(obj, method, None)
    if fn is None:
        return
    try:
        await fn()
    except Exception:
        log.exception("shutdown_step_failed", component=type(obj).__name__, method=method)


# Exit codes ops/on_controller_stop.sh reads. Only EXIT_FINISHED and
# EXIT_HALTED may tear the box down; 143 is a stop/restart request (H2).
EXIT_FINISHED, EXIT_HALTED, EXIT_SIGTERM = 0, 3, 143


async def _run_batch(config_path: str, manifest_path: str | None) -> int:
    cfg = AppConfig.load(config_path)
    cfg.require_secrets()
    runner, store, comfy = build_runner(cfg)
    assets = (
        load_manifest(manifest_path, workflow_dir=cfg.workflow_dir, max_frame_count=cfg.max_frame_count)
        if manifest_path
        else None
    )
    # Without a handler a SIGTERM death reads as "success" to systemd, and
    # the stop hook used to tear the box down on a plain `systemctl restart`.
    terminated = asyncio.Event()

    def _on_sigterm() -> None:
        terminated.set()
        runner.request_stop()

    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, _on_sigterm)
    try:
        if cfg.judge_backend == "fake":
            await runner.notifier.alert("FAKE JUDGE", "Dry run: every image passes without being looked at.")
        finished = await runner.run(assets)
    finally:
        # Order matters. The notifier flushes LAST-but-one because its
        # coalescer may still be holding the final alerts of the run, and
        # those are worth more than anything else here. The supervisor closes
        # its event pump AND terminates the ComfyUI child it spawned --
        # neither was ever called, so every controller exit left an orphaned
        # ComfyUI process holding the GPU against the next run.
        await _aclose_quietly(runner.notifier, "aclose")
        await _aclose_quietly(runner.supervisor, "aclose")
        await comfy.close()
        await store.close()
    if terminated.is_set():
        return EXIT_SIGTERM
    return EXIT_FINISHED if finished else EXIT_HALTED


def cmd_run(args: argparse.Namespace) -> int:
    return asyncio.run(_run_batch(args.config, args.manifest))


def cmd_status(args: argparse.Namespace) -> int:
    cfg = AppConfig.load(args.config)
    store = SQLiteStore(cfg.db_path)
    try:
        summary = asyncio.run(store.summary())
    finally:
        asyncio.run(store.close())

    if not summary:
        print("No assets loaded yet.")
        return 0
    for state in AssetState:
        count = summary.get(state, 0)
        if count:
            print(f"{state.value:<20} {count}")
    print(f"{'TOTAL':<20} {sum(summary.values())}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = AppConfig.load(args.config)
    store = SQLiteStore(cfg.db_path)
    try:
        summary = asyncio.run(store.summary())
        records = read_all_records(store)
    finally:
        asyncio.run(store.close())

    from .adapters.console_notifier import _render_morning_report_text
    from .reporting import build_morning_report

    report = build_morning_report(summary, records)
    print(_render_morning_report_text(report))
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    from .preflight import run as run_preflight

    return asyncio.run(
        run_preflight(
            args.config,
            manifest_path=args.manifest,
            quick=args.quick,
            comfyui_log_file=args.comfyui_log_file,
            min_free_gb=args.min_free_gb,
            e2e_timeout_s=args.e2e_timeout_s,
        )
    )


def cmd_plan(args: argparse.Namespace) -> int:
    """`comfyctl plan`: will this manifest finish by the deadline, and what
    will it cost -- before anyone commits a night of GPU time to it.

    Reuses the exact same config/manifest loading every other command uses
    (so a plan is checked against the identical `workflow_dir`/
    `max_frame_count` the real run would use), then hands off to
    `planner.build_plan`, which does all the actual estimation and never
    touches the network.
    """
    from .adapters.claude_judge import RubricConfig
    from .planner import build_plan, exit_code, plan_to_dict, render_text, resolve_deadline_hours

    cfg = AppConfig.load(args.config)
    assets = load_manifest(args.manifest, workflow_dir=cfg.workflow_dir, max_frame_count=cfg.max_frame_count)

    rubric = RubricConfig.from_yaml(cfg.rubric_path)

    plan = build_plan(
        assets,
        db_path=cfg.db_path,
        rubric=rubric,
        assume_seconds=args.assume_seconds,
        gpu_hourly_rate=args.gpu_hourly_rate,
        deadline_hours=resolve_deadline_hours(deadline=args.deadline, hours=args.hours, now=dt.datetime.now()),
        history_concurrency=cfg.concurrency,
    )

    if args.json:
        print(json.dumps(plan_to_dict(plan), indent=2))
    else:
        print(render_text(plan))
    return exit_code(plan)


def cmd_approve(args: argparse.Namespace) -> int:
    """Approve an asset (typically PARKED_APPROVAL) for regeneration.

    This does NOT mark the asset SAVED. The design intent -- and what a human
    reviewer actually wants out of "approve" -- is "go make this one again",
    not "the rejected output I'm looking at is secretly fine after all": the
    judge already looked at what's on disk and it isn't SAVED, so promoting
    it to SAVED unchanged would just be overriding the judge with no new
    information. `requeue_for_regeneration` resets the row to a fresh,
    immediately-claimable PENDING state (attempt/crash_count included), so
    `comfyctl approve X && comfyctl resume` genuinely runs X again.
    """
    cfg = AppConfig.load(args.config)
    store = SQLiteStore(cfg.db_path)
    try:
        records = {r.asset.id: r for r in read_all_records(store)}
        rec = records.get(args.asset_id)
        if rec is None:
            print(f"Unknown asset id: {args.asset_id!r}", file=sys.stderr)
            return 1
        asyncio.run(store.requeue_for_regeneration(args.asset_id))
    finally:
        asyncio.run(store.close())
    print(f"Approved {args.asset_id} -> requeued for regeneration (PENDING). Run `comfyctl resume` to regenerate it.")
    return 0


# ------------------------------------------------------------------------ argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="comfyctl")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a new batch from a manifest.")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("manifest")
    p_run.set_defaults(func=cmd_run)

    p_resume = sub.add_parser("resume", help="Resume an interrupted batch against its existing DB.")
    p_resume.add_argument("--config", required=True)
    p_resume.add_argument("manifest", nargs="?", default=None)
    p_resume.set_defaults(func=cmd_run)  # same code path: loading the manifest is idempotent

    p_status = sub.add_parser("status", help="Print current state counts.")
    p_status.add_argument("--config", required=True)
    p_status.set_defaults(func=cmd_status)

    p_approve = sub.add_parser(
        "approve", help="Approve an asset (e.g. PARKED_APPROVAL) for regeneration; run `resume` afterwards."
    )
    p_approve.add_argument("--config", required=True)
    p_approve.add_argument("asset_id")
    p_approve.set_defaults(func=cmd_approve)

    p_report = sub.add_parser("report", help="Print the morning report for the current DB.")
    p_report.add_argument("--config", required=True)
    p_report.set_defaults(func=cmd_report)

    p_preflight = sub.add_parser(
        "preflight", help="Self-check the real environment before trusting an unattended overnight run."
    )
    p_preflight.add_argument("--config", required=True)
    p_preflight.add_argument("--manifest", default=None, help="Manifest to check workflow-specific requirements against.")
    p_preflight.add_argument(
        "--quick", action="store_true", help="Skip the end-to-end check (a real generation and a paid judge call)."
    )
    p_preflight.add_argument(
        "--comfyui-log-file", default=None,
        help="Override the ComfyUI log checked for the guard-patch confirmation "
        "(default: $COMFYUI_LOG_DIR/comfyui-latest.log).",
    )
    p_preflight.add_argument(
        "--min-free-gb", type=float, default=10.0,
        help="Minimum free disk space (GiB) at the output directory before this fails (default 10).",
    )
    p_preflight.add_argument(
        "--e2e-timeout-s", type=float, default=300.0,
        help="Timeout for the real ComfyUI generation the end-to-end check submits (default 300s).",
    )
    p_preflight.set_defaults(func=cmd_preflight)

    p_plan = sub.add_parser(
        "plan", help="Estimate whether a manifest will finish by a deadline, and what it will cost."
    )
    p_plan.add_argument("--config", required=True)
    p_plan.add_argument("manifest")
    p_plan.add_argument(
        "--deadline", default=None, metavar="HH:MM", help="Wall-clock deadline (24h, local time), e.g. 07:00."
    )
    p_plan.add_argument(
        "--hours", type=float, default=None, help="Deadline expressed as hours from now, instead of --deadline."
    )
    p_plan.add_argument(
        "--assume-seconds", type=float, default=None,
        help="Per-job duration to assume for a workflow with no run_log history. Required if any workflow "
        "in the manifest has never been run before.",
    )
    p_plan.add_argument(
        "--gpu-hourly-rate", type=float, default=None, help="USD/hour for the rented GPU pod, to estimate GPU spend."
    )
    p_plan.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of the summary.")
    p_plan.set_defaults(func=cmd_plan)

    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ManifestError, PlanError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
