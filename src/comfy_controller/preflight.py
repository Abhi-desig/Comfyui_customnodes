"""`comfyctl preflight`: answers "is this box safe to start the night?".

Each check reports one of PASS / WARN / FAIL / SKIP with a remediation line; a
crashing check never takes the report down (see `_safe`). Only end_to_end
costs a real generation and judge call, and `--quick` skips exactly that.

guard_patch matters most: if `comfyui_guard_node/` failed to patch, #16312's
zombie `prompt_worker` is back and `/system_stats` still answers 200. Its
verdict is only visible in the ComfyUI log that `ops/launch_comfyui.sh` writes.
"""

from __future__ import annotations

import asyncio
import enum
import inspect
import json
import os
import shutil
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

import aiohttp
import structlog

from .adapters.comfy_http import ComfyHTTP, positive_text_nodes, seed_inputs
from .config import AppConfig, ConfigError
from .manifest import ManifestError, load_manifest
from .models import Asset
from .ports import JudgeUnavailable
from .runner import _image_integrity_problem

log = structlog.get_logger(__name__)


class Status(str, enum.Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


@dataclass(frozen=True)
class PreflightResult:
    name: str
    status: Status
    detail: str
    remediation: str | None = None


def compute_exit_code(results: list[PreflightResult]) -> int:
    """0 all good, 1 a blocking failure, 2 warnings only. SKIP never blocks."""
    if any(r.status is Status.FAIL for r in results):
        return 1
    return 2 if any(r.status is Status.WARN for r in results) else 0


def render_result(r: PreflightResult) -> str:
    label = "OK" if r.status is Status.PASS else r.status.name
    line = f"[{label:>4}]  {r.name:<20}  {r.detail}"
    if r.remediation and r.status in (Status.FAIL, Status.WARN):
        line += f"\n           -> {r.remediation}"
    return line


def render_report(results: list[PreflightResult]) -> str:
    counts = Counter(r.status for r in results)
    summary = ", ".join(f"{counts.get(s, 0)} {s.value}" for s in Status)
    verdict = ["SAFE to start the night", "NOT SAFE -- blocking failure(s) above", "safe with warnings -- review above"]
    return "\n".join(
        ["comfyctl preflight", "=" * 78, *map(render_result, results), "-" * 78,
         f"{summary} -- {verdict[compute_exit_code(results)]}"]
    )


async def _safe(name: str, check: Callable[..., Any], *args: Any) -> PreflightResult:
    """Outer net for an unexpected crash; checks handle their expected failures themselves."""
    try:
        result = check(*args)
        return await result if inspect.isawaitable(result) else result
    except Exception as exc:  # noqa: BLE001 - deliberately broad, see docstring
        log.exception("preflight_check_crashed", check=name)
        return PreflightResult(
            name, Status.FAIL, f"check crashed: {type(exc).__name__}: {exc}",
            "this looks like a bug in the check itself rather than the environment -- see the log above.",
        )


async def _get_json(session: aiohttp.ClientSession, base_url: str, path: str) -> Any:
    async with session.get(f"{base_url.rstrip('/')}{path}", timeout=aiohttp.ClientTimeout(total=10)) as resp:
        resp.raise_for_status()
        return await resp.json()


def check_config(config_path: str | Path) -> tuple[PreflightResult, AppConfig | None]:
    try:
        cfg = AppConfig.load(config_path)
        cfg.require_secrets()
    except ConfigError as exc:
        return PreflightResult("config", Status.FAIL, str(exc), "fix the config file/environment and re-run."), None
    # Which secrets are present, never their values.
    secrets = {"ANTHROPIC_API_KEY": cfg.anthropic_api_key, "SLACK_BOT_TOKEN": cfg.slack_bot_token,
               "SLACK_WEBHOOK_URL": cfg.slack_webhook_url}
    summary = ", ".join(f"{k}={'set' if v else 'unset'}" for k, v in secrets.items())
    return PreflightResult("config", Status.PASS, f"config loaded from {config_path}; {summary}"), cfg


async def check_comfy_reachable(session: aiohttp.ClientSession, base_url: str) -> tuple[PreflightResult, list[str] | None]:
    """Also returns ComfyUI's own launch argv (`system.argv`) for check_launch_flags."""
    try:
        system = (await _get_json(session, base_url, "/system_stats")).get("system") or {}
    except Exception as exc:  # noqa: BLE001 - any of these means "not reachable"
        return PreflightResult(
            "comfy_reachable", Status.FAIL, f"{type(exc).__name__}: {exc}",
            f"start ComfyUI (see ops/launch_comfyui.sh) or fix comfy_base_url ({base_url!r}) in the config.",
        ), None
    version = system.get("comfyui_version", "unknown")
    return PreflightResult("comfy_reachable", Status.PASS, f"reachable; comfyui_version={version}"), system.get("argv")


def evaluate_launch_flags(cmd_line: str) -> list[str]:
    problems = []
    if "--cache-ram" in cmd_line:
        problems.append("--cache-ram is explicitly set -- this is the exact #16312 trigger (RAMPressureCache)")
    elif "--cache-none" not in cmd_line:
        problems.append("--cache-none is not set -- ComfyUI defaults to --cache-ram, the #16312 trigger")
    if "--disable-dynamic-vram" not in cmd_line:
        problems.append("--disable-dynamic-vram is not set -- DynamicVRAM is ComfyUI's default and has an open OOM regression")
    return problems


def check_launch_flags(argv: list[str] | None) -> PreflightResult:
    if not argv:
        return PreflightResult(
            "launch_flags", Status.FAIL, "ComfyUI did not report its argv (system.argv in /system_stats)",
            "fix comfy_reachable first.",
        )
    cmd_line = " ".join(argv)
    if problems := evaluate_launch_flags(cmd_line):
        return PreflightResult(
            "launch_flags", Status.FAIL, "; ".join(problems),
            "relaunch via ops/launch_comfyui.sh unmodified -- it always passes both flags.",
        )
    return PreflightResult("launch_flags", Status.PASS, f"--cache-none and --disable-dynamic-vram both present: {cmd_line}")


def resolve_comfyui_log_path(override: str | None) -> Path:
    if override:
        return Path(override)
    # Same default and symlink ops/launch_comfyui.sh writes.
    return Path(os.environ.get("COMFYUI_LOG_DIR", "/var/log/comfy-controller")) / "comfyui-latest.log"


def parse_guard_status(log_text: str) -> str:
    """'confirmed' | 'failed' | 'absent'. The LAST relevant line wins, so a
    stale failure from an earlier boot doesn't shadow a later good launch."""
    status = "absent"
    for line in log_text.splitlines():
        if "PATCH CONFIRMED" in line:
            status = "confirmed"
        elif "NOT installed" in line or "verification FAILED" in line:
            status = "failed"
    return status


def check_guard(log_path: Path) -> PreflightResult:
    try:
        # Only the tail matters: a night-long log can be huge.
        text = log_path.read_bytes()[-2_000_000:].decode("utf-8", errors="replace")
    except OSError:
        return PreflightResult(
            "guard_patch", Status.FAIL, f"could not read ComfyUI's log at {log_path}",
            "start ComfyUI via ops/launch_comfyui.sh (it writes this log), or pass --comfyui-log-file / set "
            "COMFYUI_LOG_DIR. Do not start an overnight run without this passing.",
        )
    status = parse_guard_status(text)
    if status == "confirmed":
        return PreflightResult("guard_patch", Status.PASS, f"guard node confirmed the #16312 patch is active (see {log_path})")
    detail = {
        "failed": f"the guard node reported it did NOT install/confirm the patch (see {log_path})",
        "absent": f"no guard-node confirmation OR failure line found in {log_path}",
    }[status]
    return PreflightResult(
        "guard_patch", Status.FAIL, detail,
        "read the guard node's warning in the log, re-run ops/launch_comfyui.sh and confirm it reaches "
        "its 'guard node confirmed' line.",
    )


def check_graph_against_object_info(graph: dict[str, Any], object_info: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(missing_node_types, missing_model_or_option_values). Only enum/combo widget
    values (`[[choice, ...], {...}]`, e.g. `ckpt_name`) are checked; links and free text are skipped."""
    missing_nodes: set[str] = set()
    missing_models: list[str] = []
    for node in graph.values():
        if not isinstance(node, dict) or not node.get("class_type"):
            continue
        class_type = node["class_type"]
        info = object_info.get(class_type)
        if info is None:
            missing_nodes.add(class_type)
            continue
        input_spec = info.get("input", {}) if isinstance(info, dict) else {}
        schema = {**(input_spec.get("required") or {}), **(input_spec.get("optional") or {})}
        for key, value in (node.get("inputs") or {}).items():
            spec = schema.get(key)
            if isinstance(value, list) or not (isinstance(spec, list) and spec and isinstance(spec[0], list)):
                continue  # a link [node_id, output_index], or not an enum input
            if value not in spec[0]:
                missing_models.append(f"{class_type}.{key}={value!r}")
    return sorted(missing_nodes), missing_models


async def check_models_nodes(session: aiohttp.ClientSession, base_url: str, workflows: list[tuple[str, dict]]) -> PreflightResult:
    if not workflows:
        return PreflightResult("models_nodes", Status.SKIP, "no --manifest given")
    try:
        object_info = await _get_json(session, base_url, "/object_info")
    except Exception as exc:  # noqa: BLE001
        return PreflightResult(
            "models_nodes", Status.FAIL, f"could not fetch /object_info: {type(exc).__name__}: {exc}",
            "fix comfy_reachable first.",
        )
    missing_nodes: set[str] = set()
    missing_models: list[str] = []
    for label, graph in workflows:
        nodes, models = check_graph_against_object_info(graph, object_info)
        missing_nodes.update(nodes)
        missing_models.extend(f"{label}: {m}" for m in models)
    if missing_nodes or missing_models:
        parts = []
        if missing_nodes:
            parts.append(f"missing node type(s): {', '.join(sorted(missing_nodes))}")
        if missing_models:
            parts.append(f"missing model/option value(s): {'; '.join(missing_models)}")
        return PreflightResult(
            "models_nodes", Status.FAIL, "; ".join(parts),
            "install the missing custom node(s) and/or copy the missing model file(s) onto this box first.",
        )
    return PreflightResult("models_nodes", Status.PASS, f"all node types and models in {len(workflows)} workflow(s) exist")


def check_seeds(workflows: list[tuple[str, dict]]) -> PreflightResult:
    if not workflows:
        return PreflightResult("workflow_seed", Status.SKIP, "no --manifest given")
    if fixed := [label for label, graph in workflows if not seed_inputs(graph)]:
        return PreflightResult(
            "workflow_seed", Status.WARN,
            f"no seed the controller can change in {', '.join(fixed)}: a rejected image waits for a person instead of "
            "being retried, `regenerate` makes the same image again, and all frames of a sequence look the same",
            "use KSampler, KSamplerAdvanced, SamplerCustom or RandomNoise on the way to the saved image.",
        )
    return PreflightResult("workflow_seed", Status.PASS, f"the seed can be changed in {len(workflows)} workflow(s)")


def check_disk_space(output_dir: str | None, min_free_gb: float) -> PreflightResult:
    path = output_dir or "."
    note = "" if output_dir else " (comfy_output_dir not set; checked the current directory instead)"
    try:
        free_gb = shutil.disk_usage(path).free / (1024**3)
    except OSError as exc:
        return PreflightResult(
            "disk_space", Status.FAIL, f"could not stat {path}: {type(exc).__name__}: {exc}",
            "create comfy_output_dir (it must match ComfyUI's --output-directory).",
        )
    if free_gb < min_free_gb:
        return PreflightResult(
            "disk_space", Status.FAIL, f"only {free_gb:.1f} GiB free at {path}{note} (threshold {min_free_gb:.1f} GiB)",
            "free up space or point comfy_output_dir at a bigger volume before an overnight run.",
        )
    return PreflightResult("disk_space", Status.PASS, f"{free_gb:.1f} GiB free at {path}{note}")


def check_heartbeat_dir(heartbeat_file: str) -> PreflightResult:
    """Writes nothing: the old check wrote the real heartbeat file (M19). The
    controller must be able to create the file, or the dead-man's switch kills
    a healthy run about 15 minutes in."""
    if not heartbeat_file:
        return PreflightResult(
            "heartbeat_dir", Status.WARN, "heartbeat writing is turned off (heartbeat_file is empty)",
            "if the dead-man's switch is armed it will power the box off; set heartbeat_file.",
        )
    d = Path(heartbeat_file).absolute().parent
    while not d.exists() and d != d.parent:
        d = d.parent
    if not os.access(d, os.W_OK):
        return PreflightResult(
            "heartbeat_dir", Status.FAIL, f"{d} is not writable by this user, so the heartbeat can't be written",
            f"create it owned by the service user: install -d -o comfy -g comfy {Path(heartbeat_file).parent}",
        )
    return PreflightResult("heartbeat_dir", Status.PASS, f"heartbeat can be written under {d}")


async def check_slack(cfg: AppConfig, *, client: Any = None) -> PreflightResult:
    """auth.test validates the bot token without posting; a webhook has no such call."""
    if cfg.notifier != "slack":
        return PreflightResult("slack", Status.SKIP, "notifier=console; Slack not configured")
    if client is None and not cfg.slack_bot_token:
        return PreflightResult(
            "slack", Status.WARN, "only SLACK_WEBHOOK_URL is set; it cannot be checked without posting",
            "set SLACK_BOT_TOKEN too, or let the first real alert be the first test.",
        )
    if client is None:
        from slack_sdk import WebClient

        client = WebClient(token=cfg.slack_bot_token)
    try:
        resp = await asyncio.to_thread(client.auth_test)
    except Exception as exc:  # noqa: BLE001
        return PreflightResult(
            "slack", Status.FAIL, f"auth.test failed: {type(exc).__name__}: {exc}",
            "check SLACK_BOT_TOKEN is valid and has not been revoked/rotated.",
        )
    return PreflightResult("slack", Status.PASS, f"auth.test OK -- team={resp.get('team')!r} (no message posted)")


def check_judge(cfg: AppConfig) -> tuple[PreflightResult, Any]:
    """Builds the judge exactly as `run` does, so a missing or unusable rubric fails here, not at night."""
    from .cli import _build_judge

    try:
        judge = _build_judge(cfg)
    except Exception as exc:  # noqa: BLE001 - whatever stops the judge being built also stops the run
        return PreflightResult(
            "judge", Status.FAIL, f"{type(exc).__name__}: {exc}", f"fix judge_backend, rubric_path ({cfg.rubric_path!r}) or that file.",
        ), None
    return PreflightResult("judge", Status.PASS, f"judge_backend={cfg.judge_backend} is ready"), judge


async def check_end_to_end(
    comfy: ComfyHTTP, judge: Any, workflow: tuple[str, dict[str, Any]] | None, output_dir: str | None, timeout: float
) -> PreflightResult:
    """One real generation, read back from disk, then one real judge call."""
    if workflow is None:
        # WARN, not SKIP: without this check nothing has tested the judge key or the output folder.
        return PreflightResult(
            "end_to_end", Status.WARN, "not run: no --manifest given, so generation and the judge are untested",
            "pass --manifest to test one real generation and judge call.",
        )
    label, graph = workflow
    t0 = time.monotonic()
    job_key = f"preflight-e2e-{uuid.uuid4().hex[:8]}"
    try:
        outcome = await comfy.await_outcome(await comfy.submit(graph, job_key), timeout=timeout)
        msg = getattr(outcome.error, "exception_message", "unknown failure")
        error = None if outcome.succeeded else f"ComfyUI reported a failed job: {msg}"
    except Exception as exc:  # noqa: BLE001 - rejection, timeout, network: all mean "generation failed"
        error = f"generation failed: {type(exc).__name__}: {exc}"
    if error:
        return PreflightResult("end_to_end", Status.FAIL, error, "fix comfy_reachable/models_nodes first.")

    paths = [Path(output_dir or ".") / p for p in outcome.output_paths]
    problems = [f"{p}: {why}" for p in paths if (why := _image_integrity_problem(p))]
    if problems or not paths:
        return PreflightResult(
            "end_to_end", Status.FAIL, "; ".join(problems) or "ComfyUI reported success but produced no output files",
            "confirm comfy_output_dir matches ComfyUI's --output-directory EXACTLY (see ops/launch_comfyui.sh) "
            f"and that {label!r} has a SaveImage node.",
        )
    try:
        verdict = await judge.judge(Asset(id=job_key, workflow=label), paths)
    except JudgeUnavailable as exc:
        return PreflightResult(
            "end_to_end", Status.FAIL, f"judge unavailable: {exc}",
            "check ANTHROPIC_API_KEY, network egress to api.anthropic.com, and config/rubric.yaml.",
        )
    note = "passed rubric" if verdict.passed else f"failed rubric ({', '.join(verdict.failed_checks)}) -- still a valid exercise"
    elapsed = time.monotonic() - t0
    return PreflightResult("end_to_end", Status.PASS, f"generate -> read back -> judge succeeded in {elapsed:.1f}s ({note})")


def _load_workflows(manifest_path: str, cfg: AppConfig, results: list[PreflightResult]) -> list[tuple[str, dict]]:
    try:
        assets = load_manifest(manifest_path, workflow_dir=cfg.workflow_dir, max_frame_count=cfg.max_frame_count)
    except ManifestError as exc:
        results.append(PreflightResult("manifest", Status.FAIL, str(exc), "fix --manifest and re-run."))
        return []
    if no_brief := [a.id for a in assets if not (a.inputs.get("brief") or a.inputs.get("prompt"))]:
        results.append(PreflightResult(
            "manifest_brief", Status.WARN,
            f"{len(no_brief)} of {len(assets)} row(s) have no inputs.brief or inputs.prompt, e.g. {no_brief[0]!r}: "
            "the judge can't compare those images with anything, so they will be parked for a person",
            "add inputs.brief to those rows.",
        ))
    workflows = []
    for wf in dict.fromkeys(a.workflow for a in assets):
        try:
            workflows.append((wf, json.loads(Path(wf).read_text())))
        except (OSError, ValueError) as exc:
            results.append(PreflightResult("manifest_workflow", Status.FAIL, f"could not load {wf}: {exc}", "fix the manifest."))
    workflows = [(wf, g) for wf, g in workflows if isinstance(g, dict)]
    prompted = {a.workflow for a in assets if a.inputs.get("prompt") is not None}
    if unclear := [wf for wf, g in workflows if wf in prompted and not positive_text_nodes(g)]:
        results.append(PreflightResult(
            "manifest_prompt", Status.FAIL,
            f"rows set inputs.prompt, but it is not certain which text node takes it in {', '.join(unclear)}: "
            "every row would make the workflow's own text",
            'in ComfyUI, title every node that takes the prompt "prompt" (core text encoders, or a core Text node feeding '
            "a custom one), a refiner's or second pass's too but never the negative, and export the API file again. "
            "If the workflow's own text is what you want, use inputs.brief instead.",
        ))
    return workflows


async def run(
    config_path: str, *, manifest_path: str | None = None, quick: bool = False, comfyui_log_file: str | None = None,
    min_free_gb: float = 10.0, e2e_timeout_s: float = 300.0, out: TextIO = sys.stdout,
) -> int:
    config_result, cfg = check_config(config_path)
    results = [config_result]
    if cfg is None:
        print(render_report(results), file=out)
        return compute_exit_code(results)

    workflows = _load_workflows(manifest_path, cfg, results) if manifest_path else []
    async with aiohttp.ClientSession() as session:
        reachable, argv = await check_comfy_reachable(session, cfg.comfy_base_url)
        results.append(reachable)
        results.append(await _safe("guard_patch", check_guard, resolve_comfyui_log_path(comfyui_log_file)))
        results.append(await _safe("launch_flags", check_launch_flags, argv))
        results.append(await _safe("models_nodes", check_models_nodes, session, cfg.comfy_base_url, workflows))
        results.append(await _safe("workflow_seed", check_seeds, workflows))
        results.append(await _safe("disk_space", check_disk_space, cfg.comfy_output_dir, min_free_gb))
        results.append(await _safe("heartbeat_dir", check_heartbeat_dir, cfg.heartbeat_file))
        results.append(await _safe("slack", check_slack, cfg))
        judge_result, judge = check_judge(cfg)
        results.append(judge_result)
        if quick:
            results.append(PreflightResult("end_to_end", Status.SKIP, "--quick"))
        elif judge is None:
            results.append(PreflightResult("end_to_end", Status.SKIP, "needs a working judge, see above"))
        else:
            comfy = ComfyHTTP(cfg.comfy_base_url, session=session)
            try:
                workflow = workflows[0] if workflows else None
                results.append(await _safe(
                    "end_to_end", check_end_to_end, comfy, judge, workflow, cfg.comfy_output_dir, e2e_timeout_s
                ))
            finally:
                await comfy.close()

    print(render_report(results), file=out)
    return compute_exit_code(results)
