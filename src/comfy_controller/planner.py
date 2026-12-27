"""`comfyctl plan`: will this manifest finish by the deadline and within the budgets, and what will it cost?

Reads only the manifest, the config, the rubric and the batch's own SQLite `run_log`/`assets`
tables -- no network, no GPU. Per-job time is the GPU seconds ComfyUI reported (p50 and
p90, because the tail is what overruns a deadline); a workflow with none recorded needs an
explicit `--assume-seconds`, this module never invents one.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import sqlite3
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters.claude_judge import SPOT_CHECK_PERCENT, RubricConfig
from .calibration import PX_PER_TOKEN, call_cost
from .config import BudgetLimits
from .models import Asset, AssetKind

MIN_CONFIDENT_SAMPLES = 5  # below this a p50/p90 is a rough guess, and is flagged as one

# One row per SUBMITTED job: its workflow, its claim (asset_id, attempt), the jobs
# that claim should have needed (frame_count for a sequence, else 1), and its GPU
# seconds (NULL when ComfyUI never reported them, or the run predates recording).
_HISTORY_SQL = """
SELECT json_extract(a.asset_json, '$.workflow'), r.asset_id, r.attempt,
       CASE WHEN json_extract(a.asset_json, '$.kind') = 'sequence'
            THEN max(1, coalesce(json_extract(a.asset_json, '$.frame_count'), 1)) ELSE 1 END,
       r.duration
FROM run_log r
JOIN assets a ON a.id = r.asset_id
WHERE r.state = 'submitted'
"""


class PlanError(RuntimeError):
    """Bad inputs: an unparsable --deadline, an empty manifest, or a workflow with
    no recorded GPU time and no --assume-seconds."""


@dataclass(frozen=True)
class WorkflowPlan:
    workflow: str
    jobs: float  # naive jobs (frames for a sequence) x retry multiplier
    samples: int  # historical jobs behind p50/p90; 0 means --assume-seconds
    p50_s: float
    p90_s: float
    retry_multiplier: float


@dataclass(frozen=True)
class Plan:
    total_assets: int
    workflows: list[WorkflowPlan]
    hours_p50: float
    hours_p90: float
    judge_calls: float
    judge_usd: float  # with two tiers: if the second model has to look at every image
    judge_usd_low: float  # with two tiers: if it only does the spot checks; otherwise the same
    gpu_usd: float | None
    deadline_hours: float | None
    verdict: str  # comfortable | tight | will_not_finish | no_deadline
    warnings: list[str]


def resolve_deadline_hours(*, deadline: str | None, hours: float | None, now: dt.datetime) -> float | None:
    """--deadline HH:MM (next occurrence from `now`) or --hours N; None = no deadline."""
    if deadline is not None and hours is not None:
        raise PlanError("pass at most one of --deadline / --hours, not both")
    if hours is not None:
        if hours <= 0:
            raise PlanError(f"--hours must be > 0, got {hours}")
        return hours
    if deadline is None:
        return None
    try:
        hh_s, mm_s = deadline.split(":")
        target = now.replace(hour=int(hh_s), minute=int(mm_s), second=0, microsecond=0)
    except (ValueError, TypeError) as exc:
        raise PlanError(f"--deadline must be HH:MM (24h clock), got {deadline!r}") from exc
    if target <= now:
        target += dt.timedelta(days=1)
    return (target - now).total_seconds() / 3600.0


def _read_history(db_path: str | Path) -> list[tuple]:
    if not Path(db_path).exists():  # never run before: no history, not an error
        return []
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(_HISTORY_SQL).fetchall()
    except sqlite3.OperationalError:  # tables not created yet
        return []
    finally:
        conn.close()


def build_plan(
    assets: list[Asset],
    *,
    db_path: str | Path,
    rubric: RubricConfig,
    assume_seconds: float | None = None,
    gpu_hourly_rate: float | None = None,
    deadline_hours: float | None = None,
    budget: BudgetLimits | None = None,
) -> Plan:
    if not assets:
        raise PlanError("no assets to plan for -- pass a non-empty manifest")

    history: dict[str, list[tuple]] = {}
    for row in _read_history(db_path):
        history.setdefault(row[0], []).append(row)
    naive: dict[str, int] = {}
    for a in assets:
        naive[a.workflow] = naive.get(a.workflow, 0) + ((a.frame_count or 1) if a.kind is AssetKind.SEQUENCE else 1)

    missing = sorted(wf for wf in naive if not any(r[4] is not None for r in history.get(wf, [])))
    if missing and assume_seconds is None:
        raise PlanError(
            "no recorded GPU time for: " + ", ".join(missing)
            + " -- pass --assume-seconds to plan a workflow this version has not run yet."
        )

    workflows: list[WorkflowPlan] = []
    warnings: list[str] = []
    for wf in sorted(naive):
        rows = history.get(wf, [])
        durations = [r[4] for r in rows if r[4] is not None]
        claims = {(r[1], r[2]): r[3] for r in rows}
        retry = max(1.0, len(rows) / sum(claims.values())) if claims else 1.0
        if durations:
            p50 = statistics.median(durations)
            p90 = statistics.quantiles(durations, n=10, method="inclusive")[-1] if len(durations) > 1 else durations[0]
        else:
            p50 = p90 = assume_seconds
        if len(durations) < MIN_CONFIDENT_SAMPLES:
            source = f"only {len(durations)} past job(s)" if durations else f"no history, {assume_seconds:.0f}s/job assumed"
            warnings.append(f"{wf}: {source} -- duration and retry numbers are a rough guess.")
        workflows.append(WorkflowPlan(wf, naive[wf] * retry, len(durations), p50, p90, retry))

    # One ComfyUI runs one job at a time, so wall time is the serial sum of GPU
    # times; controller concurrency does not shorten it.
    # shortcut: assumes judging overlaps generation, which needs concurrency > 1; add
    # judge time once run_log records it.
    seconds_p50 = sum(w.jobs * w.p50_s for w in workflows)
    seconds_p90 = sum(w.jobs * w.p90_s for w in workflows)
    hours_p50, hours_p90 = seconds_p50 / 3600.0, seconds_p90 / 3600.0

    # shortcut: tokens per judge call are calibration's assumptions, for a 1024x1024 image (plan never
    # calls the API); replace with averages of logged usage once run_log records tokens.
    judge_calls = sum(w.jobs for w in workflows) * max(1, rubric.self_consistency_n)
    if rubric.checks and all(c.decided_by == "code" for c in rubric.checks):
        judge_calls = 0  # nothing is left to ask Claude

    def cost(model: str) -> float:
        if model not in rubric.pricing:
            return 0.0
        return judge_calls * call_cost(rubric, model, 1024 * 1024 // PX_PER_TOKEN)

    judge_usd = judge_usd_low = cost(rubric.model)
    if rubric.first_tier_model:
        first = cost(rubric.first_tier_model)
        judge_usd, judge_usd_low = first + judge_usd, first + judge_usd * SPOT_CHECK_PERCENT / 100
        judge_calls *= 2
    if rubric.model not in rubric.pricing:
        warnings.append(f"no `pricing:` entry for model {rubric.model!r} -- judge cost reads $0 (unknown, not free).")

    if deadline_hours is None:
        verdict = "no_deadline"
    elif hours_p90 <= deadline_hours:
        verdict = "comfortable"
    elif hours_p50 <= deadline_hours:
        verdict = "tight"
    else:
        verdict = "will_not_finish"

    # A run stops at any of its budgets, so whatever is not done by then has to wait.
    budget = budget or BudgetLimits()
    for name, low, high, limit, amount in (
        ("max_wall_clock_s", seconds_p50, seconds_p90, budget.max_wall_clock_s, "{:.0f}s"),
        ("max_gpu_seconds", seconds_p50, seconds_p90, budget.max_gpu_seconds, "{:.0f}s"),
        # The token counts are guesses on the high side: short answers and cached text can halve the bill.
        ("max_judge_usd", judge_usd_low / 2, judge_usd, budget.max_judge_usd, "${:.2f}"),
    ):
        if limit is None or high < limit:
            continue
        certain = low >= limit
        needs = " to ".join(dict.fromkeys((amount.format(low), amount.format(high))))
        if certain:
            verdict = "will_not_finish"
        elif verdict != "will_not_finish":
            verdict = "tight"
        warnings.append(
            f"budget: {name} {amount.format(limit)} {'will' if certain else 'may'} end the run early: "
            f"this manifest needs about {needs}."
        )

    return Plan(
        total_assets=len(assets), workflows=workflows, hours_p50=hours_p50, hours_p90=hours_p90,
        judge_calls=judge_calls, judge_usd=judge_usd, judge_usd_low=judge_usd_low,
        gpu_usd=hours_p90 * gpu_hourly_rate if gpu_hourly_rate is not None else None,
        deadline_hours=deadline_hours, verdict=verdict, warnings=warnings,
    )


def exit_code(plan: Plan) -> int:
    """Non-zero only for "will not finish": "tight" (the low estimate fits, the high one doesn't) warns, it doesn't block."""
    return 1 if plan.verdict == "will_not_finish" else 0


def plan_to_dict(plan: Plan) -> dict[str, Any]:
    return dataclasses.asdict(plan)


_VERDICT_LABEL = {
    "comfortable": "FITS COMFORTABLY",
    "tight": "TIGHT -- the low estimate fits, the high one does not",
    "will_not_finish": "WILL NOT FINISH",
    "no_deadline": "none (no --deadline / --hours given) -- estimate only",
}


def render_text(plan: Plan) -> str:
    lines = [f"comfyctl plan -- {plan.total_assets} asset(s)"]
    for w in plan.workflows:
        lines.append(
            f"  {w.workflow}: {w.jobs:.1f} job(s) (retry x{w.retry_multiplier:.2f})  "
            f"p50 {w.p50_s:.0f}s  p90 {w.p90_s:.0f}s  (n={w.samples})"
        )
    lines.append(f"wall-clock estimate (one GPU, judging not included): {plan.hours_p50:.2f}h p50 - {plan.hours_p90:.2f}h p90")
    if plan.judge_usd_low < plan.judge_usd:
        lines.append(
            f"judge cost estimate: ${plan.judge_usd_low:.2f} - ${plan.judge_usd:.2f} (two models: the more the cheaper "
            f"one fails, the more it costs; up to {plan.judge_calls:.0f} API call(s), assumed tokens)"
        )
    else:
        lines.append(f"judge cost estimate: ${plan.judge_usd:.2f} ({plan.judge_calls:.0f} API call(s), assumed tokens)")
    gpu = f"${plan.gpu_usd:.2f} at p90" if plan.gpu_usd is not None else "n/a (pass --gpu-hourly-rate)"
    lines.append(f"gpu cost estimate: {gpu}")
    if plan.deadline_hours is not None:
        lines.append(f"deadline: {plan.deadline_hours:.2f}h from now")
    lines.append(f"VERDICT {_VERDICT_LABEL[plan.verdict]}")
    lines += [f"WARNING {w}" for w in plan.warnings]
    return "\n".join(lines)
