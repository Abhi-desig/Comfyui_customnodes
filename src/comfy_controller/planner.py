"""`comfyctl plan`: will this batch actually finish, and what will it cost?

The question a human wants answered before committing a night of rented GPU
time to a manifest. Answering it honestly means never presenting a guess as
a measurement:

  * **Per-job duration** comes from `run_log` (see adapters/sqlite_store.py)
    when there's history for a workflow, and *only* from an explicit
    `--assume-seconds` when there isn't -- this module refuses to silently
    invent a number. Median AND p90 are both reported, because the tail is
    what actually overruns a deadline, not the average.
  * **QC retries and prefilter short-circuits** are read from the same
    table: `run_log` logs one row per `SUBMITTED` state per actual ComfyUI
    job (a QC-repair round or a sequence frame each get their own row) and
    exactly one `verdict_summary` per completed claim (the terminal
    transition) -- see `_extract_group_stats`'s own comment for why. Both
    default to the conservative assumption (no retries, no short-circuit)
    when there's no history, which biases the estimate toward *more* time
    and *more* cost, never less.
  * **Judge cost** reuses `adapters.claude_judge.CostTracker` for the actual
    pricing arithmetic -- this file only supplies an assumed per-call token
    count (there is no way to know real token usage without calling the
    API, which `plan` never does) and reports that assumption plainly in
    both the text and JSON output.
  * **Sample size is always reported**, and anything under
    `MIN_CONFIDENT_SAMPLES` is flagged low-confidence rather than presented
    with the same authority as a solid measurement.

Every number this module produces is one of exactly two kinds, and the
distinction is preserved end to end (`DurationStats.source`,
`RetryStats.source`, `PrefilterStats.source`): `"history"` (measured from
`run_log`) or `"assumed"` (a stated assumption, supplied by a flag or a
conservative default). Nothing in between.

No network, no GPU: this only reads the manifest, the config, the rubric
file, and the existing `run_log`/`assets` tables of the batch's own SQLite
DB (opened directly here -- read-only in spirit, this module never writes to
it, and it works fine on a DB that doesn't exist yet, which just means "no
history").
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from .adapters.claude_judge import CostTracker, RubricConfig
from .models import Asset, AssetKind

# Below this many historical samples, an estimate is still shown (there's
# nothing better to show) but is flagged as a rough guess rather than a
# solid number -- see the module docstring's "never present a guess as a
# measurement" rule. Five is not a statistically rigorous cutoff; it is
# simply the point below which a median/p90 stops meaning much of anything.
MIN_CONFIDENT_SAMPLES = 5


class PlanError(RuntimeError):
    """Bad inputs, or history so thin the planner refuses to guess: an
    unparsable --deadline, an empty manifest, a workflow with no run_log
    history and no --assume-seconds to fall back on."""


# --------------------------------------------------------------------- stats


def _percentile(data: list[float], p: float) -> float:
    """Linear-interpolation percentile, no numpy dependency.

    `p` in [0, 1]. Assumes `data` is non-empty; callers own that check so the
    empty-history path can be handled with its own, more specific message.
    """
    if len(data) == 1:
        return data[0]
    ordered = sorted(data)
    k = (len(ordered) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


@dataclass(frozen=True)
class DurationStats:
    """Per-job wall-clock distribution for one workflow.

    `source="assumed"` means `--assume-seconds` was used (`median_s ==
    p90_s`, a flat number, because an assumption has no distribution to
    speak of) -- everything else is `"history"`, flagged `low_confidence`
    below `MIN_CONFIDENT_SAMPLES`.
    """

    source: Literal["history", "assumed"]
    sample_size: int
    median_s: float
    p90_s: float
    low_confidence: bool = False

    @property
    def label(self) -> str:
        if self.source == "assumed":
            return f"assumed ({self.median_s:.0f}s flat, no history)"
        conf = " -- LOW CONFIDENCE" if self.low_confidence else ""
        return f"history, n={self.sample_size}{conf}"


@dataclass(frozen=True)
class RetryStats:
    """How many actual ComfyUI jobs an attempt costs, versus the naive count
    (1 per single asset, `frame_count` per sequence). >1.0 means QC retries
    (or sequence-repair regenerations) are observed to make the real job
    count worse than the naive one."""

    source: Literal["history", "assumed"]
    sample_size: int
    multiplier: float
    low_confidence: bool = False


@dataclass(frozen=True)
class PrefilterStats:
    """Fraction of judged attempts whose *final* verdict was a deterministic
    prefilter rejection (adapters/prefilter.py) -- i.e. never reached the
    paid judge API at all. Approximated from the terminal verdict only: an
    intermediate QC round's verdict is never written to `run_log` (see
    `_extract_group_stats`), so an attempt that called the paid API on an
    earlier round and only landed on a prefilter rejection on its last round
    is undercounted here as "always short-circuited". That is the direction
    that costs *more*, not less, so it is the safe side to be wrong on."""

    source: Literal["history", "assumed"]
    sample_size: int
    shortcircuit_rate: float
    low_confidence: bool = False


def _build_duration_stats(durations: list[float], *, assume_seconds: float | None) -> DurationStats:
    if not durations:
        if assume_seconds is None:
            raise PlanError(
                "no per-job duration history, and --assume-seconds was not given -- refusing to guess."
            )
        return DurationStats(source="assumed", sample_size=0, median_s=assume_seconds, p90_s=assume_seconds)
    n = len(durations)
    return DurationStats(
        source="history",
        sample_size=n,
        median_s=_percentile(durations, 0.5),
        p90_s=_percentile(durations, 0.9),
        low_confidence=n < MIN_CONFIDENT_SAMPLES,
    )


def _build_retry_stats(total_observed_jobs: int, total_expected_jobs: int, judged_attempts: int) -> RetryStats:
    if total_expected_jobs == 0:
        # No completed attempts at all for this workflow -- the conservative
        # assumption is "no retries", which UNDERestimates real time/cost if
        # QC actually does retry sometimes. Flagged loudly in the caller's
        # warnings, never presented as measured.
        return RetryStats(source="assumed", sample_size=0, multiplier=1.0)
    multiplier = max(1.0, total_observed_jobs / total_expected_jobs)
    return RetryStats(
        source="history",
        sample_size=judged_attempts,
        multiplier=multiplier,
        low_confidence=judged_attempts < MIN_CONFIDENT_SAMPLES,
    )


def _build_prefilter_stats(judged_attempts: int, shortcircuit_attempts: int) -> PrefilterStats:
    if judged_attempts == 0:
        # Conservative assumption again: 0% short-circuit means every job is
        # assumed to reach the paid API -- costs more than reality might,
        # never less.
        return PrefilterStats(source="assumed", sample_size=0, shortcircuit_rate=0.0)
    return PrefilterStats(
        source="history",
        sample_size=judged_attempts,
        shortcircuit_rate=shortcircuit_attempts / judged_attempts,
        low_confidence=judged_attempts < MIN_CONFIDENT_SAMPLES,
    )


def _is_prefilter_shortcircuit(verdict_summary: str) -> bool:
    """True when a `run_log.verdict_summary` value represents a prefilter
    rejection -- every failed check name in `adapters/prefilter.py` is
    prefixed `prefilter_`, and a prefilter rejection's `QCVerdict.checks` is
    *only* the failing prefilter dimensions (`judge()` returns before ever
    calling the paid API -- see claude_judge.py's own `judge()`), so
    "fail:" followed by only `prefilter_*` names is exactly that case."""
    if not verdict_summary.startswith("fail:"):
        return False
    names = [n for n in verdict_summary[len("fail:") :].split(",") if n]
    return bool(names) and all(n.startswith("prefilter_") for n in names)


# --------------------------------------------------------------- reading run_log


@dataclass(frozen=True)
class _AssetMeta:
    workflow: str
    expected_jobs: int  # frame_count for a sequence, else 1


@dataclass
class _WorkflowHistory:
    durations: list[float] = field(default_factory=list)
    total_observed_jobs: int = 0
    total_expected_jobs: int = 0
    judged_attempts: int = 0
    shortcircuit_attempts: int = 0


def _load_asset_meta(conn: sqlite3.Connection) -> dict[str, _AssetMeta]:
    meta: dict[str, _AssetMeta] = {}
    try:
        cur = conn.execute("SELECT id, asset_json FROM assets")
    except sqlite3.OperationalError:
        return meta
    for row in cur:
        try:
            data = json.loads(row["asset_json"])
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        kind = data.get("kind", "single")
        frame_count = data.get("frame_count")
        expected = int(frame_count) if kind == "sequence" and frame_count else 1
        meta[row["id"]] = _AssetMeta(workflow=data.get("workflow", ""), expected_jobs=max(1, expected))
    return meta


def _load_run_log_groups(
    conn: sqlite3.Connection, asset_meta: dict[str, _AssetMeta]
) -> dict[str, list[tuple[str, list[sqlite3.Row]]]]:
    """{workflow: [(asset_id, rows), ...]} -- one entry per completed
    (asset_id, attempt) claim cycle, grouped by the workflow that asset
    belongs to (joined via `asset_meta`, built from `assets.asset_json`
    rather than a SQL join, so this has no dependency on SQLite's optional
    json1 extension being compiled in)."""
    try:
        rows = conn.execute(
            "SELECT asset_id, attempt, ts, state, verdict_summary FROM run_log ORDER BY asset_id, attempt, ts"
        ).fetchall()
    except sqlite3.OperationalError:
        return {}

    grouped: dict[tuple[str, int], list[sqlite3.Row]] = {}
    for row in rows:
        grouped.setdefault((row["asset_id"], row["attempt"]), []).append(row)

    by_workflow: dict[str, list[tuple[str, list[sqlite3.Row]]]] = {}
    for (asset_id, _attempt), group_rows in grouped.items():
        meta = asset_meta.get(asset_id)
        if meta is None:
            continue
        by_workflow.setdefault(meta.workflow, []).append((asset_id, group_rows))
    return by_workflow


def _extract_group_stats(rows: list[sqlite3.Row]) -> tuple[list[float], int, str | None]:
    """One (asset_id, attempt) claim cycle's `run_log` rows -> (per-job
    durations, jobs actually submitted, the final verdict_summary or None).

    A claim cycle looks like: CLAIMED, then one SUBMITTED row per actual
    ComfyUI job (one per QC-repair round for a single asset, one per frame
    -- and per frame retry -- for a sequence), then exactly one terminal
    transition row (RETRY_WAIT / SAVED / PARKED_APPROVAL / ...). Only the
    *terminal* row ever carries a `verdict_summary` (see
    `sqlite_store._transition_sync` and `runner.py`'s QC-retry loop, which
    only calls `store.transition` once the loop actually ends) -- an
    intermediate QC round's verdict is never durably logged. The delta from
    each SUBMITTED row to whatever comes right after it is that job's own
    wall-clock time: submit, await outcome, judge.
    """
    ordered = sorted(rows, key=lambda r: r["ts"])
    durations: list[float] = []
    observed = 0
    final_verdict: str | None = None
    for i, row in enumerate(ordered):
        if row["state"] == "submitted":
            observed += 1
            if i + 1 < len(ordered):
                durations.append(ordered[i + 1]["ts"] - row["ts"])
        if row["verdict_summary"] is not None:
            final_verdict = row["verdict_summary"]
    return durations, observed, final_verdict


def _aggregate_history(
    group_tuples: list[tuple[str, list[sqlite3.Row]]], asset_meta: dict[str, _AssetMeta]
) -> _WorkflowHistory:
    hist = _WorkflowHistory()
    for asset_id, rows in group_tuples:
        durations, observed, verdict = _extract_group_stats(rows)
        meta = asset_meta.get(asset_id)
        expected = meta.expected_jobs if meta is not None else 1
        hist.durations.extend(durations)
        hist.total_observed_jobs += observed
        hist.total_expected_jobs += expected
        if verdict is not None:
            hist.judged_attempts += 1
            if _is_prefilter_shortcircuit(verdict):
                hist.shortcircuit_attempts += 1
    return hist


def _read_history(
    db_path: str | Path,
) -> tuple[dict[str, _AssetMeta], dict[str, list[tuple[str, list[sqlite3.Row]]]]]:
    path = Path(db_path)
    if not path.exists():
        # A brand-new batch against a config nobody has ever run: no history
        # anywhere, not an error.
        return {}, {}
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        asset_meta = _load_asset_meta(conn)
        groups_by_workflow = _load_run_log_groups(conn, asset_meta)
    finally:
        conn.close()
    return asset_meta, groups_by_workflow


# --------------------------------------------------------------------- judge cost


@dataclass(frozen=True)
class TokenAssumptions:
    """Assumed per-call token counts for the judge-cost estimate.

    There is no way to know real token usage without actually calling the
    API, which `plan` never does (no network, per the task brief) -- these
    are stated assumptions, overridable via CLI flags, and are echoed back
    in the output so nobody mistakes them for a measurement. Defaults are
    rough but not arbitrary: `cache_read_tokens_per_call` /
    `cache_creation_tokens_first_call` both stand in for the same content
    (the rubric + exemplar-image system prompt, `ClaudeJudge._build_system_blocks`)
    -- written to cache exactly once per batch, then read on every
    subsequent call, mirroring the real cache breakpoint.
    """

    input_tokens_per_call: int = 1200
    output_tokens_per_call: int = 350
    cache_read_tokens_per_call: int = 2500
    cache_creation_tokens_first_call: int = 2500


@dataclass(frozen=True)
class JudgeCostEstimate:
    prefilter: PrefilterStats
    self_consistency_n: int
    model: str
    judge_sessions: float
    paid_api_calls_estimate: float
    paid_api_calls_worst_case: float
    usd_estimate: float
    usd_worst_case: float
    tokens: TokenAssumptions


def _cost_for_shortcircuit_rate(
    *, judge_sessions: float, self_consistency_n: int, shortcircuit_rate: float, rubric: RubricConfig,
    tokens: TokenAssumptions,
) -> tuple[float, float]:
    """(usd, paid_api_calls) for one assumed short-circuit rate. Reuses
    `CostTracker`'s own pricing arithmetic (never duplicates the per-token
    rates) against an assumed token count per call -- see `TokenAssumptions`."""
    paid_sessions = judge_sessions * (1.0 - shortcircuit_rate)
    paid_api_calls = paid_sessions * self_consistency_n

    tracker = CostTracker(
        pricing=rubric.pricing,
        cache_read_multiplier=rubric.cache_read_multiplier,
        cache_write_multiplier=rubric.cache_write_multiplier,
    )
    remaining = paid_api_calls
    if remaining > 0:
        # The first paid call of the whole batch pays for cache CREATION
        # (the rubric + exemplars system prompt); every call after that is a
        # cache READ of the same content -- one stable prefix, one breakpoint,
        # exactly as ClaudeJudge itself builds it.
        first = min(1.0, remaining)
        tracker.record(
            rubric.model,
            SimpleNamespace(
                input_tokens=round(tokens.input_tokens_per_call * first),
                output_tokens=round(tokens.output_tokens_per_call * first),
                cache_read_input_tokens=0,
                cache_creation_input_tokens=round(tokens.cache_creation_tokens_first_call * first),
            ),
        )
        remaining -= first
    if remaining > 0:
        tracker.record(
            rubric.model,
            SimpleNamespace(
                input_tokens=round(tokens.input_tokens_per_call * remaining),
                output_tokens=round(tokens.output_tokens_per_call * remaining),
                cache_read_input_tokens=round(tokens.cache_read_tokens_per_call * remaining),
                cache_creation_input_tokens=0,
            ),
        )
    return tracker.total_usd, paid_api_calls


def _estimate_judge_cost(
    *, effective_jobs: float, rubric: RubricConfig, prefilter: PrefilterStats, tokens: TokenAssumptions,
) -> JudgeCostEstimate:
    # One judge() session per actual generation job (each is a `_judge_or_park`
    # call in runner.py, whether for a QC-repair round or a sequence frame),
    # so `effective_jobs` -- which already folds in the observed retry rate --
    # is exactly the number of judge sessions expected.
    judge_sessions = effective_jobs
    self_consistency_n = max(1, rubric.self_consistency_n)

    usd_estimate, calls_estimate = _cost_for_shortcircuit_rate(
        judge_sessions=judge_sessions, self_consistency_n=self_consistency_n,
        shortcircuit_rate=prefilter.shortcircuit_rate, rubric=rubric, tokens=tokens,
    )
    usd_worst_case, calls_worst_case = _cost_for_shortcircuit_rate(
        judge_sessions=judge_sessions, self_consistency_n=self_consistency_n,
        shortcircuit_rate=0.0, rubric=rubric, tokens=tokens,
    )

    return JudgeCostEstimate(
        prefilter=prefilter,
        self_consistency_n=self_consistency_n,
        model=rubric.model,
        judge_sessions=judge_sessions,
        paid_api_calls_estimate=calls_estimate,
        paid_api_calls_worst_case=calls_worst_case,
        usd_estimate=usd_estimate,
        usd_worst_case=usd_worst_case,
        tokens=tokens,
    )


# --------------------------------------------------------------------- deadline


@dataclass(frozen=True)
class DeadlineVerdict:
    verdict: Literal["comfortable", "tight", "will_not_finish", "no_deadline"]
    deadline_hours: float | None
    wall_clock_hours_low: float
    wall_clock_hours_high: float
    suggestions: list[str] = field(default_factory=list)


def resolve_deadline_hours(*, deadline: str | None, hours: float | None, now: dt.datetime) -> float | None:
    """--deadline HH:MM (next occurrence of that local time from `now`) or
    --hours N (a fixed budget). None means no deadline was given at all --
    `plan` still estimates, it just has no pass/fail verdict to render."""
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
        target_time = dt.time(int(hh_s), int(mm_s))
    except (ValueError, TypeError) as exc:
        raise PlanError(f"--deadline must be HH:MM (24h clock), got {deadline!r}") from exc
    target = now.replace(hour=target_time.hour, minute=target_time.minute, second=0, microsecond=0)
    if target <= now:
        target += dt.timedelta(days=1)
    return (target - now).total_seconds() / 3600.0


def _deadline_verdict(
    *, deadline_hours: float | None, wall_clock_hours_low: float, wall_clock_hours_high: float,
    total_job_seconds_high: float, concurrency: int, total_assets: int,
) -> DeadlineVerdict:
    if deadline_hours is None:
        return DeadlineVerdict(
            verdict="no_deadline", deadline_hours=None,
            wall_clock_hours_low=wall_clock_hours_low, wall_clock_hours_high=wall_clock_hours_high,
        )

    if wall_clock_hours_high <= deadline_hours:
        verdict: Literal["comfortable", "tight", "will_not_finish"] = "comfortable"
    elif wall_clock_hours_low <= deadline_hours:
        verdict = "tight"
    else:
        verdict = "will_not_finish"

    suggestions: list[str] = []
    if verdict != "comfortable":
        deadline_seconds = deadline_hours * 3600.0
        if deadline_seconds > 0 and total_job_seconds_high > 0:
            needed_concurrency = math.ceil(total_job_seconds_high / deadline_seconds)
            if needed_concurrency > concurrency:
                suggestions.append(
                    f"raise concurrency from {concurrency} to {needed_concurrency} "
                    f"({total_job_seconds_high / 3600:.1f} p90 job-hours / {deadline_hours:.1f}h deadline)"
                )
        if total_assets > 0 and total_job_seconds_high > 0:
            per_asset_p90_seconds = total_job_seconds_high / total_assets
            max_assets = int((deadline_seconds * concurrency) // per_asset_p90_seconds)
            if 0 <= max_assets < total_assets:
                suggestions.append(
                    f"cut the batch from {total_assets} to about {max_assets} asset(s) at the "
                    f"current concurrency ({concurrency}) to clear the p90 estimate"
                )
        if concurrency > 0 and total_job_seconds_high > 0:
            hours_needed = total_job_seconds_high / concurrency / 3600.0
            suggestions.append(
                f"push the deadline out to about {hours_needed:.1f}h from now to clear the p90 "
                f"estimate at the current concurrency ({concurrency})"
            )

    return DeadlineVerdict(
        verdict=verdict, deadline_hours=deadline_hours,
        wall_clock_hours_low=wall_clock_hours_low, wall_clock_hours_high=wall_clock_hours_high,
        suggestions=suggestions,
    )


# ------------------------------------------------------------------------ plan


@dataclass(frozen=True)
class WorkflowPlan:
    workflow: str
    num_assets: int
    kind_counts: dict[str, int]
    naive_jobs: int
    duration: DurationStats
    retry: RetryStats
    effective_jobs: float
    job_seconds_median: float
    job_seconds_p90: float


@dataclass(frozen=True)
class GpuCostEstimate:
    hourly_rate: float | None
    usd_low: float | None
    usd_high: float | None


@dataclass(frozen=True)
class Plan:
    generated_at: str
    concurrency: int
    total_assets: int
    workflows: list[WorkflowPlan]
    wall_clock_hours_low: float
    wall_clock_hours_high: float
    total_job_seconds_low: float
    total_job_seconds_high: float
    judge_cost: JudgeCostEstimate
    gpu_cost: GpuCostEstimate
    deadline: DeadlineVerdict
    warnings: list[str] = field(default_factory=list)


def _plan_workflow(
    workflow: str, assets: list[Asset], history: _WorkflowHistory, *, assume_seconds: float | None,
) -> WorkflowPlan:
    naive_jobs = sum((a.frame_count or 1) if a.kind is AssetKind.SEQUENCE else 1 for a in assets)
    kind_counts = {"single": 0, "sequence": 0}
    for a in assets:
        kind_counts["sequence" if a.kind is AssetKind.SEQUENCE else "single"] += 1

    duration = _build_duration_stats(history.durations, assume_seconds=assume_seconds)
    retry = _build_retry_stats(history.total_observed_jobs, history.total_expected_jobs, history.judged_attempts)

    effective_jobs = naive_jobs * retry.multiplier
    return WorkflowPlan(
        workflow=workflow,
        num_assets=len(assets),
        kind_counts=kind_counts,
        naive_jobs=naive_jobs,
        duration=duration,
        retry=retry,
        effective_jobs=effective_jobs,
        job_seconds_median=effective_jobs * duration.median_s,
        job_seconds_p90=effective_jobs * duration.p90_s,
    )


def _workflow_warnings(p: WorkflowPlan) -> list[str]:
    out: list[str] = []
    if p.duration.source == "assumed":
        out.append(f"{p.workflow}: no per-job duration history -- using the assumed flat {p.duration.median_s:.0f}s/job.")
    elif p.duration.low_confidence:
        out.append(
            f"{p.workflow}: duration estimate is based on only {p.duration.sample_size} historical job(s) "
            "-- treat it as a rough guess, not a solid measurement."
        )
    if p.retry.source == "assumed":
        out.append(
            f"{p.workflow}: no retry history -- assuming a 1.0x QC-retry multiplier (optimistic; real "
            "runs typically retry some fraction of the time)."
        )
    elif p.retry.low_confidence:
        out.append(
            f"{p.workflow}: QC-retry multiplier is based on only {p.retry.sample_size} historical "
            "attempt(s) -- treat it as a rough guess."
        )
    return out


def build_plan(
    assets: list[Asset],
    *,
    db_path: str | Path,
    concurrency: int,
    rubric: RubricConfig,
    assume_seconds: float | None = None,
    gpu_hourly_rate: float | None = None,
    deadline_hours: float | None = None,
    token_assumptions: TokenAssumptions | None = None,
    now: dt.datetime | None = None,
) -> Plan:
    if not assets:
        raise PlanError("no assets to plan for -- pass a non-empty manifest")
    if concurrency < 1:
        raise PlanError(f"concurrency must be >= 1 to plan against, got {concurrency}")

    tokens = token_assumptions or TokenAssumptions()
    now = now or dt.datetime.now()

    asset_meta, groups_by_workflow = _read_history(db_path)

    assets_by_workflow: dict[str, list[Asset]] = {}
    for a in assets:
        assets_by_workflow.setdefault(a.workflow, []).append(a)

    histories = {
        wf: _aggregate_history(groups_by_workflow.get(wf, []), asset_meta) for wf in assets_by_workflow
    }

    # One combined error naming every workflow that needs it, rather than
    # failing on the first one encountered -- an operator fixing this wants
    # the whole list at once, not a fix-and-rerun loop.
    missing_duration = sorted(wf for wf, h in histories.items() if not h.durations)
    if missing_duration and assume_seconds is None:
        raise PlanError(
            "no per-job duration history for: " + ", ".join(missing_duration) + " -- pass --assume-seconds "
            "to plan a workflow with no track record yet (this planner never guesses silently)."
        )

    warnings: list[str] = []
    workflow_plans: list[WorkflowPlan] = []
    total_judged = 0
    total_shortcircuit = 0

    for workflow in sorted(assets_by_workflow):
        plan_row = _plan_workflow(
            workflow, assets_by_workflow[workflow], histories[workflow], assume_seconds=assume_seconds
        )
        workflow_plans.append(plan_row)
        warnings.extend(_workflow_warnings(plan_row))
        total_judged += histories[workflow].judged_attempts
        total_shortcircuit += histories[workflow].shortcircuit_attempts

    total_job_seconds_low = sum(p.job_seconds_median for p in workflow_plans)
    total_job_seconds_high = sum(p.job_seconds_p90 for p in workflow_plans)
    wall_clock_hours_low = total_job_seconds_low / concurrency / 3600.0
    wall_clock_hours_high = total_job_seconds_high / concurrency / 3600.0

    prefilter_stats = _build_prefilter_stats(total_judged, total_shortcircuit)
    if prefilter_stats.source == "assumed":
        warnings.append(
            "no history of prefilter short-circuits across any workflow -- the judge-cost estimate "
            "assumes every job reaches the paid API (the conservative direction, not a measurement)."
        )
    elif prefilter_stats.low_confidence:
        warnings.append(
            f"prefilter short-circuit rate is based on only {prefilter_stats.sample_size} judged "
            "attempt(s) across the whole batch -- treat it as a rough guess."
        )

    if rubric.model not in rubric.pricing:
        warnings.append(
            f"no `pricing:` entry for model {rubric.model!r} in the rubric config -- the judge-cost "
            "estimate below will read as $0.00, which is a missing number, not a measured free lunch."
        )

    total_effective_jobs = sum(p.effective_jobs for p in workflow_plans)
    judge_cost = _estimate_judge_cost(
        effective_jobs=total_effective_jobs, rubric=rubric, prefilter=prefilter_stats, tokens=tokens,
    )

    if gpu_hourly_rate is None:
        warnings.append("no --gpu-hourly-rate given -- GPU cost was not estimated.")
        gpu_cost = GpuCostEstimate(hourly_rate=None, usd_low=None, usd_high=None)
    else:
        gpu_cost = GpuCostEstimate(
            hourly_rate=gpu_hourly_rate,
            usd_low=wall_clock_hours_low * gpu_hourly_rate,
            usd_high=wall_clock_hours_high * gpu_hourly_rate,
        )

    deadline = _deadline_verdict(
        deadline_hours=deadline_hours,
        wall_clock_hours_low=wall_clock_hours_low,
        wall_clock_hours_high=wall_clock_hours_high,
        total_job_seconds_high=total_job_seconds_high,
        concurrency=concurrency,
        total_assets=len(assets),
    )

    return Plan(
        generated_at=now.isoformat(timespec="seconds"),
        concurrency=concurrency,
        total_assets=len(assets),
        workflows=workflow_plans,
        wall_clock_hours_low=wall_clock_hours_low,
        wall_clock_hours_high=wall_clock_hours_high,
        total_job_seconds_low=total_job_seconds_low,
        total_job_seconds_high=total_job_seconds_high,
        judge_cost=judge_cost,
        gpu_cost=gpu_cost,
        deadline=deadline,
        warnings=warnings,
    )


def exit_code(plan: Plan) -> int:
    """Non-zero only for "will not make the deadline" -- the one verdict a
    caller should treat as a hard gate on an automated start. "tight" is a
    warning, not a block: it means the median estimate clears the deadline
    and only the pessimistic tail doesn't."""
    return 1 if plan.deadline.verdict == "will_not_finish" else 0


def plan_to_dict(plan: Plan) -> dict[str, Any]:
    return dataclasses.asdict(plan)


# -------------------------------------------------------------------- rendering


_VERDICT_LABEL = {
    "comfortable": "FITS COMFORTABLY",
    "tight": "TIGHT -- median fits, p90 does not",
    "will_not_finish": "WILL NOT FINISH",
}


def render_text(plan: Plan) -> str:
    lines = ["comfyctl plan", "=" * 78]
    lines.append(
        f"generated_at={plan.generated_at}  concurrency={plan.concurrency}  total_assets={plan.total_assets}"
    )
    lines.append("")

    for wf in plan.workflows:
        lines.append(f"workflow: {wf.workflow}")
        lines.append(
            f"  assets: {wf.kind_counts.get('single', 0)} single, {wf.kind_counts.get('sequence', 0)} "
            f"sequence -- {wf.naive_jobs} naive job(s)"
        )
        lines.append(
            f"  per-job duration: {wf.duration.label}  median={wf.duration.median_s:.1f}s  "
            f"p90={wf.duration.p90_s:.1f}s"
        )
        retry_label = (
            "assumed (no history)"
            if wf.retry.source == "assumed"
            else f"history, n={wf.retry.sample_size}{' -- LOW CONFIDENCE' if wf.retry.low_confidence else ''}"
        )
        lines.append(
            f"  QC retry multiplier: {retry_label}  x{wf.retry.multiplier:.2f}  "
            f"-> {wf.effective_jobs:.1f} effective job(s)"
        )
        lines.append(
            f"  job-time: median {wf.job_seconds_median:.0f}s ({wf.job_seconds_median / 3600:.2f}h)  "
            f"p90 {wf.job_seconds_p90:.0f}s ({wf.job_seconds_p90 / 3600:.2f}h)"
        )
        lines.append("")

    lines.append("-" * 78)
    lines.append(
        f"wall-clock estimate: {plan.wall_clock_hours_low:.2f}h - {plan.wall_clock_hours_high:.2f}h "
        f"(concurrency={plan.concurrency})"
    )

    jc = plan.judge_cost
    pf_label = (
        "assumed 0% (no history)"
        if jc.prefilter.source == "assumed"
        else (
            f"history, n={jc.prefilter.sample_size}, {jc.prefilter.shortcircuit_rate * 100:.0f}%"
            f"{' -- LOW CONFIDENCE' if jc.prefilter.low_confidence else ''}"
        )
    )
    lines.append(
        f"judge cost estimate: ${jc.usd_estimate:.2f}  "
        f"(worst case if the prefilter never short-circuits: ${jc.usd_worst_case:.2f})"
    )
    lines.append(f"  model={jc.model}  self-consistency={jc.self_consistency_n}  prefilter short-circuit: {pf_label}")

    if plan.gpu_cost.hourly_rate is not None:
        lines.append(
            f"gpu cost estimate: ${plan.gpu_cost.usd_low:.2f} - ${plan.gpu_cost.usd_high:.2f}  "
            f"(@ ${plan.gpu_cost.hourly_rate:.2f}/hr)"
        )
    else:
        lines.append("gpu cost estimate: n/a (pass --gpu-hourly-rate)")

    lines.append("")
    lines.append("DEADLINE")
    d = plan.deadline
    if d.verdict == "no_deadline":
        lines.append("  no --deadline / --hours given -- estimate only, no pass/fail verdict.")
    else:
        lines.append(f"  deadline: {d.deadline_hours:.2f}h from now")
        lines.append(f"  verdict: {_VERDICT_LABEL[d.verdict]}")
        if d.suggestions:
            lines.append("  what would make this fit:")
            for s in d.suggestions:
                lines.append(f"    - {s}")

    if plan.warnings:
        lines.append("")
        lines.append("WARNINGS")
        for w in plan.warnings:
            lines.append(f"  - {w}")

    return "\n".join(lines)
