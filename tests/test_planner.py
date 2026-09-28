"""Tests for planner.py (`comfyctl plan`).

No network, no GPU: history is seeded directly into a temp SQLite file using
the exact schema `adapters/sqlite_store.py` creates (via a real `SQLiteStore`,
so a schema drift there would break this test file too rather than silently
diverging), and every cost/duration number is checked against hand-computed
arithmetic -- nothing here trusts the planner's own numbers back at it.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import sqlite3
from pathlib import Path

import pytest
import yaml

from comfy_controller import cli
from comfy_controller.adapters.claude_judge import RubricConfig
from comfy_controller.adapters.sqlite_store import SQLiteStore
from comfy_controller.models import Asset, AssetKind
from comfy_controller.planner import (
    PlanError,
    TokenAssumptions,
    _percentile,
    build_plan,
    exit_code,
    plan_to_dict,
    render_text,
    resolve_deadline_hours,
)

# --------------------------------------------------------------------- seeding


def _make_db(tmp_path: Path, name: str = "run.db") -> Path:
    """A real SQLiteStore's schema, on disk, with nothing in it -- exactly
    the file `comfyctl run` would have created before any batch ran."""
    path = tmp_path / name
    store = SQLiteStore(path)
    asyncio.run(store.close())
    return path


def _seed_asset(conn: sqlite3.Connection, asset: Asset, *, state: str = "saved") -> None:
    conn.execute(
        "INSERT INTO assets (id, asset_json, state) VALUES (?, ?, ?)",
        (asset.id, asset.model_dump_json(), state),
    )


def _seed_attempt(
    conn: sqlite3.Connection,
    asset_id: str,
    attempt: int,
    *,
    t0: float,
    submission_gaps: list[float],
    final_gap: float,
    final_state: str = "saved",
    verdict_summary: str | None = "pass",
) -> None:
    """One (asset_id, attempt) claim cycle's `run_log` rows: CLAIMED at `t0`,
    one SUBMITTED row per entry in `submission_gaps` (each that many seconds
    after the previous row), then one terminal transition row `final_gap`
    seconds after the last SUBMITTED row.

    `_extract_group_stats` (planner.py) measures a job's duration as the gap
    from its own SUBMITTED row to whatever comes next -- for a single-
    submission attempt, that is exactly `final_gap`, which is what most
    tests below control directly.
    """
    ts = t0
    conn.execute(
        "INSERT INTO run_log (asset_id, attempt, ts, state) VALUES (?, ?, ?, 'claimed')",
        (asset_id, attempt, ts),
    )
    for gap in submission_gaps:
        ts += gap
        conn.execute(
            "INSERT INTO run_log (asset_id, attempt, ts, state) VALUES (?, ?, ?, 'submitted')",
            (asset_id, attempt, ts),
        )
    ts += final_gap
    conn.execute(
        "INSERT INTO run_log (asset_id, attempt, ts, state, verdict_summary) VALUES (?, ?, ?, ?, ?)",
        (asset_id, attempt, ts, final_state, verdict_summary),
    )


def _rubric(**overrides) -> RubricConfig:
    defaults = dict(
        model="claude-opus-5",
        self_consistency_n=3,
        pricing={"claude-opus-5": {"input_per_mtok": 3.0, "output_per_mtok": 15.0}},
        cache_read_multiplier=0.1,
        cache_write_multiplier=1.25,
    )
    defaults.update(overrides)
    return RubricConfig(**defaults)


# ------------------------------------------------------------------ percentile


def test_percentile_matches_hand_computed_median_and_p90():
    data = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    assert _percentile(data, 0.5) == pytest.approx(55.0)
    assert _percentile(data, 0.9) == pytest.approx(91.0)


def test_percentile_single_value():
    assert _percentile([42.0], 0.5) == 42.0
    assert _percentile([42.0], 0.9) == 42.0


# --------------------------------------------------------------------- duration


def test_duration_stats_from_history_median_and_p90(tmp_path):
    db_path = _make_db(tmp_path)
    wf = "wf.json"
    durations = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]

    conn = sqlite3.connect(db_path)
    try:
        assets = []
        for i, d in enumerate(durations):
            asset = Asset(id=f"a{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=d)
        conn.commit()
    finally:
        conn.close()

    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric())
    wf_plan = plan.workflows[0]
    assert wf_plan.duration.source == "history"
    assert wf_plan.duration.sample_size == 10
    assert wf_plan.duration.median_s == pytest.approx(55.0)
    assert wf_plan.duration.p90_s == pytest.approx(91.0)
    assert wf_plan.duration.low_confidence is False


def test_duration_low_confidence_below_threshold(tmp_path):
    db_path = _make_db(tmp_path)
    wf = "wf.json"
    conn = sqlite3.connect(db_path)
    try:
        assets = []
        for i, d in enumerate([10.0, 20.0]):
            asset = Asset(id=f"a{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=d)
        conn.commit()
    finally:
        conn.close()

    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric())
    wf_plan = plan.workflows[0]
    assert wf_plan.duration.sample_size == 2
    assert wf_plan.duration.low_confidence is True
    assert any("rough guess" in w for w in plan.warnings)


def test_empty_history_requires_assume_seconds(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id="a0", workflow="wf.json")]

    with pytest.raises(PlanError, match="assume-seconds"):
        build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric())


def test_empty_history_falls_back_to_assume_seconds(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id="a0", workflow="wf.json")]

    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=42.0)
    wf_plan = plan.workflows[0]
    assert wf_plan.duration.source == "assumed"
    assert wf_plan.duration.sample_size == 0
    assert wf_plan.duration.median_s == 42.0
    assert wf_plan.duration.p90_s == 42.0
    assert any("no per-job duration history" in w for w in plan.warnings)


def test_no_history_db_file_at_all(tmp_path):
    """A config nobody has ever run against: db_path doesn't exist yet."""
    db_path = tmp_path / "never-created.db"
    assert not db_path.exists()
    assets = [Asset(id="a0", workflow="wf.json")]

    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=10.0)
    assert plan.workflows[0].duration.source == "assumed"


# ------------------------------------------------------------------------ retry


def test_retry_multiplier_from_observed_extra_submissions(tmp_path):
    db_path = _make_db(tmp_path)
    wf = "wf.json"
    conn = sqlite3.connect(db_path)
    try:
        assets = []
        # 5 attempts with exactly 1 submission (no retry).
        for i in range(5):
            asset = Asset(id=f"clean{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=10.0)
        # 5 attempts with 2 submissions (one QC retry each).
        for i in range(5):
            asset = Asset(id=f"retried{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0, 5.0], final_gap=10.0)
        conn.commit()
    finally:
        conn.close()

    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric())
    wf_plan = plan.workflows[0]
    # total observed = 5*1 + 5*2 = 15; total expected (single assets) = 10.
    assert wf_plan.retry.multiplier == pytest.approx(1.5)
    assert wf_plan.retry.source == "history"
    assert wf_plan.retry.sample_size == 10  # 10 judged (verdict-bearing) attempts


def test_retry_multiplier_assumed_when_no_history(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id="a0", workflow="wf.json")]
    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=10.0)
    wf_plan = plan.workflows[0]
    assert wf_plan.retry.source == "assumed"
    assert wf_plan.retry.multiplier == 1.0
    assert any("no retry history" in w for w in plan.warnings)


def test_sequence_frame_count_multiplies_naive_jobs_and_sets_expected(tmp_path):
    db_path = _make_db(tmp_path)
    wf = "wf.json"
    conn = sqlite3.connect(db_path)
    try:
        seq_asset = Asset(id="seq0", workflow=wf, kind=AssetKind.SEQUENCE, frame_count=5)
        _seed_asset(conn, seq_asset)
        # 5 frames submitted, no retries -> observed == expected == 5.
        _seed_attempt(
            conn, seq_asset.id, attempt=1, t0=0.0,
            submission_gaps=[1.0, 1.0, 1.0, 1.0], final_gap=1.0,
        )
        conn.commit()
    finally:
        conn.close()

    plan_assets = [Asset(id="new-seq", workflow=wf, kind=AssetKind.SEQUENCE, frame_count=5)]
    plan = build_plan(plan_assets, db_path=db_path, concurrency=1, rubric=_rubric())
    wf_plan = plan.workflows[0]
    assert wf_plan.naive_jobs == 5
    assert wf_plan.retry.multiplier == pytest.approx(1.0)
    assert wf_plan.kind_counts == {"single": 0, "sequence": 1}


# --------------------------------------------------------------------- prefilter


def test_prefilter_shortcircuit_rate_detected(tmp_path):
    db_path = _make_db(tmp_path)
    wf = "wf.json"
    conn = sqlite3.connect(db_path)
    try:
        assets = []
        for i in range(3):
            asset = Asset(id=f"pf{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(
                conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=5.0,
                verdict_summary="fail:prefilter_sharpness",
            )
        for i in range(2):
            asset = Asset(id=f"pf-mixed{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(
                conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=5.0,
                verdict_summary="fail:prefilter_exposure,prefilter_aspect_ratio",
            )
        for i in range(5):
            asset = Asset(id=f"real{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(
                conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=5.0,
                verdict_summary="pass",
            )
        conn.commit()
    finally:
        conn.close()

    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric())
    assert plan.judge_cost.prefilter.source == "history"
    assert plan.judge_cost.prefilter.sample_size == 10
    assert plan.judge_cost.prefilter.shortcircuit_rate == pytest.approx(0.5)

    # The worst-case judge cost (never short-circuits) must be strictly
    # higher than the history-informed estimate, since 50% of sessions
    # historically never called the paid API at all.
    assert plan.judge_cost.usd_worst_case > plan.judge_cost.usd_estimate > 0


def test_prefilter_not_confused_by_a_real_rubric_check_named_similarly(tmp_path):
    db_path = _make_db(tmp_path)
    wf = "wf.json"
    conn = sqlite3.connect(db_path)
    try:
        asset = Asset(id="a0", workflow=wf)
        _seed_asset(conn, asset)
        # A real judge failure (not every failed check is a prefilter_* name)
        # must never be counted as a short-circuit.
        _seed_attempt(
            conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=5.0,
            verdict_summary="fail:prefilter_sharpness,composition",
        )
        conn.commit()
    finally:
        conn.close()

    plan = build_plan([asset], db_path=db_path, concurrency=1, rubric=_rubric())
    assert plan.judge_cost.prefilter.shortcircuit_rate == pytest.approx(0.0)


def test_missing_pricing_warns_and_costs_zero(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id="a0", workflow="wf.json")]
    rubric = _rubric(model="claude-opus-5", pricing={})  # no entry for the configured model

    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=rubric, assume_seconds=10.0)
    assert plan.judge_cost.usd_estimate == 0.0
    assert any("no `pricing:` entry" in w for w in plan.warnings)


# ------------------------------------------------------------------ wall clock


def test_wall_clock_and_gpu_cost_arithmetic(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(8)]

    plan = build_plan(
        assets, db_path=db_path, concurrency=4, rubric=_rubric(), assume_seconds=100.0, gpu_hourly_rate=3.0,
    )
    wf_plan = plan.workflows[0]
    # Flat assumed duration -> no distribution, median == p90, retry x1.0.
    assert wf_plan.naive_jobs == 8
    assert wf_plan.job_seconds_median == pytest.approx(8 * 100.0)
    assert wf_plan.job_seconds_p90 == pytest.approx(8 * 100.0)

    expected_hours = (8 * 100.0) / 4 / 3600.0
    assert plan.wall_clock_hours_low == pytest.approx(expected_hours)
    assert plan.wall_clock_hours_high == pytest.approx(expected_hours)

    assert plan.gpu_cost.hourly_rate == 3.0
    assert plan.gpu_cost.usd_low == pytest.approx(expected_hours * 3.0)
    assert plan.gpu_cost.usd_high == pytest.approx(expected_hours * 3.0)


def test_gpu_cost_not_estimated_without_hourly_rate(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id="a0", workflow="wf.json")]
    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=10.0)
    assert plan.gpu_cost.hourly_rate is None
    assert plan.gpu_cost.usd_low is None
    assert plan.gpu_cost.usd_high is None
    assert any("GPU cost was not estimated" in w for w in plan.warnings)


def test_higher_concurrency_reduces_wall_clock(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(10)]

    slow = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=60.0)
    fast = build_plan(assets, db_path=db_path, concurrency=5, rubric=_rubric(), assume_seconds=60.0)
    assert fast.wall_clock_hours_high == pytest.approx(slow.wall_clock_hours_high / 5)


# ------------------------------------------------------------------------ deadline


def test_deadline_resolution_hours_and_hhmm():
    now = dt.datetime(2026, 9, 28, 23, 0, 0)
    assert resolve_deadline_hours(deadline=None, hours=8.0, now=now) == 8.0

    # 07:00 tomorrow, from 23:00 -- 8 hours away.
    hours = resolve_deadline_hours(deadline="07:00", hours=None, now=now)
    assert hours == pytest.approx(8.0)

    # Already-passed time today rolls to tomorrow, not a negative number.
    later_now = dt.datetime(2026, 9, 28, 8, 0, 0)
    hours2 = resolve_deadline_hours(deadline="07:00", hours=None, now=later_now)
    assert hours2 == pytest.approx(23.0)

    assert resolve_deadline_hours(deadline=None, hours=None, now=now) is None


def test_deadline_resolution_rejects_bad_input():
    now = dt.datetime(2026, 9, 28, 23, 0, 0)
    with pytest.raises(PlanError):
        resolve_deadline_hours(deadline="07:00", hours=8.0, now=now)
    with pytest.raises(PlanError):
        resolve_deadline_hours(deadline="not-a-time", hours=None, now=now)
    with pytest.raises(PlanError):
        resolve_deadline_hours(deadline=None, hours=-1.0, now=now)


def test_deadline_verdict_comfortable(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(4)]
    # 4 jobs * 10s / concurrency 4 = 10s wall clock, tiny compared to 1h deadline.
    plan = build_plan(
        assets, db_path=db_path, concurrency=4, rubric=_rubric(), assume_seconds=10.0, deadline_hours=1.0,
    )
    assert plan.deadline.verdict == "comfortable"
    assert plan.deadline.suggestions == []
    assert exit_code(plan) == 0


def test_deadline_verdict_will_not_finish_has_suggestions(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(100)]
    # 100 jobs * 3600s / concurrency 1 = 100h, deadline of 1h is nowhere close.
    plan = build_plan(
        assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=3600.0, deadline_hours=1.0,
    )
    assert plan.deadline.verdict == "will_not_finish"
    assert plan.deadline.suggestions  # non-empty: concurrency / fewer assets / later deadline
    assert exit_code(plan) == 1


def test_deadline_verdict_tight_when_median_fits_but_p90_does_not(tmp_path):
    db_path = _make_db(tmp_path)
    wf = "wf.json"
    conn = sqlite3.connect(db_path)
    try:
        assets = []
        # A wide duration spread: most jobs are fast, a long tail is very slow,
        # so p90 >> median for this workflow's per-job time.
        durations = [10.0] * 8 + [500.0, 1000.0]
        for i, d in enumerate(durations):
            asset = Asset(id=f"a{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=d)
        conn.commit()
    finally:
        conn.close()

    plan_assets = [Asset(id="new0", workflow=wf)]
    # naive_jobs=1, concurrency=1: median duration and p90 duration bound the
    # wall-clock hours directly.
    plan_low = build_plan(plan_assets, db_path=db_path, concurrency=1, rubric=_rubric())
    median_h = plan_low.wall_clock_hours_low
    p90_h = plan_low.wall_clock_hours_high
    assert median_h < p90_h  # sanity: the seeded spread actually produced a gap

    tight_deadline = (median_h + p90_h) / 2
    plan = build_plan(
        plan_assets, db_path=db_path, concurrency=1, rubric=_rubric(), deadline_hours=tight_deadline,
    )
    assert plan.deadline.verdict == "tight"
    assert exit_code(plan) == 0  # tight does not gate an automated start, only will_not_finish does


def test_no_deadline_given_reports_estimate_only(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id="a0", workflow="wf.json")]
    plan = build_plan(assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=10.0)
    assert plan.deadline.verdict == "no_deadline"
    assert plan.deadline.deadline_hours is None
    assert exit_code(plan) == 0


# ----------------------------------------------------------------- input errors


def test_build_plan_rejects_empty_manifest(tmp_path):
    db_path = _make_db(tmp_path)
    with pytest.raises(PlanError):
        build_plan([], db_path=db_path, concurrency=1, rubric=_rubric())


def test_build_plan_rejects_bad_concurrency(tmp_path):
    db_path = _make_db(tmp_path)
    with pytest.raises(PlanError):
        build_plan([Asset(id="a0", workflow="wf.json")], db_path=db_path, concurrency=0, rubric=_rubric())


# --------------------------------------------------------------------- rendering


def test_render_text_contains_key_sections(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id="a0", workflow="wf.json")]
    plan = build_plan(
        assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=10.0,
        gpu_hourly_rate=2.0, deadline_hours=1.0,
    )
    text = render_text(plan)
    assert "comfyctl plan" in text
    assert "wf.json" in text
    assert "wall-clock estimate" in text
    assert "judge cost estimate" in text
    assert "gpu cost estimate" in text
    assert "DEADLINE" in text
    assert "FITS COMFORTABLY" in text


def test_plan_to_dict_is_json_serializable(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id="a0", workflow="wf.json")]
    plan = build_plan(
        assets, db_path=db_path, concurrency=1, rubric=_rubric(), assume_seconds=10.0, deadline_hours=1.0,
    )
    data = plan_to_dict(plan)
    dumped = json.dumps(data)
    reloaded = json.loads(dumped)
    assert reloaded["deadline"]["verdict"] == "comfortable"
    assert reloaded["workflows"][0]["workflow"] == "wf.json"


# ------------------------------------------------------------------------- CLI


def _write_workflow(tmp_path: Path) -> Path:
    path = tmp_path / "wf.json"
    graph = {"3": {"class_type": "KSampler", "inputs": {"seed": 0}}}
    path.write_text(json.dumps(graph))
    return path


def test_cmd_plan_end_to_end(tmp_path, capsys):
    wf = _write_workflow(tmp_path)
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump([{"id": "a0", "workflow": str(wf)}]))

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "judge_backend": "fake",
                "db_path": str(tmp_path / "batch.db"),
                "rubric_path": str(tmp_path / "no-such-rubric.yaml"),
                "concurrency": 2,
            }
        )
    )

    # Through `cli.main` (not a bare `args.func`) so `configure_logging()` has
    # routed structlog's own chatter (e.g. `CostTracker`'s `judge.usage` debug
    # line) to stderr -- otherwise it would land on stdout, right where the
    # `--json` output is supposed to be the only thing printed.
    code = cli.main(["plan", "--config", str(config_path), str(manifest), "--assume-seconds", "30", "--json"])
    out = capsys.readouterr().out
    data = json.loads(out)

    assert code == 0
    assert data["workflows"][0]["workflow"] == str(wf)
    assert data["deadline"]["verdict"] == "no_deadline"


def test_cmd_plan_missing_assume_seconds_errors_via_main(tmp_path, capsys):
    wf = _write_workflow(tmp_path)
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump([{"id": "a0", "workflow": str(wf)}]))

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "judge_backend": "fake",
                "db_path": str(tmp_path / "batch.db"),
                "rubric_path": str(tmp_path / "no-such-rubric.yaml"),
            }
        )
    )

    code = cli.main(["plan", "--config", str(config_path), str(manifest)])
    err = capsys.readouterr().err
    assert code == 1
    assert "assume-seconds" in err
