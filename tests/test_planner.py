"""Tests for planner.py (`comfyctl plan`).

No network, no GPU: history is seeded directly into a temp SQLite file using
the exact schema `adapters/sqlite_store.py` creates (via a real `SQLiteStore`,
so a schema drift there would break this test file too rather than silently
diverging), and every cost/duration number is checked against hand-computed
arithmetic -- nothing here trusts the planner's own numbers back at it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import json
import sqlite3
from types import SimpleNamespace
from pathlib import Path

import pytest
import yaml

from comfy_controller import cli
from comfy_controller.adapters.claude_judge import RubricConfig
from comfy_controller.adapters.sqlite_store import SQLiteStore
from comfy_controller.config import BudgetLimits
from comfy_controller.models import Asset, AssetKind
from comfy_controller.planner import (
    PlanError,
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
    gpu_s: float | None = 10.0,
    final_state: str = "saved",
    verdict_summary: str | None = "pass",
) -> None:
    """One (asset_id, attempt) claim cycle's `run_log` rows: CLAIMED at `t0`,
    one SUBMITTED row per entry in `submission_gaps` (each that many seconds
    after the previous row), then one terminal transition row `final_gap`
    seconds after the last SUBMITTED row.

    planner.py reads a job's GPU seconds (`gpu_s`) off its own SUBMITTED row.
    The gaps also hold queue wait and judging, and must not reach a plan.
    """
    ts = t0
    conn.execute(
        "INSERT INTO run_log (asset_id, attempt, ts, state) VALUES (?, ?, ?, 'claimed')",
        (asset_id, attempt, ts),
    )
    for gap in submission_gaps:
        ts += gap
        conn.execute(
            "INSERT INTO run_log (asset_id, attempt, ts, state, duration) VALUES (?, ?, ?, 'submitted', ?)",
            (asset_id, attempt, ts, gpu_s),
        )
    ts += final_gap
    conn.execute(
        "INSERT INTO run_log (asset_id, attempt, ts, state, verdict_summary) VALUES (?, ?, ?, ?, ?)",
        (asset_id, attempt, ts, final_state, verdict_summary),
    )


def _seed(db_path: Path, durations: list[float | None], wf: str = "wf.json") -> list[Asset]:
    """One single-submission attempt per GPU duration, each waiting 240 s for
    its result behind other workers' jobs; returns the seeded assets."""
    conn = sqlite3.connect(db_path)
    try:
        assets = []
        for i, d in enumerate(durations):
            asset = Asset(id=f"a{i}", workflow=wf)
            assets.append(asset)
            _seed_asset(conn, asset)
            _seed_attempt(conn, asset.id, attempt=1, t0=0.0, submission_gaps=[1.0], final_gap=240.0, gpu_s=d)
        conn.commit()
    finally:
        conn.close()
    return assets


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


# --------------------------------------------------------------------- duration


def test_duration_p50_p90_from_history(tmp_path):
    db_path = _make_db(tmp_path)
    assets = _seed(db_path, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])

    plan = build_plan(assets, db_path=db_path, rubric=_rubric())
    wf_plan = plan.workflows[0]
    assert wf_plan.samples == 10
    assert wf_plan.p50_s == pytest.approx(55.0)
    assert wf_plan.p90_s == pytest.approx(91.0)
    assert plan.warnings == []


def test_thin_history_warns(tmp_path):
    db_path = _make_db(tmp_path)
    assets = _seed(db_path, [10.0, 20.0])

    plan = build_plan(assets, db_path=db_path, rubric=_rubric())
    assert plan.workflows[0].samples == 2
    assert any("rough guess" in w for w in plan.warnings)


def test_empty_history_requires_assume_seconds(tmp_path):
    db_path = _make_db(tmp_path)
    with pytest.raises(PlanError, match="assume-seconds"):
        build_plan([Asset(id="a0", workflow="wf.json")], db_path=db_path, rubric=_rubric())


def test_empty_history_falls_back_to_assume_seconds(tmp_path):
    db_path = _make_db(tmp_path)
    plan = build_plan([Asset(id="a0", workflow="wf.json")], db_path=db_path, rubric=_rubric(), assume_seconds=42.0)
    wf_plan = plan.workflows[0]
    assert wf_plan.samples == 0
    assert wf_plan.p50_s == wf_plan.p90_s == 42.0
    assert wf_plan.retry_multiplier == 1.0
    assert any("no history" in w for w in plan.warnings)


def test_history_without_gpu_times_is_a_guess_not_a_measurement(tmp_path):
    """Runs made before GPU seconds were recorded only hold submit-to-result gaps."""
    db_path = _make_db(tmp_path)
    assets = _seed(db_path, [None] * 10)
    with pytest.raises(PlanError, match="assume-seconds"):
        build_plan(assets, db_path=db_path, rubric=_rubric())

    plan = build_plan(assets, db_path=db_path, rubric=_rubric(), assume_seconds=42.0)
    assert plan.hours_p90 == pytest.approx(10 * 42 / 3600)
    assert any("42s/job assumed" in w and "rough guess" in w for w in plan.warnings)


def test_no_history_db_file_at_all(tmp_path):
    """A config nobody has ever run against: db_path doesn't exist yet."""
    db_path = tmp_path / "never-created.db"
    plan = build_plan([Asset(id="a0", workflow="wf.json")], db_path=db_path, rubric=_rubric(), assume_seconds=10.0)
    assert plan.workflows[0].samples == 0
    assert not db_path.exists()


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

    plan = build_plan(assets, db_path=db_path, rubric=_rubric())
    wf_plan = plan.workflows[0]
    # total observed = 5*1 + 5*2 = 15; total expected (single assets) = 10.
    assert wf_plan.retry_multiplier == pytest.approx(1.5)
    assert wf_plan.jobs == pytest.approx(10 * 1.5)


def test_sequence_frame_count_is_the_expected_job_count(tmp_path):
    db_path = _make_db(tmp_path)
    wf = "wf.json"
    conn = sqlite3.connect(db_path)
    try:
        seq_asset = Asset(id="seq0", workflow=wf, kind=AssetKind.SEQUENCE, frame_count=5)
        _seed_asset(conn, seq_asset)
        # 5 frames submitted, no retries -> observed == expected == 5.
        _seed_attempt(conn, seq_asset.id, attempt=1, t0=0.0, submission_gaps=[1.0] * 5, final_gap=1.0)
        conn.commit()
    finally:
        conn.close()

    plan_assets = [Asset(id="new-seq", workflow=wf, kind=AssetKind.SEQUENCE, frame_count=5)]
    plan = build_plan(plan_assets, db_path=db_path, rubric=_rubric())
    assert plan.workflows[0].retry_multiplier == pytest.approx(1.0)
    assert plan.workflows[0].jobs == pytest.approx(5.0)


# ------------------------------------------------------------------- judge cost


def test_judge_cost_arithmetic(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(2)]
    plan = build_plan(assets, db_path=db_path, rubric=_rubric(), assume_seconds=10.0)
    # 2 jobs x self-consistency 3 = 6 calls. A call is priced as calibration prices it:
    # 1500 tokens of text and 1398 for a 1024x1024 image @ $3, 700 of reply @ $15.
    assert plan.judge_calls == 6
    assert plan.judge_usd == pytest.approx(6 * ((1500 + 1398) * 3.0 + 700 * 15.0) / 1e6)


def test_a_rubric_decided_by_code_costs_nothing(tmp_path):
    check = SimpleNamespace(decided_by="code", exemplar_images=[])
    rubric = dataclasses.replace(_rubric(), checks=(check,))
    plan = build_plan([Asset(id="a", workflow="wf.json")], db_path=_make_db(tmp_path), rubric=rubric, assume_seconds=10.0)
    assert (plan.judge_calls, plan.judge_usd) == (0, 0.0)


def test_two_tiers_give_a_cost_range(tmp_path):
    db_path = _make_db(tmp_path)
    rubric = _rubric(pricing={
        "claude-opus-5": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
        "cheap": {"input_per_mtok": 0.3, "output_per_mtok": 1.5},
    })
    object.__setattr__(rubric, "first_tier_model", "cheap")  # what from_yaml does once a model is approved
    plan = build_plan([Asset(id=f"a{i}", workflow="wf.json") for i in range(1000)], db_path=db_path, rubric=rubric, assume_seconds=10.0)

    top = 3000 * ((1500 + 1398) * 3.0 + 700 * 15.0) / 1e6  # $57.58
    assert plan.judge_usd_low == pytest.approx(top / 10 + top * 0.05)  # only the 5% spot check
    assert plan.judge_usd == pytest.approx(top / 10 + top)  # the second model looks at every image
    assert plan.judge_calls == 6000
    text = render_text(plan)
    assert "judge cost estimate: $8.64 - $63.34" in text and "up to 6000 API call(s)" in text


def test_missing_pricing_warns_and_costs_zero(tmp_path):
    db_path = _make_db(tmp_path)
    plan = build_plan(
        [Asset(id="a0", workflow="wf.json")], db_path=db_path, rubric=_rubric(pricing={}), assume_seconds=10.0
    )
    assert plan.judge_usd == 0.0
    assert any("no `pricing:` entry" in w for w in plan.warnings)


# ------------------------------------------------------------------ wall clock


def test_wall_clock_is_serial_sum_and_gpu_cost(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(8)]

    plan = build_plan(assets, db_path=db_path, rubric=_rubric(), assume_seconds=100.0, gpu_hourly_rate=3.0)
    expected_hours = 8 * 100.0 / 3600.0  # one ComfyUI: jobs run one after another
    assert plan.hours_p50 == pytest.approx(expected_hours)
    assert plan.hours_p90 == pytest.approx(expected_hours)
    assert plan.gpu_usd == pytest.approx(expected_hours * 3.0)


def test_gpu_cost_not_estimated_without_hourly_rate(tmp_path):
    db_path = _make_db(tmp_path)
    plan = build_plan([Asset(id="a0", workflow="wf.json")], db_path=db_path, rubric=_rubric(), assume_seconds=10.0)
    assert plan.gpu_usd is None
    assert "n/a (pass --gpu-hourly-rate)" in render_text(plan)


# ------------------------------------------------------------------------ deadline


def test_deadline_resolution_hours_and_hhmm():
    now = dt.datetime(2026, 9, 28, 23, 0, 0)
    assert resolve_deadline_hours(deadline=None, hours=8.0, now=now) == 8.0

    # 07:00 tomorrow, from 23:00 -- 8 hours away.
    assert resolve_deadline_hours(deadline="07:00", hours=None, now=now) == pytest.approx(8.0)

    # Already-passed time today rolls to tomorrow, not a negative number.
    later_now = dt.datetime(2026, 9, 28, 8, 0, 0)
    assert resolve_deadline_hours(deadline="07:00", hours=None, now=later_now) == pytest.approx(23.0)

    assert resolve_deadline_hours(deadline=None, hours=None, now=now) is None


def test_deadline_resolution_rejects_bad_input():
    now = dt.datetime(2026, 9, 28, 23, 0, 0)
    with pytest.raises(PlanError):
        resolve_deadline_hours(deadline="07:00", hours=8.0, now=now)
    with pytest.raises(PlanError):
        resolve_deadline_hours(deadline="not-a-time", hours=None, now=now)
    with pytest.raises(PlanError):
        resolve_deadline_hours(deadline="25:00", hours=None, now=now)
    with pytest.raises(PlanError):
        resolve_deadline_hours(deadline=None, hours=-1.0, now=now)


def test_deadline_verdict_comfortable(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(4)]
    # 4 jobs * 10s = 40s, tiny compared to a 1h deadline.
    plan = build_plan(assets, db_path=db_path, rubric=_rubric(), assume_seconds=10.0, deadline_hours=1.0)
    assert plan.verdict == "comfortable"
    assert exit_code(plan) == 0


def test_deadline_verdict_will_not_finish(tmp_path):
    db_path = _make_db(tmp_path)
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(100)]
    plan = build_plan(assets, db_path=db_path, rubric=_rubric(), assume_seconds=3600.0, deadline_hours=1.0)
    assert plan.verdict == "will_not_finish"
    assert exit_code(plan) == 1


def test_deadline_verdict_tight_when_p50_fits_but_p90_does_not(tmp_path):
    db_path = _make_db(tmp_path)
    _seed(db_path, [10.0] * 8 + [500.0, 1000.0])  # p90 >> p50

    plan_assets = [Asset(id="new0", workflow="wf.json")]
    estimate = build_plan(plan_assets, db_path=db_path, rubric=_rubric())
    assert estimate.hours_p50 < estimate.hours_p90

    tight_deadline = (estimate.hours_p50 + estimate.hours_p90) / 2
    plan = build_plan(plan_assets, db_path=db_path, rubric=_rubric(), deadline_hours=tight_deadline)
    assert plan.verdict == "tight"
    assert exit_code(plan) == 0  # tight does not gate an automated start, only will_not_finish does


@pytest.mark.parametrize(
    ("budget", "verdict", "warning"),
    [
        ({}, "comfortable", None),
        ({"max_wall_clock_s": 1001, "max_gpu_seconds": 1001, "max_judge_usd": 1.0}, "comfortable", None),
        ({"max_wall_clock_s": 1000}, "will_not_finish", "max_wall_clock_s"),  # a run stops AT its limit
        ({"max_gpu_seconds": 500}, "will_not_finish", "max_gpu_seconds"),
        ({"max_judge_usd": 0.10}, "will_not_finish", "max_judge_usd"),  # 30 calls at $0.0192
        ({"max_judge_usd": 0.40}, "tight", "max_judge_usd"),  # $0.58 is a high guess, so not certain
    ],
)
def test_a_budget_that_ends_the_run_early_is_in_the_verdict(tmp_path, budget, verdict, warning):
    assets = [Asset(id=f"a{i}", workflow="wf.json") for i in range(10)]
    args = dict(db_path=_make_db(tmp_path), rubric=_rubric(), assume_seconds=100.0, budget=BudgetLimits(**budget))
    plan = build_plan(assets, deadline_hours=8.0, **args)
    assert (plan.verdict, exit_code(plan)) == (verdict, int(verdict == "will_not_finish"))
    assert [w.split()[1] for w in plan.warnings if w.startswith("budget:")] == ([warning] if warning else [])
    # Without a deadline a budget can still end the run.
    assert exit_code(build_plan(assets, **args)) == exit_code(plan)


def test_a_budget_only_the_high_estimate_exceeds_is_tight(tmp_path):
    db_path = _make_db(tmp_path)
    _seed(db_path, [10.0] * 8 + [500.0, 1000.0])  # p50 10 s, p90 550 s
    plan = build_plan([Asset(id="new0", workflow="wf.json")], db_path=db_path, rubric=_rubric(),
                      deadline_hours=8.0, budget=BudgetLimits(max_gpu_seconds=100))
    assert (plan.verdict, exit_code(plan)) == ("tight", 0)
    assert "may end the run early" in render_text(plan)


def test_no_deadline_given_reports_estimate_only(tmp_path):
    db_path = _make_db(tmp_path)
    plan = build_plan([Asset(id="a0", workflow="wf.json")], db_path=db_path, rubric=_rubric(), assume_seconds=10.0)
    assert plan.verdict == "no_deadline"
    assert plan.deadline_hours is None
    assert exit_code(plan) == 0


def test_build_plan_rejects_empty_manifest(tmp_path):
    with pytest.raises(PlanError):
        build_plan([], db_path=_make_db(tmp_path), rubric=_rubric())


# --------------------------------------------------------------------- rendering


def test_render_text_contains_key_sections(tmp_path):
    db_path = _make_db(tmp_path)
    plan = build_plan(
        [Asset(id="a0", workflow="wf.json")], db_path=db_path, rubric=_rubric(), assume_seconds=10.0,
        gpu_hourly_rate=2.0, deadline_hours=1.0,
    )
    text = render_text(plan)
    for needle in ("comfyctl plan", "wf.json", "wall-clock estimate", "judge cost estimate",
                   "gpu cost estimate", "deadline: 1.00h from now", "VERDICT FITS COMFORTABLY"):
        assert needle in text


def test_plan_to_dict_is_json_serializable(tmp_path):
    db_path = _make_db(tmp_path)
    plan = build_plan(
        [Asset(id="a0", workflow="wf.json")], db_path=db_path, rubric=_rubric(), assume_seconds=10.0,
        deadline_hours=1.0,
    )
    reloaded = json.loads(json.dumps(plan_to_dict(plan)))
    assert reloaded["verdict"] == "comfortable"
    assert reloaded["workflows"][0]["workflow"] == "wf.json"


# ------------------------------------------------------------------------- CLI


def _write_workflow(tmp_path: Path) -> Path:
    path = tmp_path / "wf.json"
    graph = {"3": {"class_type": "KSampler", "inputs": {"seed": 0}}}
    path.write_text(json.dumps(graph))
    return path


def _write_config(tmp_path: Path, concurrency: int = 2) -> Path:
    config_path = tmp_path / f"config-{concurrency}.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "judge_backend": "fake",
                "db_path": str(tmp_path / "batch.db"),
                "rubric_path": str(Path(__file__).parents[1] / "config/rubric.yaml"),
                "concurrency": concurrency,
            }
        )
    )
    return config_path


def test_cmd_plan_end_to_end(tmp_path, capsys):
    wf = _write_workflow(tmp_path)
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump([{"id": "a0", "workflow": str(wf)}]))

    # Through `cli.main` (not a bare `args.func`) so `configure_logging()` has
    # routed structlog's own chatter (e.g. `CostTracker`'s `judge.usage` debug
    # line) to stderr -- otherwise it would land on stdout, right where the
    # `--json` output is supposed to be the only thing printed.
    argv = ["plan", "--config", str(_write_config(tmp_path)), str(manifest)]
    code = cli.main([*argv, "--assume-seconds", "30", "--json"])
    data = json.loads(capsys.readouterr().out)

    assert code == 0
    assert data["workflows"][0]["workflow"] == str(wf)
    assert data["verdict"] == "no_deadline"


def test_cmd_plan_obeys_the_budget_in_the_config(tmp_path, capsys):
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump([{"id": "a0", "workflow": str(_write_workflow(tmp_path))}]))
    config = _write_config(tmp_path)
    config.write_text(config.read_text() + "budget: {max_gpu_seconds: 20}\n")
    assert cli.main(["plan", "--config", str(config), str(manifest), "--assume-seconds", "30", "--hours", "8"]) == 1
    assert "VERDICT WILL NOT FINISH" in capsys.readouterr().out


def test_cmd_plan_refuses_a_missing_rubric(tmp_path, capsys):
    """It used to plan with an empty rubric and promise $0.00 of judge cost."""
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump([{"id": "a0", "workflow": str(_write_workflow(tmp_path))}]))
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"judge_backend": "fake", "rubric_path": str(tmp_path / "gone.yaml")}))
    assert cli.main(["plan", "--config", str(config), str(manifest), "--assume-seconds", "30"]) == 1
    assert "gone.yaml" in capsys.readouterr().err


def test_concurrency_does_not_change_wall_time(tmp_path, capsys):
    """M11: last night 4 workers ran 40 jobs of 60 s GPU each and logged ~240 s
    per job, waiting in ComfyUI's one queue. 40 more take 40 min whatever the
    concurrency is now, so a 1 h deadline fits; it used to be divided out of the
    logged waits, which said 2.7 h as soon as concurrency changed to 1."""
    wf = _write_workflow(tmp_path)
    _seed(_make_db(tmp_path, "batch.db"), [60.0] * 40, wf=str(wf))
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump([{"id": f"n{i}", "workflow": str(wf)} for i in range(40)]))

    hours = []
    for concurrency in (1, 4):
        argv = ["plan", "--config", str(_write_config(tmp_path, concurrency)), str(manifest)]
        assert cli.main([*argv, "--hours", "1", "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["verdict"] == "comfortable"
        hours.append((data["hours_p50"], data["hours_p90"]))
    assert hours[0] == hours[1]
    assert hours[0][1] == pytest.approx(40 * 60 / 3600)


def test_cmd_plan_missing_assume_seconds_errors_via_main(tmp_path, capsys):
    wf = _write_workflow(tmp_path)
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump([{"id": "a0", "workflow": str(wf)}]))

    code = cli.main(["plan", "--config", str(_write_config(tmp_path)), str(manifest)])
    err = capsys.readouterr().err
    assert code == 1
    assert "assume-seconds" in err
