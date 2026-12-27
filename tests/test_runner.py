"""End-to-end tests for BatchRunner against FakeComfy (via the real ComfyHTTP
adapter) + FakeJudge -- no network, no GPU. One test (`test_breaker_...`) uses
a small hand-rolled in-process ComfyPort stub instead of FakeComfy, because
FakeComfy's fault injection is a single global setting applied uniformly to
every submission -- it cannot make one workflow fail while another succeeds,
which is exactly what partition-isolation needs to prove.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from PIL import Image

from comfy_controller import runner as runner_module
from comfy_controller.adapters.console_notifier import ConsoleNotifier
from comfy_controller.adapters.sqlite_store import SQLiteStore
from comfy_controller.adapters.comfy_http import ComfyHTTP
from comfy_controller.core.policy import CircuitBreaker, RetryDecision
from comfy_controller.models import (
    Asset,
    AssetKind,
    AssetState,
    CheckResult,
    ErrorClass,
    ExecutionError,
    FixProposal,
    HealthVerdict,
    JobOutcome,
    QCVerdict,
)
from comfy_controller.runner import BatchRunner, BudgetLimits, RunnerConfig, _apply_qc_fix, read_all_records
from comfy_controller.supervisor import HealthSupervisor
from comfy_controller.testing.fake_comfy import Fault, FakeComfy, FakeComfyState
from comfy_controller.testing.fake_judge import FakeJudge


# --------------------------------------------------------------------- helpers


def _workflow_json(tmp_path: Path, name: str = "wf.json", *, tag: str | None = None) -> str:
    graph: dict[str, Any] = {
        "1": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 20, "denoise": 1.0}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }
    if tag is not None:
        graph["__test_workflow_tag__"] = tag
    path = tmp_path / name
    path.write_text(json.dumps(graph))
    return str(path)


async def _make_comfy_pair(state: FakeComfyState | None = None) -> tuple[FakeComfy, ComfyHTTP]:
    fc = FakeComfy(state)
    base = await fc.start()
    client = ComfyHTTP(base, client_id="runner-test")
    return fc, client


async def _teardown_comfy(fc: FakeComfy, client: ComfyHTTP) -> None:
    await client.close()
    await fc.stop()


def _make_runner(
    comfy,
    judge,
    db_path: Path,
    *,
    concurrency: int = 2,
    breaker: CircuitBreaker | None = None,
    await_timeout: float = 20.0,
    heartbeat_file: Path | None = None,
    heartbeat_interval_s: float = 30.0,
) -> tuple[BatchRunner, SQLiteStore]:
    store = SQLiteStore(db_path)
    supervisor = HealthSupervisor(comfy, launch_argv=None, stall_timeout=600.0)
    from comfy_controller.adapters.console_notifier import ConsoleNotifier

    config = RunnerConfig(
        concurrency=concurrency,
        tick_interval_s=3600.0,  # tick cadence irrelevant to these tests; keep it out of the way
        await_outcome_timeout_s=await_timeout,
        idle_poll_max_s=0.5,
        # Disabled by default (None) so the many tests in this file that
        # don't care about it never touch the filesystem outside `tmp_path`;
        # RunnerConfig's own default (used by production wiring in cli.py)
        # is a real relative path. Tests that DO care pass one explicitly.
        heartbeat_file=heartbeat_file,
        heartbeat_interval_s=heartbeat_interval_s,
    )
    runner = BatchRunner(
        comfy=comfy,
        store=store,
        judge=judge,
        supervisor=supervisor,
        notifier=ConsoleNotifier(),
        config=config,
        breaker=breaker,
    )
    return runner, store


async def _summary_counts(store: SQLiteStore) -> dict[AssetState, int]:
    return await store.summary()


# -------------------------------------------------------------- happy path


async def test_happy_path_all_saved(tmp_path):
    wf = _workflow_json(tmp_path)
    assets = [Asset(id=f"a{i}", workflow=wf, seed=i) for i in range(10)]

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.NONE))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db")
    try:
        await runner.run(assets)
        summary = await _summary_counts(store)
        assert summary.get(AssetState.SAVED) == 10
        assert sum(summary.values()) == 10
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


# --------------------------------------------------------- node error -> skip


async def test_node_error_retried_then_skipped_review(tmp_path):
    """NODE_ERROR ('RuntimeError: node blew up') doesn't match any TEMPORARY/
    PERMANENT rule, so it classifies UNKNOWN: exactly one retry, then
    SKIPPED_REVIEW. The retry backoff (10s, jittered) is real wall-clock time
    -- SQLiteStore gates `retry_after` against `time.time()`, which isn't
    injectable -- so this test genuinely waits for it."""
    wf = _workflow_json(tmp_path)
    assets = [Asset(id="a0", workflow=wf)]

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.NODE_ERROR, fault_after_n_jobs=0))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run(assets), timeout=30.0)
        summary = await _summary_counts(store)
        assert summary.get(AssetState.SKIPPED_REVIEW) == 1

        records = read_all_records(store)
        rec = next(r for r in records if r.asset.id == "a0")
        assert rec.attempt == 2  # first attempt + exactly one retry
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


# ------------------------------------------------------ missing file -> permanent


async def test_missing_file_permanent_immediately(tmp_path):
    wf = _workflow_json(tmp_path)
    assets = [Asset(id="a0", workflow=wf)]

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.MISSING_FILE, fault_after_n_jobs=0))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run(assets), timeout=10.0)
        summary = await _summary_counts(store)
        assert summary.get(AssetState.PERMANENT_ERROR) == 1

        records = read_all_records(store)
        rec = next(r for r in records if r.asset.id == "a0")
        assert rec.attempt == 1  # no retry at all
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


# ---------------------------------------------------- rejected graph -> permanent


async def test_graph_rejected_by_comfyui_is_permanent_with_no_retry(tmp_path):
    """M1: ComfyUI's HTTP 400 for an unknown node type used to surface as an
    UNKNOWN error and burn a retry on a graph that can never run."""
    wf = tmp_path / "bad.json"
    wf.write_text(json.dumps({
        "1": {"class_type": "NoSuchNode", "inputs": {}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }))
    fc, comfy = await _make_comfy_pair()
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run([Asset(id="a0", workflow=str(wf))]), timeout=30.0)
        rec = read_all_records(store)[0]
        assert rec.state is AssetState.PERMANENT_ERROR
        assert rec.attempt == 1
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


# ------------------------------------------------- reconcile keeps the error


async def test_reconciled_oom_keeps_its_exception_type(tmp_path):
    """L-d: the runner's own history parser hard-coded the error, so an OOM
    found at startup reconciliation was classified UNKNOWN, not TEMPORARY."""
    wf = _workflow_json(tmp_path)
    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.OOM))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db")
    try:
        await store.load_batch([Asset(id="a0", workflow=wf)])
        rec = await store.claim_next(job_key_fn=runner._job_key_fn)
        prompt_id = await comfy.submit(json.loads(Path(wf).read_text()), rec.job_key)
        await comfy.await_outcome(prompt_id, timeout=5)  # it ran and OOMed; the controller then "crashed"
        await store.record_submission("a0", prompt_id)

        await runner._reconcile_startup()

        error = read_all_records(store)[0].last_error
        assert error.exception_type == "torch.cuda.OutOfMemoryError"
        assert runner.classifier.classify(error) is ErrorClass.TEMPORARY
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


# ------------------------------------------------------ one owner of ComfyUI


async def test_run_launches_comfyui_first_and_aclose_stops_its_whole_process_group(tmp_path):
    """X1: with launch_argv set, the controller starts ComfyUI itself before
    any work, and aclose() stops ComfyUI too, not just the bash launcher in
    front of it (here `sleep` stands in for ComfyUI behind `sh`)."""
    fc, comfy = await _make_comfy_pair()
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1)
    sup = runner.supervisor
    real_is_responding = comfy.is_responding

    async def answers_once_launched() -> bool:  # nothing on the port until we launch
        return sup._proc is not None and await real_is_responding()

    comfy.is_responding = answers_once_launched  # type: ignore[method-assign]
    pidfile = tmp_path / "comfyui.pid"
    sup.launch_argv = ["sh", "-c", f"sleep 60 & echo $! > '{pidfile}'; wait"]
    try:
        await asyncio.wait_for(runner.run([Asset(id="a0", workflow=_workflow_json(tmp_path))]), timeout=20.0)
        proc = sup._proc
        assert proc is not None and proc.returncode is None  # launched by run(), still ours
        comfyui_pid = int(pidfile.read_text())
        await sup.aclose()
        assert proc.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(comfyui_pid, 0)
    finally:
        await sup.aclose()
        await store.close()
        await _teardown_comfy(fc, comfy)


# ---------------------------------------------------------------- OOM -> retry


async def test_oom_retried_and_no_restart_requested(tmp_path):
    """OOM classifies TEMPORARY and must never be treated as a worker-crash
    signal (see core/policy.py). The fault is flipped off after the first
    failed submission so the retry succeeds without waiting through the full
    TEMPORARY backoff ladder more than once."""
    wf = _workflow_json(tmp_path)
    assets = [Asset(id="a0", workflow=wf)]

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.OOM, fault_after_n_jobs=0))

    async def _disable_fault_after_first_submission() -> None:
        while fc.state.submitted_count < 1:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)  # let the (near-instant) OOM branch resolve
        fc.state.fault = Fault.NONE

    disabler = asyncio.create_task(_disable_fault_after_first_submission())

    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run(assets), timeout=30.0)
        summary = await _summary_counts(store)
        assert summary.get(AssetState.SAVED) == 1

        assert runner.supervisor.restart_count == 0
        assert runner.supervisor.held is False
    finally:
        await disabler
        await store.close()
        await _teardown_comfy(fc, comfy)


# -------------------------------------------------------- judge fail -> fix -> pass


async def test_judge_fails_then_fix_applied_then_passes(tmp_path):
    wf = _workflow_json(tmp_path)
    assets = [Asset(id="a0", workflow=wf, seed=42)]

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.NONE))
    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", evidence="six fingers", fix=FixProposal(action="reseed"))
    judge.queue_pass()

    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run(assets), timeout=10.0)
        summary = await _summary_counts(store)
        assert summary.get(AssetState.SAVED) == 1
        assert len(judge.calls) == 2  # first fails, second (post-fix) passes
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


# --------------------------------------------------------------- judge unavailable


async def test_judge_unavailable_is_not_saved_and_not_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "_REJUDGE_DELAYS_S", (0.0, 0.0))
    wf = _workflow_json(tmp_path)
    assets = [Asset(id="a0", workflow=wf)]

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.NONE))
    judge = FakeJudge()
    for _ in range(3):  # once in the run, twice in the end-of-run passes
        judge.queue_unavailable("simulated 529")

    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run(assets), timeout=10.0)
        summary = await _summary_counts(store)
        assert summary.get(AssetState.JUDGE_UNAVAILABLE) == 1
        assert summary.get(AssetState.SAVED, 0) == 0
        assert sum(summary.values()) == 1  # never silently dropped
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


@pytest.mark.parametrize(
    ("kind", "state"), [(AssetKind.SINGLE, AssetState.SKIPPED_REVIEW), (AssetKind.SEQUENCE, AssetState.PARKED_APPROVAL)]
)
async def test_success_without_output_files_is_a_failure_and_never_judged(tmp_path, kind, state):
    """M10: with comfy_output_dir unset, a job that saved nothing was judged on
    its text alone, and passed."""
    judge = FakeJudge()
    comfy = _ScriptedComfy(lambda pid, _g: JobOutcome(prompt_id=pid, succeeded=True))
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    runner.retry_policy.next_action = lambda *_a, attempt, kind: RetryDecision(attempt < 1, 0.0, state)
    try:
        asset = Asset(id="a0", kind=kind, workflow=_workflow_json(tmp_path), frame_count=1)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        rec = read_all_records(store)[0]
        assert (rec.state, rec.last_error.exception_type) == (state, "NoOutput")
        assert judge.calls == []
        assert comfy._n == 2  # it gets the one retry an unknown error gets
    finally:
        await store.close()


async def test_reconciled_success_without_output_files_is_never_judged(tmp_path):
    """M10, found at startup after a crash."""
    class _Remembers(_ScriptedComfy):
        async def history(self, prompt_id: str):
            return {"status": {"status_str": "success"}, "outputs": {}}

    judge = FakeJudge()
    runner, store = _make_runner(_Remembers(_saves_all), judge, tmp_path / "s.db")
    try:
        await store.load_batch([Asset(id="a0", workflow=_workflow_json(tmp_path))])
        await store.claim_next(job_key_fn=runner._job_key_fn)
        await store.record_submission("a0", "before-the-crash")
        await runner._reconcile_startup()
        assert read_all_records(store)[0].state is AssetState.SKIPPED_REVIEW
        assert judge.calls == []
    finally:
        await store.close()


@pytest.mark.parametrize("kind", list(AssetKind))
@pytest.mark.parametrize("passes", [True, False])
async def test_short_judge_outage_is_rejudged_from_disk_before_the_report(tmp_path, kind, passes):
    """M9: one failed Claude call marked an asset JUDGE_UNAVAILABLE for good."""
    judge = FakeJudge()
    judge.queue_unavailable()
    judge.queue_unavailable()  # still down on the first end-of-run pass
    if kind is AssetKind.SEQUENCE:
        judge.queue_pass()  # frame 0
    if not passes:
        judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    comfy = _ScriptedComfy(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    slept = _skip_backoff(runner)
    reports: list[dict[AssetState, int]] = []

    async def morning_report(summary, _records) -> None:
        reports.append(summary)

    runner.notifier.morning_report = morning_report
    try:
        asset = Asset(id="a0", kind=kind, workflow=_workflow_json(tmp_path), frame_count=2)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert reports == [{AssetState.SAVED if passes else AssetState.PARKED_APPROVAL: 1}]
        frames = 2 if kind is AssetKind.SEQUENCE else 1
        assert comfy._n == frames  # judged from disk, never generated again
        assert len(read_all_records(store)[0].output_paths) == frames
        assert 30.0 in slept
    finally:
        await store.close()


async def test_judge_still_down_ends_each_pass_early_and_obeys_a_stop(tmp_path, monkeypatch):
    """M9: with Claude still down, hundreds of rows must not each sit through
    the judge's own retries while the GPU box bills."""
    async def rejudge_calls(name: str, delays: tuple[float, ...]) -> int:
        monkeypatch.setattr(runner_module, "_REJUDGE_DELAYS_S", delays)
        judge = FakeJudge()
        for _ in range(100):
            judge.queue_unavailable()
        runner, store = _make_runner(_ScriptedComfy(_saves_all), judge, tmp_path / name)
        wf = _workflow_json(tmp_path)
        if delays[0]:
            asyncio.get_running_loop().call_later(0.5, runner.request_stop)
        try:
            await asyncio.wait_for(runner.run([Asset(id=f"a{i}", workflow=wf) for i in range(8)]), timeout=10.0)
            assert await store.summary() == {AssetState.JUDGE_UNAVAILABLE: 8}
        finally:
            await store.close()
        rejudged = [asset_id for asset_id, _ in judge.calls[8:]]
        assert len(set(rejudged)) == len(rejudged)  # untried rows go first
        return len(rejudged)

    assert await rejudge_calls("down.db", (0.0, 0.0)) == 6  # 3 misses, twice
    assert await rejudge_calls("stopped.db", (60.0,)) == 0


@pytest.mark.parametrize("kind", list(AssetKind))
@pytest.mark.parametrize("verdicts_before", [0, 1])  # 1: down again when a repaired image is judged
async def test_an_asset_the_judge_missed_counts_as_done_once(tmp_path, monkeypatch, kind, verdicts_before):
    """A sequence that ended JUDGE_UNAVAILABLE never counted as progress."""
    monkeypatch.setattr(runner_module, "_REJUDGE_DELAYS_S", (0.0,))
    judge = FakeJudge()
    if verdicts_before:
        judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    judge.queue_unavailable()
    runner, store = _make_runner(_ScriptedComfy(_saves_all), judge, tmp_path / "s.db", concurrency=1)
    done_when_rejudged: list[int] = []
    rejudge = runner._rejudge

    async def spy(rec) -> None:
        done_when_rejudged.append(runner._done_count)
        await rejudge(rec)

    runner._rejudge = spy
    try:
        asset = Asset(id="a0", kind=kind, workflow=_workflow_json(tmp_path), frame_count=1)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert await store.summary() == {AssetState.SAVED: 1}
        assert done_when_rejudged == [1]
        assert runner._done_count == 1  # and the re-judge doesn't count it again
    finally:
        await store.close()


async def _leave_unjudged(store: SQLiteStore, asset: Asset, output_paths: list[str]) -> None:
    """A row an earlier run left JUDGE_UNAVAILABLE."""
    await store.load_batch([asset])
    await store.claim_next()
    await store.transition(asset.id, AssetState.JUDGE_UNAVAILABLE, output_paths=output_paths)


async def test_rows_with_missing_files_do_not_use_up_the_rejudge_passes(tmp_path, monkeypatch):
    """Missing files counted as an unanswered judge, so nine old rows ended
    every pass and the one good image was never judged."""
    monkeypatch.setattr(runner_module, "_REJUDGE_DELAYS_S", (0.0,))
    wf = _workflow_json(tmp_path)
    judge = FakeJudge()
    runner, store = _make_runner(_ScriptedComfy(_saves_all), judge, tmp_path / "s.db", concurrency=1)
    runner.config.comfy_output_dir = tmp_path
    (tmp_path / "good.png").write_bytes(b"png")
    try:
        for i in range(4):
            await _leave_unjudged(store, Asset(id=f"a{i}", workflow=wf), [f"gone{i}.png"])
        await _leave_unjudged(store, Asset(id="z", workflow=wf), ["good.png"])
        await asyncio.wait_for(runner.run(), timeout=10.0)
        assert await store.summary() == {AssetState.SKIPPED_REVIEW: 4, AssetState.SAVED: 1}
        assert [asset_id for asset_id, _ in judge.calls] == ["z"]
    finally:
        await store.close()


class _FakeChecker:
    """`calls` holds each method called and whether that was on the event loop's thread,
    where a long sequence would stop the heartbeat for minutes."""

    def __init__(self, consistent: bool, pairs_match: bool = True) -> None:
        self.consistent, self.pairs_match = consistent, pairs_match
        self.calls: list[tuple[str, bool]] = []

    def _record(self, name: str) -> None:
        self.calls.append((name, threading.current_thread() is threading.main_thread()))

    def check_sequence(self, _paths: list[Path]) -> SimpleNamespace:
        self._record("check_sequence")
        drift = SimpleNamespace(tripped=not self.consistent, value=0.0)
        return SimpleNamespace(pairs=[], brightness_drift=drift, color_drift=drift)

    def check_pair(self, *_paths: Path, index_a: int, index_b: int) -> SimpleNamespace:
        self._record("check_pair")
        return SimpleNamespace(passed=self.pairs_match, tripped_signals=["colour"])


async def test_consistency_is_checked_off_the_event_loop(tmp_path):
    runner, store = _make_runner(_ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db")
    runner.frame_consistency = checker = _FakeChecker(consistent=False)  # so the last frame is made again
    try:
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=2)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert await store.summary() == {AssetState.SAVED: 1}
        assert checker.calls == [("check_sequence", False), ("check_pair", False)]
    finally:
        await store.close()


@pytest.mark.parametrize(("consistent", "state"), [(True, AssetState.SAVED), (False, AssetState.PARKED_APPROVAL)])
async def test_rejudged_sequence_still_has_to_be_consistent(tmp_path, monkeypatch, consistent, state):
    monkeypatch.setattr(runner_module, "_REJUDGE_DELAYS_S", (0.0,))
    runner, store = _make_runner(_ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db")
    runner.frame_consistency = checker = _FakeChecker(consistent)
    try:
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=2)
        await _leave_unjudged(store, asset, ["0.png", "1.png"])
        await asyncio.wait_for(runner.run(), timeout=10.0)
        assert await store.summary() == {state: 1}
        assert checker.calls == [("check_sequence", False)]
        error = read_all_records(store)[0].last_error  # it was "failed: unspecified check"
        assert consistent or error.exception_message == "every frame passed, but the frames don't match each other"
    finally:
        await store.close()


async def test_a_repaired_frame_that_never_matches_its_neighbours_says_so_and_keeps_its_fix(tmp_path):
    """The row blamed the check the frame had failed before its repair."""
    judge = FakeJudge()
    judge.queue_pass()  # frame 0
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="adjust_steps", delta=5))  # frame 1
    comfy = _ScriptedComfy(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    runner.frame_consistency = _FakeChecker(consistent=True, pairs_match=False)
    try:
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=2)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        rec = read_all_records(store)[0]
        assert (rec.state, rec.last_verdict) == (AssetState.PARKED_APPROVAL, None)
        assert rec.last_error.exception_message == "frame 1 still doesn't match the frames next to it after its last retry"
        steps = [_sampler(g)["steps"] for g in comfy.graphs]
        assert len(steps) > 3 and set(steps[2:]) == {25}
        await store.accept("s0")
    finally:
        await store.close()


async def test_a_stop_during_the_last_check_keeps_a_finished_sequence(tmp_path):
    """It went back to retry_wait, and every good frame was made again."""
    runner, store = _make_runner(_ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db", concurrency=1)
    checker = _FakeChecker(consistent=True)
    loop = asyncio.get_running_loop()
    done = checker.check_sequence

    def stop_meanwhile(paths: list[Path]) -> SimpleNamespace:
        loop.call_soon_threadsafe(runner.request_stop)
        return done(paths)

    checker.check_sequence = stop_meanwhile
    runner.frame_consistency = checker
    try:
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=2)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert await store.summary() == {AssetState.SAVED: 1}
    finally:
        await store.close()


async def test_sequence_with_frames_missing_from_its_row_is_never_saved(tmp_path, monkeypatch):
    """Rows from before every frame was kept hold one path."""
    monkeypatch.setattr(runner_module, "_REJUDGE_DELAYS_S", (0.0,))
    judge = FakeJudge()
    runner, store = _make_runner(_ScriptedComfy(_saves_all), judge, tmp_path / "s.db")
    try:
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=3)
        await _leave_unjudged(store, asset, ["0.png"])
        await asyncio.wait_for(runner.run(), timeout=10.0)
        assert await store.summary() == {AssetState.JUDGE_UNAVAILABLE: 1}
        assert judge.calls == []
    finally:
        await store.close()


async def test_rejudge_runs_in_parallel_and_every_row_counts_as_progress(tmp_path, monkeypatch):
    """Judging one row at a time kept the box waiting, and more than 15 min of
    it sent a false "Batch appears stalled" alert."""
    monkeypatch.setattr(runner_module, "_REJUDGE_DELAYS_S", (0.0,))
    now, in_flight, peak, quiet = [0.0], 0, 0, 0.0

    class _SlowJudge(FakeJudge):
        async def judge(self, asset: Asset, image_paths: list[Path]):
            nonlocal in_flight, peak, quiet
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            now[0] += 300.0
            quiet = max(quiet, now[0] - runner._last_progress_at)
            in_flight -= 1
            return await super().judge(asset, image_paths)

    wf = _workflow_json(tmp_path)
    runner, store = _make_runner(_ScriptedComfy(_saves_all), _SlowJudge(), tmp_path / "s.db", concurrency=3)
    runner._clock = lambda: now[0]
    try:
        for i in range(9):
            await _leave_unjudged(store, Asset(id=f"a{i}", workflow=wf), [f"{i}.png"])
        await asyncio.wait_for(runner.run(), timeout=10.0)
        assert await store.summary() == {AssetState.SAVED: 9}
        assert peak == 3
        assert quiet <= runner.config.stall_alert_s
    finally:
        await store.close()


# -------------------------------------------------------------- kill and resume


async def test_kill_and_resume_every_asset_reaches_one_terminal_state(tmp_path):
    """Simulates a `kill -9`: two rows are left CLAIMED/SUBMITTED (mid-flight,
    with no way for a fresh process to know what happened to them) by talking
    to the store directly, bypassing the runner. A brand new BatchRunner is
    then built against the same DB file and must reconcile + finish every
    asset, with no asset left non-terminal and no duplicate prompt_id (the
    latter is additionally enforced structurally by a UNIQUE constraint)."""
    wf = _workflow_json(tmp_path)
    assets = [Asset(id=f"a{i}", workflow=wf) for i in range(6)]
    db_path = tmp_path / "s.db"

    store1 = SQLiteStore(db_path)
    await store1.load_batch(assets)

    def job_key_fn(asset: Asset, attempt: int) -> str:
        return f"{asset.id}_a{attempt}"

    claimed = await store1.claim_next(job_key_fn=job_key_fn)  # left CLAIMED
    submitted_rec = await store1.claim_next(job_key_fn=job_key_fn)
    await store1.record_submission(submitted_rec.asset.id, "prompt-that-never-happened")  # left SUBMITTED
    assert claimed is not None and submitted_rec is not None
    await store1.close()  # simulated crash: nothing else flushed

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.NONE))
    runner, store2 = _make_runner(comfy, FakeJudge(), db_path, concurrency=3)
    try:
        await asyncio.wait_for(runner.run(), timeout=30.0)  # no `assets` -- DB already has them

        summary = await _summary_counts(store2)
        assert sum(summary.values()) == 6
        assert all(state.is_terminal for state in summary)
        assert summary.get(AssetState.SAVED) == 6

        rows = store2._conn.execute(
            "SELECT comfy_prompt_id, COUNT(*) c FROM assets WHERE comfy_prompt_id IS NOT NULL "
            "GROUP BY comfy_prompt_id HAVING c > 1"
        ).fetchall()
        assert rows == []
    finally:
        await store2.close()
        await _teardown_comfy(fc, comfy)


# ------------------------------------------------------------------ breaker


class _ScriptedComfy:
    """Minimal in-process ComfyPort stub. Unlike FakeComfy, outcomes are
    decided per-submission from the graph's own content, which is what lets
    this one test make one workflow fail every time while a different
    workflow succeeds every time -- something FakeComfy's single global
    fault setting cannot express."""

    def __init__(self, decide: Callable[[str, dict[str, Any]], JobOutcome]) -> None:
        self._decide = decide
        self._n = 0
        self.graphs: list[dict[str, Any]] = []
        self._pending: dict[str, dict[str, Any]] = {}

    async def submit(self, graph: dict[str, Any], job_key: str, front: bool = False) -> str:
        self._n += 1
        prompt_id = f"p{self._n}"
        self.graphs.append(graph)
        self._pending[prompt_id] = graph
        return prompt_id

    async def events(self):
        return
        yield {}  # pragma: no cover - never iterated by BatchRunner directly

    async def await_outcome(self, prompt_id: str, timeout: float) -> JobOutcome:
        graph = self._pending.pop(prompt_id, {})
        return self._decide(prompt_id, graph)

    async def history(self, prompt_id: str):
        return None

    async def is_responding(self) -> bool:
        return True

    async def free(self, unload_models: bool = True, free_memory: bool = True) -> None:
        return None

    async def interrupt(self, prompt_id: str | None = None) -> None:
        return None


async def test_sequence_frame_that_times_out_once_is_stopped_retried_and_saved(tmp_path):
    """M3: the sequence path let the wait timeout escape, which parked the
    whole sequence. It now retries the frame, after stopping the stale job."""
    interrupted: list[str | None] = []

    class _FrameTwoTimesOut(_ScriptedComfy):
        async def await_outcome(self, prompt_id: str, timeout: float) -> JobOutcome:
            if prompt_id == "p2":
                raise asyncio.TimeoutError
            return await super().await_outcome(prompt_id, timeout)

        async def interrupt(self, prompt_id: str | None = None) -> None:
            interrupted.append(prompt_id)

    comfy = _FrameTwoTimesOut(lambda pid, _g: JobOutcome(prompt_id=pid, succeeded=True, output_paths=[f"{pid}.png"]))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1)
    _skip_backoff(runner)
    asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=3)
    try:
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert read_all_records(store)[0].state is AssetState.SAVED
        assert interrupted == ["p2"]
    finally:
        await store.close()


def _skip_backoff(runner: BatchRunner) -> list[float]:
    """Record every sleep and skip it, except the supervisor's hour-long tick."""
    slept: list[float] = []

    async def fast_sleep(delay: float) -> None:
        slept.append(delay)
        await asyncio.sleep(0 if delay < 3600 else delay)

    runner._sleep = fast_sleep
    return slept


def _oom(prompt_id: str) -> JobOutcome:
    return JobOutcome(prompt_id=prompt_id, succeeded=False, error=ExecutionError(
        prompt_id=prompt_id, exception_type="torch.cuda.OutOfMemoryError", exception_message="CUDA out of memory"))


async def test_frame_oom_waits_the_policy_delay_and_keeps_the_qc_repair_budget(tmp_path):
    """M4: an OOM frame was resubmitted at once, and that retry also used up
    one of the frame's 2 QC regenerations."""
    comfy = _ScriptedComfy(
        lambda pid, _g: _oom(pid) if pid == "p1" else JobOutcome(prompt_id=pid, succeeded=True, output_paths=[pid]))
    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    judge.queue_fail(name="matches_brief", fix=FixProposal(action="reseed"))
    judge.queue_pass()
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    slept = _skip_backoff(runner)
    asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=1)
    try:
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert read_all_records(store)[0].state is AssetState.SAVED
        assert comfy._n == 4  # OOM, its retry, then both QC regenerations
        assert [d for d in slept if 8.0 <= d <= 12.0]  # the policy's 10 s, +/-20%
    finally:
        await store.close()


async def test_stop_during_a_frame_retry_delay_hands_the_claim_back_at_once(tmp_path):
    """M4: the ~10 s wait before a frame retry must not hold up a shutdown."""
    comfy = _ScriptedComfy(lambda pid, _g: _oom(pid))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1)
    asyncio.get_running_loop().call_later(0.3, runner.request_stop)
    asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=1)
    try:
        assert await asyncio.wait_for(runner.run([asset]), timeout=5.0) is False
        assert read_all_records(store)[0].state is AssetState.RETRY_WAIT
        assert comfy._n == 1
    finally:
        await store.close()


# -------------------------------------------------------------- GPU seconds


def _logged_gpu_seconds(store: SQLiteStore) -> list[float | None]:
    rows = store._conn.execute("SELECT duration FROM run_log WHERE state='submitted' ORDER BY log_id")
    return [r["duration"] for r in rows]


async def test_queued_jobs_count_their_execution_time_not_their_wait(tmp_path):
    """H14: 4 workers wait in ComfyUI's one queue. Counting submit-to-result
    counted every wait too, and sequence frames were not counted at all."""
    wf = _workflow_json(tmp_path)
    assets = [Asset(id=f"a{i}", workflow=wf, seed=i) for i in range(6)]
    assets.append(Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=wf, frame_count=3))
    fc, comfy = await _make_comfy_pair(FakeComfyState(step_delay=0.03))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=4)
    try:
        assert await asyncio.wait_for(runner.run(assets), timeout=30.0)
        executed = [
            (m[-1][1]["timestamp"] - m[0][1]["timestamp"]) / 1000
            for m in (entry["status"]["messages"] for entry in fc._history.values())
        ]
        assert len(executed) == 9
        assert runner._gpu_seconds == pytest.approx(sum(executed))
        assert sorted(_logged_gpu_seconds(store)) == pytest.approx(sorted(executed))
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


async def test_a_lost_jobs_wait_does_not_count_measured_jobs_twice(tmp_path):
    """Queued 60 s behind a measured 50 s job, then lost in a restart."""
    now = 0.0

    class _LosesP2(_ScriptedComfy):
        async def await_outcome(self, prompt_id: str, timeout: float) -> JobOutcome:
            nonlocal now
            if prompt_id == "p1":
                now = 50.0
                return JobOutcome(prompt_id=prompt_id, succeeded=True, output_paths=["x.png"], gpu_seconds=50.0)
            while now < 50.0 or not runner._gpu_seconds:
                await asyncio.sleep(0)
            now = 60.0
            return JobOutcome(prompt_id=prompt_id, succeeded=False)

    runner, store = _make_runner(_LosesP2(_saves_all), FakeJudge(), tmp_path / "s.db")
    runner._clock = lambda: now
    try:
        await store.load_batch([Asset(id="a0", workflow="w.json"), Asset(id="a1", workflow="w.json")])
        claims = [await store.claim_next(), await store.claim_next()]
        await asyncio.wait_for(
            asyncio.gather(runner._await_outcome(claims[1], "p2"), runner._await_outcome(claims[0], "p1")), timeout=10.0
        )
        assert runner._gpu_seconds == 60.0
    finally:
        await store.close()


@pytest.mark.parametrize("kind", [AssetKind.SINGLE, AssetKind.SEQUENCE])
async def test_failed_jobs_count_as_gpu_time_and_can_trip_the_budget(tmp_path, kind):
    def out_of_memory_after_40s(prompt_id: str, _graph: dict[str, Any]) -> JobOutcome:
        outcome = _oom(prompt_id)
        outcome.gpu_seconds = 40.0
        return outcome

    comfy = _ScriptedComfy(out_of_memory_after_40s)
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1)
    runner.config.budget = BudgetLimits(max_gpu_seconds=40.0)
    _skip_backoff(runner)
    asset = Asset(id="x", kind=kind, workflow=_workflow_json(tmp_path), frame_count=1)
    try:
        assert await asyncio.wait_for(runner.run([asset]), timeout=10.0) is False
        assert comfy._n == 1  # stopped before the retry
        assert _logged_gpu_seconds(store) == [40.0]
    finally:
        await store.close()


async def test_jobs_with_no_measured_time_count_the_wall_time_they_waited_once(tmp_path):
    """4 workers time out together on a hung ComfyUI: the budget must move, by
    the 100 s that passed and not by 400. The planner gets no made-up sample."""
    runner, store = _make_runner(_ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db")
    now = 100.0
    runner._clock = lambda: now
    try:
        await store.load_batch([Asset(id="a0", workflow="w.json")])
        rec = await store.claim_next()
        await store.record_submission("a0", "p")
        for _ in range(4):
            await runner._count_gpu_time(rec, "p", None, since=(0.0, 0.0))
        assert runner._gpu_seconds == 100.0
        now = 150.0
        await runner._count_gpu_time(rec, "p", None, since=(120.0, 0.0))
        assert runner._gpu_seconds == 130.0
        for start, now in ((150.0, 250.0), (240.0, 340.0), (330.0, 430.0)):  # each overlaps the last by 10 s
            await runner._count_gpu_time(rec, "p", None, since=(start, 0.0))
        assert runner._gpu_seconds == 130.0 + 280.0
        assert _logged_gpu_seconds(store) == [None]
    finally:
        await store.close()


def _saves_all(prompt_id: str, _graph: dict[str, Any]) -> JobOutcome:
    return JobOutcome(prompt_id=prompt_id, succeeded=True, output_paths=[f"{prompt_id}.png"])


def _sampler(graph: dict[str, Any]) -> dict[str, Any]:
    return graph["1"]["inputs"]


async def test_failed_frame_is_regenerated_with_its_fix_and_a_new_repeatable_seed(tmp_path):
    """H12: a failed frame was resubmitted with the same seed, graph and no
    fix, so ComfyUI returned the image that had just failed."""
    async def run_once(name: str) -> list[dict[str, Any]]:
        judge = FakeJudge()
        judge.queue_pass()  # frame 0
        judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="adjust_steps", delta=5))  # frame 1
        judge.queue_fail(name="matches_brief", fix=FixProposal(action="none"))  # its first repair
        comfy = _ScriptedComfy(_saves_all)
        runner, store = _make_runner(comfy, judge, tmp_path / name, concurrency=1)
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), seed=7, frame_count=2)
        try:
            await asyncio.wait_for(runner.run([asset]), timeout=10.0)
            assert read_all_records(store)[0].state is AssetState.SAVED
        finally:
            await store.close()
        return [_sampler(g) for g in comfy.graphs]

    first = await run_once("a.db")
    assert [g["seed"] for g in first[:2]] == [7, 8]
    assert len({g["seed"] for g in first}) == 4  # both repairs got a new seed, "none" fix included
    assert [g["steps"] for g in first] == [20, 20, 25, 20]
    assert await run_once("b.db") == first


def test_a_steps_fix_goes_to_the_sampler_that_makes_the_image():
    """A leftover KSampler listed first took it, so the same job was sent again."""
    graph = {"old": {"class_type": "KSampler", "inputs": {"steps": 20}},
             "s": {"class_type": "KSampler", "inputs": {"steps": 20}},
             "out": {"class_type": "SaveImage", "inputs": {"images": ["s", 0]}}}
    fix = FixProposal(action="adjust_steps", delta=5)
    patched = _apply_qc_fix(graph, fix, asset=Asset(id="a", workflow="w"), seed=None)
    assert (patched["old"]["inputs"]["steps"], patched["s"]["inputs"]["steps"]) == (20, 25)


async def test_a_fix_that_changes_nothing_reseeds_instead_of_remaking_the_image(tmp_path):
    """H12, single images: the same steps fix twice, or a slot with no node,
    left the graph exactly as the one just rejected."""
    judge = FakeJudge()
    judge.queue_fail(name="c1", fix=FixProposal(action="adjust_steps", delta=5))
    judge.queue_fail(name="c2", fix=FixProposal(action="adjust_steps", delta=5))
    judge.queue_fail(name="c3", fix=FixProposal(action="rewrite_slot", slot="unmapped", text="soft light"))
    comfy = _ScriptedComfy(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run([Asset(id="a0", workflow=_workflow_json(tmp_path), seed=7)]), timeout=10.0)
        sent = [(g["seed"], g["steps"]) for g in map(_sampler, comfy.graphs)]
        assert sent[:2] == [(7, 20), (7, 25)]  # a fix that does something keeps the composition
        assert len(set(sent)) == 4
    finally:
        await store.close()


@pytest.mark.parametrize(
    ("deltas", "fails"),
    [
        ([("adjust_steps", 5), ("adjust_steps", 5)], "p3"),  # the reseeded job then fails to execute
        ([("adjust_steps", 5), ("adjust_strength", -0.2), ("adjust_steps", 5)], None),  # round 3 == round 1
    ],
)
async def test_no_graph_is_ever_sent_twice_after_a_rejection(tmp_path, deltas, fails):
    judge = FakeJudge()
    for n, (action, delta) in enumerate(deltas):
        judge.queue_fail(name=f"check{n}", fix=FixProposal(action=action, delta=delta))
    comfy = _ScriptedComfy(lambda pid, g: _oom(pid) if pid == fails else _saves_all(pid, g))
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    runner.retry_policy.next_action = lambda *_a, **_k: RetryDecision(True, 0.0)  # skip the 10 s backoff
    try:
        await asyncio.wait_for(runner.run([Asset(id="a0", workflow=_workflow_json(tmp_path), seed=7)]), timeout=10.0)
        assert read_all_records(store)[0].state is AssetState.SAVED
        sent = [tuple(sorted(_sampler(g).items())) for g in comfy.graphs]
        assert len(sent) == len(set(sent)) == 4
        assert _sampler(comfy.graphs[-1])["steps"] == 25  # the last fix still applies
    finally:
        await store.close()


async def test_a_flux_workflow_gets_a_new_seed_after_a_rejection(tmp_path):
    """H12: it has no KSampler, so every retry was the same paid job again."""
    wf = tmp_path / "flux.json"
    wf.write_text(json.dumps({
        "1": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
        "2": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["1", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
    }))
    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    comfy = _ScriptedComfy(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run([Asset(id="a0", workflow=str(wf), seed=7)]), timeout=10.0)
        first, second = (g["1"]["inputs"]["noise_seed"] for g in comfy.graphs)
        assert first == 7 != second
    finally:
        await store.close()


def _no_seed_workflow(tmp_path: Path) -> str:
    """A custom sampler, a RandomNoise it doesn't use, and a mapped text slot."""
    wf = tmp_path / "noseed.json"
    wf.write_text(json.dumps({
        "1": {"class_type": "SomeCustomSampler", "inputs": {"seed": 1}},
        "2": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a chair"}},
    }))
    return str(wf)


@pytest.mark.parametrize("kind", list(AssetKind))
async def test_a_retry_that_cannot_change_the_image_is_not_paid_for(tmp_path, kind):
    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    comfy = _ScriptedComfy(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        asset = Asset(id="a0", kind=kind, workflow=_no_seed_workflow(tmp_path), frame_count=1)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        rec = read_all_records(store)[0]
        assert (rec.state, comfy._n, runner._done_count) == (AssetState.PARKED_APPROVAL, 1, 1)
        assert "no seed the controller can change" in rec.last_error.exception_message
        assert rec.last_verdict.failed_checks == ["anatomy_correct"]
        await store.accept("a0")  # a person can still keep the image
        assert len(read_all_records(store)[0].output_paths) == 1
    finally:
        await store.close()


async def test_a_fix_that_changes_the_graph_is_still_tried_without_a_seed(tmp_path):
    judge = FakeJudge()
    for name in ("check0", "check1"):  # the second time the same fix changes nothing
        judge.queue_fail(name=name, fix=FixProposal(action="rewrite_slot", slot="colour", text="red"))
    comfy = _ScriptedComfy(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        asset = Asset(id="a0", workflow=_no_seed_workflow(tmp_path), inputs={"slot_nodes": {"colour": "5"}})
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert [g["5"]["inputs"]["text"] for g in comfy.graphs] == ["a chair", "a chair, red"]
        assert read_all_records(store)[0].state is AssetState.PARKED_APPROVAL
    finally:
        await store.close()


async def test_a_rejected_image_found_after_a_crash_is_parked_without_a_seed(tmp_path):
    class _Remembers(_ScriptedComfy):
        async def history(self, prompt_id: str):
            return {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "x.png"}]}}}

    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    comfy = _Remembers(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        await store.load_batch([Asset(id="a0", workflow=_no_seed_workflow(tmp_path))])
        await store.claim_next(job_key_fn=runner._job_key_fn)
        await store.record_submission("a0", "before-the-crash")
        await asyncio.wait_for(runner.run(), timeout=10.0)
        rec = read_all_records(store)[0]
        assert (rec.state, comfy._n, rec.output_paths) == (AssetState.PARKED_APPROVAL, 0, ["x.png"])
    finally:
        await store.close()


async def test_requeued_asset_carries_on_from_its_last_fix(tmp_path):
    """H12, single images: a stop during a repair forgot the fix, so the next
    claim remade the image already rejected."""
    class _StopsOnRepair(_ScriptedComfy):
        async def await_outcome(self, prompt_id: str, timeout: float) -> JobOutcome:
            if prompt_id == "p2":
                runner.request_stop()
                await asyncio.sleep(timeout)
            return await super().await_outcome(prompt_id, timeout)

    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="adjust_steps", delta=5))
    comfy = _StopsOnRepair(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        asset = Asset(id="a0", workflow=_workflow_json(tmp_path), seed=7)
        assert await asyncio.wait_for(runner.run([asset]), timeout=10.0) is False
        assert await asyncio.wait_for(runner.run(), timeout=10.0) is True
        assert [_sampler(g)["steps"] for g in comfy.graphs] == [20, 25, 25]
        assert read_all_records(store)[0].state is AssetState.SAVED
    finally:
        await store.close()


@pytest.mark.parametrize("image_found", [False, True])
@pytest.mark.parametrize("edited", [True, False])
async def test_manifest_edited_after_a_crash_applies_to_the_crashed_row(tmp_path, image_found, edited):
    """The manifest was loaded before the crashed row was handed back, so the
    edit was set aside and the image made from the old inputs."""
    class _Remembers(_ScriptedComfy):
        async def history(self, prompt_id: str):
            if image_found:
                return {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "x.png"}]}}}
            return None

    judge = FakeJudge()
    for _ in range(1 + image_found):
        judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    comfy = _Remembers(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    wf = _workflow_json(tmp_path)
    try:
        await store.load_batch([Asset(id="a0", workflow=wf, seed=1)])
        await store.claim_next(job_key_fn=runner._job_key_fn)
        await store.record_submission("a0", "before-the-crash")
        seed = 2 if edited else 1
        await asyncio.wait_for(runner.run([Asset(id="a0", workflow=wf, seed=seed)]), timeout=10.0)
        rec = read_all_records(store)[0]
        assert rec.asset.seed == seed
        if image_found and not edited:  # the found image counts: same check twice
            assert (rec.state, comfy._n) == (AssetState.PARKED_APPROVAL, 1)
            assert _sampler(comfy.graphs[0])["seed"] != 1
        else:  # a rejection of the old inputs' image says nothing about the new ones
            assert (rec.state, comfy._n) == (AssetState.SAVED, 2)
            assert _sampler(comfy.graphs[0])["seed"] == seed
    finally:
        await store.close()


@pytest.mark.parametrize("found", ["nothing", "a failed job", "a store error"])
async def test_a_crash_keeps_the_fix_the_asset_was_waiting_with(tmp_path, found):
    class _Remembers(_ScriptedComfy):
        async def history(self, prompt_id: str):
            return {"status": {"status_str": "error"}, "outputs": {}} if found == "a failed job" else None

    runner, store = _make_runner(_Remembers(_saves_all), FakeJudge(), tmp_path / "s.db")
    verdict = QCVerdict(checks=[CheckResult(name="anatomy_correct", evidence="six fingers", passed=False)],
                        fix=FixProposal(action="adjust_steps", delta=5))
    try:
        await store.load_batch([Asset(id="a0", workflow=_workflow_json(tmp_path))])
        await store.claim_next(job_key_fn=runner._job_key_fn)
        await store.transition("a0", AssetState.RETRY_WAIT, retry_after_s=0.0, verdict=verdict)
        await store.claim_next(job_key_fn=runner._job_key_fn)
        await store.record_submission("a0", "killed-here")
        if found == "a store error":
            async def broken(_rec) -> None:
                raise RuntimeError("boom")

            runner._reconcile_one = broken
        await runner._reconcile_startup()
        rec = read_all_records(store)[0]
        assert (rec.state, rec.last_verdict) == (AssetState.RETRY_WAIT, verdict)
    finally:
        await store.close()


@pytest.mark.parametrize("killed_in", ["submit", "generation", "download"])
async def test_a_crash_during_a_repair_never_judges_the_rejected_image_again(tmp_path, killed_in):
    """The row still pointed at round 0, whose image is on disk: recovery
    judged it again and could save it."""
    class Killed(BaseException):  # nothing in the runner may catch it
        pass

    class _KilledInRound1(_ScriptedComfy):
        async def submit(self, graph: dict[str, Any], job_key: str, front: bool = False) -> str:
            if self._n and killed_in == "submit":
                raise Killed
            prompt_id = await super().submit(graph, job_key)
            if not (prompt_id == "p2" and killed_in == "generation"):
                Image.new("RGB", (8, 8)).save(tmp_path / f"{job_key}_00001_.png")
            return prompt_id

        async def await_outcome(self, prompt_id: str, timeout: float) -> JobOutcome:
            if prompt_id == "p2":
                raise Killed
            return await super().await_outcome(prompt_id, timeout)

    judge = FakeJudge()  # rejects the first image, and would pass it if asked again
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    runner, store = _make_runner(_KilledInRound1(_saves_all), judge, tmp_path / "s.db", concurrency=1)
    await store.load_batch([Asset(id="a0", workflow=_workflow_json(tmp_path), seed=7)])
    claim = await store.claim_next(job_key_fn=runner._job_key_fn)
    with pytest.raises(Killed):
        await runner._process_single(claim)
    await store.close()

    runner, store = _make_runner(_ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db", concurrency=1)
    runner.config.comfy_output_dir = tmp_path
    try:
        await runner._reconcile_startup()
        rec = read_all_records(store)[0]
        if killed_in == "download":  # round 1's image is there, so nothing is generated again
            assert rec.state is AssetState.SAVED
            assert [Path(p).name for p in rec.output_paths] == [f"{claim.job_key}_qc1_00001_.png"]
        else:
            assert rec.state is AssetState.RETRY_WAIT
            assert rec.last_verdict.failed_checks == ["anatomy_correct"]
    finally:
        await store.close()


@pytest.mark.parametrize(("action", "state"), [("none", AssetState.PARKED_APPROVAL), ("reseed", AssetState.SAVED)])
async def test_reconciled_image_that_fails_qc_is_parked_or_fixed_never_remade(tmp_path, action, state):
    """H12, single images: a crash-recovered image that failed QC was requeued
    with no fix, i.e. generated again exactly as it was."""
    class _Remembers(_ScriptedComfy):
        async def history(self, prompt_id: str):
            return {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "x.png"}]}}}

    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action=action))
    comfy = _Remembers(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        await store.load_batch([Asset(id="a0", workflow=_workflow_json(tmp_path), seed=7)])
        await store.claim_next(job_key_fn=runner._job_key_fn)
        await store.record_submission("a0", "before-the-crash")
        await asyncio.wait_for(runner.run(), timeout=10.0)
        assert read_all_records(store)[0].state is state
        assert all(_sampler(g)["seed"] != 7 for g in comfy.graphs)
    finally:
        await store.close()


async def test_breaker_opens_on_one_partition_other_partitions_keep_running(tmp_path):
    wf_a = _workflow_json(tmp_path, "wfA.json", tag="wfA")
    wf_b = _workflow_json(tmp_path, "wfB.json", tag="wfB")

    def decide(prompt_id: str, graph: dict[str, Any]) -> JobOutcome:
        if graph.get("__test_workflow_tag__") == "wfA":
            return JobOutcome(
                prompt_id=prompt_id,
                succeeded=False,
                error=ExecutionError(
                    prompt_id=prompt_id,
                    exception_type="FileNotFoundError",
                    exception_message="No such file or directory: input.png",
                ),
            )
        return JobOutcome(prompt_id=prompt_id, succeeded=True, output_paths=[f"{prompt_id}.png"])

    comfy = _ScriptedComfy(decide)

    # 6 assets on the failing partition (enough to trip the threshold-5
    # breaker and leave one stuck waiting on it), 3 on a healthy partition.
    assets = [Asset(id=f"a{i}", workflow=wf_a) for i in range(6)] + [
        Asset(id=f"b{i}", workflow=wf_b) for i in range(3)
    ]

    breaker = CircuitBreaker(now=time.monotonic, failure_threshold=5, cooldown_s=1.0)
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=3, breaker=breaker)
    try:
        await asyncio.wait_for(runner.run(assets), timeout=15.0)

        records = {r.asset.id: r for r in read_all_records(store)}
        b_states = [records[f"b{i}"].state for i in range(3)]
        assert b_states == [AssetState.SAVED] * 3  # other partition unaffected

        a_states = [records[f"a{i}"].state for i in range(6)]
        assert a_states.count(AssetState.PERMANENT_ERROR) == 6  # every one eventually resolves terminal
    finally:
        await store.close()


@pytest.mark.parametrize("kind", list(AssetKind))
async def test_stop_during_a_breaker_wait_hands_the_claim_back_and_still_reports(tmp_path, kind):
    """H13: the breaker wait raised CancelledError on a stop, which killed the
    other workers and skipped the morning report."""
    wf = _workflow_json(tmp_path)
    breaker = CircuitBreaker(now=time.monotonic, failure_threshold=1)
    breaker.record_failure(wf, ErrorClass.PERMANENT)
    runner, store = _make_runner(_ScriptedComfy(lambda *_: None), FakeJudge(), tmp_path / "s.db", breaker=breaker)
    reports: list[dict[AssetState, int]] = []

    async def morning_report(summary, _records) -> None:
        reports.append(summary)

    runner.notifier.morning_report = morning_report
    asyncio.get_running_loop().call_later(0.2, runner.request_stop)
    try:
        asset = Asset(id="a0", kind=kind, workflow=wf, frame_count=2)
        assert await asyncio.wait_for(runner.run([asset]), timeout=10.0) is False
        assert reports == [{AssetState.RETRY_WAIT: 1}]
    finally:
        await store.close()


async def test_a_breaker_wait_keeps_the_heartbeat_fresh(tmp_path):
    """Every worker waiting on one broken workflow got the box torn down."""
    heartbeat = tmp_path / "heartbeat"
    runner, store = _make_runner(
        _ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db", heartbeat_file=heartbeat, heartbeat_interval_s=0.0
    )
    answers = iter([False, True])
    runner.breaker.allow = lambda _workflow: next(answers)
    runner._sleep = lambda _s: asyncio.sleep(0)
    try:
        await store.load_batch([Asset(id="a0", workflow="w.json")])
        assert await runner._await_breaker(await store.claim_next())
        assert heartbeat.exists()
    finally:
        await store.close()


async def test_a_test_job_that_dies_unexpectedly_does_not_block_its_workflow(tmp_path):
    """Nothing told the breaker, so the other assets waited for the test job's
    result for ever, with a fresh heartbeat."""
    wf = _workflow_json(tmp_path)
    breaker = CircuitBreaker(now=time.monotonic, failure_threshold=1, cooldown_s=0.0)
    breaker.record_failure(wf, ErrorClass.TEMPORARY)
    runner, store = _make_runner(_ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db", breaker=breaker)
    runner._sleep = lambda _s: asyncio.sleep(0)
    record_submission, calls = store.record_submission, 0

    async def locked_once(*args: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.OperationalError("database is locked")
        await record_submission(*args)

    store.record_submission = locked_once
    try:
        assets = [Asset(id=f"a{i}", workflow=wf) for i in range(4)]
        assert await asyncio.wait_for(runner.run(assets), timeout=10.0)
        assert await store.summary() == {AssetState.SKIPPED_REVIEW: 1, AssetState.SAVED: 3}
    finally:
        await store.close()


async def test_a_row_that_cannot_be_finished_crashes_the_run_and_the_next_one_recovers_it(tmp_path):
    """The failed write was swallowed, so the row stayed claimed and the idle
    workers waited for it all night, with a fresh heartbeat."""
    asset = Asset(id="a0", workflow=_workflow_json(tmp_path))
    runner, store = _make_runner(_ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db")

    async def locked(*_args: Any, **_kwargs: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    store.record_submission = store.transition = locked
    try:
        with pytest.raises(sqlite3.OperationalError):
            await asyncio.wait_for(runner.run([asset]), timeout=5.0)
    finally:
        await store.close()

    runner, store = _make_runner(_ScriptedComfy(_saves_all), FakeJudge(), tmp_path / "s.db")
    try:
        assert await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert await store.summary() == {AssetState.SAVED: 1}
    finally:
        await store.close()


async def test_spent_budget_ends_a_breaker_wait_with_one_alert(tmp_path):
    """The breaker wait only looked at the stop event, so a run past its
    wall-clock limit sat out the whole cooldown (minutes to hours) on a paid box."""
    wf = _workflow_json(tmp_path)
    breaker = CircuitBreaker(now=time.monotonic, failure_threshold=1)
    breaker.record_failure(wf, ErrorClass.PERMANENT)
    runner, store = _make_runner(_ScriptedComfy(lambda *_: None), FakeJudge(), tmp_path / "s.db", breaker=breaker)
    runner.config.budget = BudgetLimits(max_wall_clock_s=0.5)
    alerts: list[str] = []

    async def alert(title: str, _detail: str) -> None:
        alerts.append(title)

    runner.notifier.alert = alert
    try:
        assets = [Asset(id=f"a{i}", workflow=wf) for i in range(2)]
        assert await asyncio.wait_for(runner.run(assets), timeout=5.0) is False
        for rec in read_all_records(store):
            assert rec.state is AssetState.RETRY_WAIT
        assert "wall-clock budget exceeded" in read_all_records(store)[0].last_error.exception_message
        assert alerts == ["Budget exceeded"]
    finally:
        await store.close()


async def test_frame_retry_waits_for_an_open_breaker(tmp_path):
    """Frame retries went out while the breaker was open, so a short ComfyUI
    problem parked the sequence that a single image would have sat out."""
    breaker = CircuitBreaker(now=time.monotonic, failure_threshold=1, cooldown_s=0.5)
    submitted_at: list[float] = []

    class _Timed(_ScriptedComfy):
        async def submit(self, graph: dict[str, Any], job_key: str, front: bool = False) -> str:
            submitted_at.append(time.monotonic())
            return await super().submit(graph, job_key, front)

    comfy = _Timed(lambda pid, g: _oom(pid) if pid in ("p1", "p2") else _saves_all(pid, g))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1, breaker=breaker)

    async def short_sleep(delay: float) -> None:
        await asyncio.sleep(0.02 if delay < 3600 else delay)

    runner._sleep = short_sleep
    try:
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=2)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        assert read_all_records(store)[0].state is AssetState.SAVED
        waits = [b - a for a, b in zip(submitted_at, submitted_at[1:])]
        assert waits[0] >= 0.5 and waits[1] >= 1.0  # the cooldown, then twice that
    finally:
        await store.close()


@pytest.mark.parametrize(("kind", "generations"), [(AssetKind.SINGLE, 2), (AssetKind.SEQUENCE, 3)])
async def test_same_check_failing_twice_parks_the_asset(tmp_path, kind, generations):
    """C8: an image that kept failing one check used up every retry on it."""
    judge = FakeJudge()
    if kind is AssetKind.SEQUENCE:
        judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))  # frame 0: another frame's failure
    for _ in range(4):
        judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    comfy = _ScriptedComfy(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        asset = Asset(id="a0", kind=kind, workflow=_workflow_json(tmp_path), frame_count=2)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        rec = read_all_records(store)[0]
        assert rec.state is AssetState.PARKED_APPROVAL
        assert "failed the same check twice: anatomy_correct" in rec.last_error.exception_message
        assert rec.last_verdict.failed_checks == ["anatomy_correct"]
        assert len(rec.output_paths) == (1 if kind is AssetKind.SINGLE else 2)
        assert comfy._n == generations
        await store.accept("a0")  # a person may still overrule the judge
        assert read_all_records(store)[0].state is AssetState.SAVED
    finally:
        await store.close()


@pytest.mark.parametrize("repaired_first", [False, True])
async def test_a_split_judge_parks_the_sequence_instead_of_paying_for_a_frame(tmp_path, repaired_first):
    judge = FakeJudge()
    if repaired_first:
        judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))  # frame 0
        judge.queue_pass()  # frame 1
    judge.queue_fail(name="_low_confidence", fix=FixProposal(action="reseed"))
    comfy = _ScriptedComfy(_saves_all)
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    try:
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=2)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        rec = read_all_records(store)[0]
        assert (rec.state, comfy._n, runner._done_count) == (AssetState.PARKED_APPROVAL, 2 + repaired_first, 1)
        assert rec.last_verdict.failed_checks == ["_low_confidence"]
        assert len(rec.output_paths) == 2
        await store.accept("s0")
    finally:
        await store.close()


async def test_a_parked_sequence_names_its_bad_and_unjudged_frames(tmp_path):
    """The row said only `_low_confidence`, and `accept` keeps every frame."""
    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))  # frame 0
    judge.queue_fail(name="_low_confidence", fix=FixProposal(action="reseed"))  # frame 1
    runner, store = _make_runner(_ScriptedComfy(_saves_all), judge, tmp_path / "s.db", concurrency=1)
    try:
        asset = Asset(id="s0", kind=AssetKind.SEQUENCE, workflow=_workflow_json(tmp_path), frame_count=4)
        await asyncio.wait_for(runner.run([asset]), timeout=10.0)
        rec = read_all_records(store)[0]
        assert rec.last_error.exception_message == (
            "frame 1 split the judge's votes, and the frames after it were never judged; also rejected: frame 0"
        )
        await store.accept("s0")
    finally:
        await store.close()


@pytest.mark.parametrize("kind", list(AssetKind))
async def test_regenerate_makes_a_different_image_under_a_new_job_key(tmp_path, kind):
    """M8 + H12: it remade the rejected image, from the same seed and job_key."""
    judge = FakeJudge()
    judge.queue_fail(name="_low_confidence", fix=FixProposal(action="none"))
    comfy = _ScriptedComfy(_saves_all)
    asset = Asset(id="a0", kind=kind, workflow=_workflow_json(tmp_path), seed=7, frame_count=2)
    store = None
    keys = []
    try:
        for _ in range(2):
            runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
            before = comfy._n
            await asyncio.wait_for(runner.run([asset]), timeout=10.0)
            rec = read_all_records(store)[0]
            keys.append(rec.job_key)
            if rec.state is AssetState.PARKED_APPROVAL:
                await store.requeue_for_regeneration("a0")
                await store.close()
        assert rec.state is AssetState.SAVED
        assert keys[0] != keys[1]
        seeds = [_sampler(g)["seed"] for g in comfy.graphs]
        assert not set(seeds[:before]) & set(seeds[before:])
    finally:
        await store.close()


async def test_failed_checks_are_counted_across_a_requeue_but_pseudo_checks_never(tmp_path):
    """C8: the count survives an execution failure between the two rejections."""
    judge = FakeJudge()
    judge.queue_fail(name="_unsure", fix=FixProposal(action="reseed"))
    judge.queue_fail(name="_unsure", fix=FixProposal(action="reseed"))
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    comfy = _ScriptedComfy(lambda pid, g: _oom(pid) if pid == "p4" else _saves_all(pid, g))
    runner, store = _make_runner(comfy, judge, tmp_path / "s.db", concurrency=1)
    runner.retry_policy.next_action = lambda *_a, **_k: RetryDecision(True, 0.0)  # skip the 10 s backoff
    try:
        await asyncio.wait_for(runner.run([Asset(id="a0", workflow=_workflow_json(tmp_path))]), timeout=10.0)
        assert read_all_records(store)[0].state is AssetState.PARKED_APPROVAL
        assert comfy._n == 5
    finally:
        await store.close()


async def test_regenerate_during_a_run_forgets_the_old_failed_checks(tmp_path, monkeypatch):
    """C8: one failure before `regenerate` and one after it is not "the same check twice"."""
    monkeypatch.setattr(runner_module, "_REJUDGE_DELAYS_S", ())
    judge = FakeJudge()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    judge.queue_unavailable()
    judge.queue_fail(name="anatomy_correct", fix=FixProposal(action="reseed"))
    runner, store = _make_runner(_ScriptedComfy(_saves_all), judge, tmp_path / "s.db", concurrency=1)
    try:
        await asyncio.wait_for(runner.run([Asset(id="a0", workflow=_workflow_json(tmp_path))]), timeout=10.0)
        assert read_all_records(store)[0].state is AssetState.JUDGE_UNAVAILABLE
        await store.requeue_for_regeneration("a0")
        runner._stop_event.clear()  # stands in for a run that is still going
        await runner._process_single(await store.claim_next(job_key_fn=runner._job_key_fn))
        assert read_all_records(store)[0].state is AssetState.SAVED
    finally:
        await store.close()


async def test_halts_and_crashes_do_not_use_up_retries(tmp_path):
    """M16: after two interrupted claims, an asset's first unknown error went
    straight to SKIPPED_REVIEW instead of getting its one retry."""
    runner, store = _make_runner(_ScriptedComfy(lambda *_: None), FakeJudge(), tmp_path / "s.db")
    try:
        await store.load_batch([Asset(id="a0", workflow=_workflow_json(tmp_path))])
        await runner._yield_claim_for_halt(await store.claim_next(), "stop requested", where="test")
        await store.claim_next()  # killed here
        await runner._reconcile_startup()

        failed = JobOutcome(prompt_id="p", succeeded=False, error=ExecutionError(prompt_id="p", exception_type="Odd"))
        await runner._handle_execution_failure(await store.claim_next(), failed, "wf")
        rec = read_all_records(store)[0]
        assert (rec.state, rec.attempt, rec.failure_count) == (AssetState.RETRY_WAIT, 3, 1)
    finally:
        await store.close()


# ------------------------------------------------------- which prompt is patched


def _clip(text: str) -> dict[str, Any]:
    return {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["1", 1]}}


@pytest.mark.parametrize(
    ("positive", "between", "patched_node"),
    [
        (["6", 0], {}, "6"),
        # ControlNet carries both sides, FluxGuidance only one.
        (["7", 0], {"7": {"class_type": "ControlNetApplyAdvanced", "inputs": {"negative": ["4", 0], "positive": ["6", 0]}}}, "6"),
        (["7", 0], {"7": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5, "conditioning": ["6", 0]}}}, "6"),
        (["7", 0], {"7": {"class_type": "CLIPTextEncodeSDXL", "inputs": {"text_g": "a", "clip": ["1", 1]}}}, "7"),
        # Nothing to find: a loop, a missing node, a custom text encoder, no link at all.
        (["7", 0], {"7": {"class_type": "Reroute", "inputs": {"": ["7", 0]}}}, None),
        (["99", 0], {}, None),
        (["7", 0], {"7": {"class_type": "SomeTextEncoder", "inputs": {"text": "a", "clip": ["1", 1]}}}, None),
        (None, {}, None),
    ],
)
def test_prompt_lands_in_the_samplers_positive_node(positive, between, patched_node):
    """L-i: the prompt went to the first CLIPTextEncode in key order, here the
    negative prompt."""
    inputs = {"seed": 0, "negative": ["4", 0], **({"positive": positive} if positive else {})}
    graph = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {}}, "3": {"class_type": "KSampler", "inputs": inputs},
             "4": _clip("blurry"), "6": _clip("a chair"), **between,
             "9": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}}}
    patched = _apply_qc_fix(graph, FixProposal(), asset=Asset(id="a", workflow="w", inputs={"prompt": "NEW"}), seed=5)
    assert [i for i, n in patched.items() if "NEW" in n["inputs"].values()] == ([patched_node] if patched_node else [])
    assert patched["3"]["inputs"]["seed"] == 5


# ------------------------------------------------------------- job_key_fn fix


async def test_claim_next_uses_deterministic_job_key_fn(tmp_path):
    """Directly exercises fix #1: a supplied `job_key_fn` drives the claimed
    row's job_key, and it is reproducible across separate claims of the same
    (asset, attempt) pair -- unlike the uuid4 fallback."""
    store = SQLiteStore(tmp_path / "s.db")
    await store.load_batch([Asset(id="x", workflow="w.json", inputs={"p": "hi"}, seed=1)])

    def job_key_fn(asset: Asset, attempt: int) -> str:
        return f"{asset.job_key('modelV', 'graphH')}_a{attempt}"

    rec = await store.claim_next(job_key_fn=job_key_fn)
    assert rec is not None
    expected = f"{rec.asset.job_key('modelV', 'graphH')}_a1"
    assert rec.job_key == expected

    # Fallback path (no job_key_fn) still works and is opaque/unique.
    await store.load_batch([Asset(id="y", workflow="w.json")])
    rec2 = await store.claim_next()
    assert rec2 is not None
    assert rec2.job_key is not None and rec2.job_key != expected

    await store.close()


# ---------------------------------------------------------------- heartbeat


@pytest.mark.parametrize(("verdict", "touched"), [("busy", True), ("healthy", True), ("zombie", False)])
async def test_supervisor_loop_touches_heartbeat_only_for_a_live_comfyui(tmp_path, verdict, touched):
    """H7 through the real loop: a busy/healthy tick vouches for the run, a
    zombie tick never does (that run must be allowed to go stale)."""
    from comfy_controller.adapters.console_notifier import ConsoleNotifier
    from comfy_controller.models import HealthVerdict

    class _Sup:
        restart_count = 0
        held = False

        async def tick(self):
            return HealthVerdict(verdict)

    hb = tmp_path / "heartbeat"
    runner = BatchRunner(
        comfy=None, store=None, judge=None, supervisor=_Sup(), notifier=ConsoleNotifier(),  # type: ignore[arg-type]
        config=RunnerConfig(heartbeat_file=hb, heartbeat_interval_s=0.0, tick_interval_s=0.02),
    )
    runner._last_progress_at = runner._clock()
    loop = asyncio.create_task(runner._supervisor_loop())
    await asyncio.sleep(0.2)
    runner._stop_event.set()
    await loop
    assert hb.exists() is touched


class _Alerts:
    def __init__(self) -> None:
        self.titles: list[str] = []

    async def alert(self, title: str, detail: str) -> None:
        self.titles.append(title)


async def test_failed_relaunch_stops_the_run_with_an_alert(tmp_path):
    """M7: ComfyUI is down and its relaunch fails -- the supervisor holds and
    the run stops with an alert, instead of looping on a dead restart."""
    class _DeadComfy(_ScriptedComfy):
        async def is_responding(self) -> bool:
            return False

    async def no_sleep(_d: float) -> None:
        return None

    sup = HealthSupervisor(_DeadComfy(lambda *_: None), launch_argv=["/nonexistent"], hysteresis_n=1,
                           sleep=no_sleep, marker_dir=tmp_path)
    alerts = _Alerts()
    runner = BatchRunner(
        comfy=None, store=None, judge=None, supervisor=sup, notifier=alerts,  # type: ignore[arg-type]
        config=RunnerConfig(heartbeat_file=None, tick_interval_s=0.01),
    )
    await asyncio.wait_for(runner._supervisor_loop(), timeout=5.0)
    await sup.aclose()
    assert sup.held and runner._stop_event.is_set()
    assert alerts.titles == ["ComfyUI supervisor holding"]


async def test_comfyui_that_does_not_start_halts_the_run_with_an_alert(tmp_path):
    """Review: a failed start raised out of run() (exit 1), so systemd retried
    it all night with no alert. It is now an alerted halt (exit 3)."""
    class _DeadComfy(_ScriptedComfy):
        async def is_responding(self) -> bool:
            return False

    sup = HealthSupervisor(_DeadComfy(lambda *_: None), launch_argv=[sys.executable, "-c", "raise SystemExit(1)"])
    alerts = _Alerts()
    runner = BatchRunner(
        comfy=None, store=None, judge=None, supervisor=sup, notifier=alerts,  # type: ignore[arg-type]
        config=RunnerConfig(heartbeat_file=None),
    )
    assert await asyncio.wait_for(runner.run(), timeout=10.0) is False
    assert alerts.titles == ["ComfyUI did not start"]


async def test_hold_ends_a_wait_in_progress_and_hands_the_claim_back(tmp_path):
    """Review: a worker inside await_outcome used to sit out the full timeout
    after a hold, long enough for the heartbeat to go stale and the dead-man's
    switch to kill the box before the final sync."""
    class _Hung(_ScriptedComfy):
        async def await_outcome(self, prompt_id: str, timeout: float) -> JobOutcome:
            await asyncio.sleep(timeout)  # ComfyUI is dead: nothing ever arrives
            raise asyncio.TimeoutError

    class _HoldsAtOnce:
        restart_count = 0
        held = False

        async def tick(self):
            self.held = True  # as after a failed relaunch
            return HealthVerdict.DEAD

    store = SQLiteStore(tmp_path / "s.db")
    runner = BatchRunner(
        comfy=_Hung(lambda *_: None), store=store, judge=FakeJudge(), supervisor=_HoldsAtOnce(),
        notifier=ConsoleNotifier(),
        config=RunnerConfig(heartbeat_file=None, tick_interval_s=0.05, await_outcome_timeout_s=30.0, concurrency=1),
    )
    try:
        t0 = time.monotonic()
        assert await asyncio.wait_for(runner.run([Asset(id="a0", workflow=_workflow_json(tmp_path))]), 10) is False
        assert time.monotonic() - t0 < 5.0
        assert read_all_records(store)[0].state is AssetState.RETRY_WAIT
    finally:
        await store.close()


async def test_supervisor_task_crash_alerts_and_stops_the_run():
    """M7: an exception outside tick() used to end the supervisor task
    silently while the workers carried on unwatched."""
    class _Sup:
        restart_count = 0

        async def tick(self):
            return None

        @property
        def held(self) -> bool:
            raise RuntimeError("boom")

    alerts = _Alerts()
    runner = BatchRunner(
        comfy=None, store=None, judge=None, supervisor=_Sup(), notifier=alerts,  # type: ignore[arg-type]
        config=RunnerConfig(heartbeat_file=None, tick_interval_s=0.01),
    )
    await asyncio.wait_for(runner._supervisor_loop(), timeout=5.0)
    assert runner._stop_event.is_set()
    assert alerts.titles == ["Supervisor crashed"]


async def test_supervisor_keeps_heartbeat_fresh_during_one_long_job_but_not_forever(tmp_path):
    """H7: every worker waits on one 25-minute job, so no worker checkpoint
    fires, and a 20-minute stale limit used to kill this healthy run. The
    supervisor now touches the heartbeat -- but only within one job timeout
    (+10 min) of the last worker checkpoint, so a stuck run still goes stale."""
    now = [0.0]
    hb = tmp_path / "heartbeat"
    runner = BatchRunner(
        comfy=None, store=None, judge=None, supervisor=None, notifier=None,  # type: ignore[arg-type]
        config=RunnerConfig(heartbeat_file=hb, heartbeat_interval_s=0.0, await_outcome_timeout_s=1800.0),
        clock=lambda: now[0],
    )
    await runner._maybe_touch_heartbeat()  # a worker claims the job at t=0
    hb.unlink()
    now[0] = 25 * 60.0
    await runner._maybe_touch_heartbeat(from_worker=False)
    assert hb.exists()  # 25 min into one healthy job: still vouched for
    hb.unlink()
    now[0] = 1800.0 + 600 + 1
    await runner._maybe_touch_heartbeat(from_worker=False)
    assert not hb.exists()  # past the job timeout: the worker is stuck, let it go stale


async def test_heartbeat_written_during_run_and_frozen_after_it_stops(tmp_path):
    """`ops/deadman.sh`'s layer 2 reads this file's mtime and terminates the
    box once it goes stale. It must be touched while the batch is healthy,
    and -- the actual point of driving it from the worker loop rather than a
    detached timer -- it must NOT keep advancing once the run loop has
    genuinely stopped."""
    wf = _workflow_json(tmp_path)
    assets = [Asset(id=f"a{i}", workflow=wf) for i in range(4)]
    heartbeat_file = tmp_path / "hb" / "heartbeat"

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.NONE))
    runner, store = _make_runner(
        comfy, FakeJudge(), tmp_path / "s.db",
        concurrency=2, heartbeat_file=heartbeat_file, heartbeat_interval_s=0.0,
    )
    try:
        await asyncio.wait_for(runner.run(assets), timeout=20.0)

        assert heartbeat_file.is_file()
        payload = json.loads(heartbeat_file.read_text())
        assert payload["iteration"] >= 1
        # Atomic temp+rename: no half-written leftovers at rest.
        assert list(heartbeat_file.parent.glob(".*.tmp-*")) == []

        mtime_after_run = heartbeat_file.stat().st_mtime_ns
        await asyncio.sleep(0.2)
        # run() returned -- no worker loop is iterating any more, so nothing
        # should have touched the file again, no matter how long we wait.
        assert heartbeat_file.stat().st_mtime_ns == mtime_after_run
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


async def test_heartbeat_disabled_when_file_is_none(tmp_path):
    wf = _workflow_json(tmp_path)
    assets = [Asset(id="a0", workflow=wf)]

    fc, comfy = await _make_comfy_pair(FakeComfyState(fault=Fault.NONE))
    runner, store = _make_runner(comfy, FakeJudge(), tmp_path / "s.db", concurrency=1, heartbeat_file=None)
    try:
        await asyncio.wait_for(runner.run(assets), timeout=10.0)
        # No path was ever configured, so nothing should appear under tmp_path.
        assert not (tmp_path / ".comfy_supervisor").exists()
    finally:
        await store.close()
        await _teardown_comfy(fc, comfy)


async def test_heartbeat_throttled_to_configured_interval(tmp_path):
    """Called from several checkpoints per asset, so it must not re-write the
    file on every single call -- only once per `heartbeat_interval_s`. Uses
    the runner's own injectable clock rather than real time so this is exact
    and instant."""
    heartbeat_file = tmp_path / "heartbeat"
    clock = {"t": 0.0}
    runner = BatchRunner(
        comfy=object(),
        store=object(),
        judge=object(),
        supervisor=object(),
        notifier=object(),
        config=RunnerConfig(heartbeat_file=heartbeat_file, heartbeat_interval_s=10.0),
        clock=lambda: clock["t"],
    )

    await runner._maybe_touch_heartbeat()
    assert heartbeat_file.is_file()
    first_iteration = json.loads(heartbeat_file.read_text())["iteration"]

    clock["t"] = 5.0  # still inside the interval -- must not write again
    await runner._maybe_touch_heartbeat()
    assert json.loads(heartbeat_file.read_text())["iteration"] == first_iteration

    clock["t"] = 11.0  # past the interval -- writes again
    await runner._maybe_touch_heartbeat()
    assert json.loads(heartbeat_file.read_text())["iteration"] == first_iteration + 1
