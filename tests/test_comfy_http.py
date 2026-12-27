"""Tests for the ComfyHTTP adapter, run against FakeComfy (no GPU needed)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web

from comfy_controller.adapters import comfy_http
from comfy_controller.core.policy import DEFAULT_CLASSIFIER
from comfy_controller.models import ErrorClass
from comfy_controller.adapters.comfy_http import (
    ComfyHTTP,
    ComfyValidationError,
    QueueEntry,
    _parse_queue_entries,
    graph_hash,
    outcome_from_history,
    patch_graph,
    seed_inputs,
    strip_preview_header,
)
from comfy_controller.testing.fake_comfy import FakeComfy, FakeComfyState, Fault

SAMPLE_GRAPH: dict[str, Any] = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "model.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["1", 1]}},
    "3": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 20, "model": ["1", 0], "positive": ["2", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI", "images": ["3", 0]}},
}


# --------------------------------------------------------------------- fixtures


@pytest_asyncio.fixture
async def fake_comfy():
    fc = FakeComfy()
    base_url = await fc.start()
    try:
        yield fc, base_url
    finally:
        await fc.stop()


@pytest_asyncio.fixture
async def comfy(fake_comfy):
    _, base_url = fake_comfy
    client = ComfyHTTP(base_url)
    try:
        yield client
    finally:
        await client.close()


# ------------------------------------------------------------------ pure helpers


def test_patch_graph_returns_deep_copy_and_does_not_mutate_input():
    original_json = json.dumps(SAMPLE_GRAPH, sort_keys=True)

    patched = patch_graph(SAMPLE_GRAPH, seed=999, prompt_text="a dog", filename_prefix="job-abc")

    assert json.dumps(SAMPLE_GRAPH, sort_keys=True) == original_json  # untouched
    assert patched is not SAMPLE_GRAPH
    assert patched["3"] is not SAMPLE_GRAPH["3"]
    assert patched["3"]["inputs"]["seed"] == 999
    assert patched["2"]["inputs"]["text"] == "a dog"
    assert patched["9"]["inputs"]["filename_prefix"] == "job-abc"


def test_patch_graph_is_deterministic():
    a = patch_graph(SAMPLE_GRAPH, seed=5, prompt_text="x", filename_prefix="p")
    b = patch_graph(SAMPLE_GRAPH, seed=5, prompt_text="x", filename_prefix="p")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_patch_graph_leaves_unspecified_fields_alone():
    patched = patch_graph(SAMPLE_GRAPH, seed=42)
    assert patched["3"]["inputs"]["seed"] == 42
    assert patched["2"]["inputs"]["text"] == "a cat"  # untouched
    assert patched["9"]["inputs"]["filename_prefix"] == "ComfyUI"  # untouched


def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def _save_all(graph: dict[str, Any]) -> dict[str, Any]:
    """Save whatever nothing else in the graph uses."""
    linked = {v[0] for n in graph.values() for v in n["inputs"].values() if isinstance(v, list)}
    return {**graph, **{f"save{i}": _node("SaveImage", images=[i, 0]) for i in graph if i not in linked}}


@pytest.mark.parametrize(
    ("graph", "seeds"),
    [
        ({"1": _node("KSamplerAdvanced", add_noise="enable", noise_seed=1)}, {"1": 50}),
        ({"1": _node("SamplerCustom", add_noise=True, noise_seed=1)}, {"1": 50}),
        ({"1": _node("RandomNoise", noise_seed=1), "2": _node("SamplerCustomAdvanced", noise=["1", 0])}, {"1": 50}),
        # A linked seed is replaced by the number.
        ({"1": _node("KSampler", seed=["5", 0]), "5": _node("PrimitiveInt", value=9)}, {"1": 50}),
        # Hi-res fix: both passes change; different noise stays different, a shared seed stays shared.
        ({"1": _node("KSampler", seed=1), "2": _node("KSampler", seed=2)}, {"1": 50, "2": 51}),
        ({"1": _node("KSampler", seed=["5", 0]), "2": _node("KSampler", seed=["5", 0])}, {"1": 50, "2": 50}),
        # The sampler that adds noise gets the exact seed, also after the refiner in the file. A
        # refiner's is set too: ancestral and SDE samplers use it without added noise.
        ({"2": _node("KSamplerAdvanced", add_noise="disable", noise_seed=0),
          "1": _node("KSamplerAdvanced", add_noise="enable", noise_seed=1)}, {"1": 50, "2": 51}),
        ({"1": _node("SamplerCustom", add_noise=False, noise_seed=1)}, {"1": 50}),
        ({"1": _node("DisableNoise"), "2": _node("SamplerCustomAdvanced", noise=["1", 0])}, {}),
    ],
)
def test_seed_reaches_every_core_node_that_has_one(graph, seeds):
    """H12: without a KSampler no seed was set, so a retry made the rejected image again."""
    graph = _save_all(graph)
    patched = patch_graph(graph, seed=50)
    changed = {i: n["inputs"] for i, n in patched.items() if n != graph[i]}
    assert {i: inputs.get("noise_seed", inputs.get("seed")) for i, inputs in changed.items()} == seeds


@pytest.mark.parametrize("save", ["SaveImage", "Image Save", "VHS_VideoCombine"])  # the last one is only known by its place
def test_a_leftover_sampler_is_ignored(save):
    """It never runs, but it hid the prompt, and its seed hid that a retry changes nothing."""
    texts = {"+": _text("old"), "-": _text("blurry"), "x": _text("other")}
    leftover = {"k": _node("KSampler", seed=1, positive=["x", 0]), "n": _node("RandomNoise", noise_seed=1)}
    graph = {**leftover, **texts, "s": _node("KSampler", seed=1, positive=["+", 0], negative=["-", 0]),
             "out": _node(save, images=["s", 0])}
    patched = patch_graph(graph, seed=5, prompt_text="NEW")
    assert [i for i, n in patched.items() if n != graph[i]] == ["+", "s"]

    custom = {**leftover, "s": _node("SomeCustomSampler", seed=1), "out": _node(save, images=["s", 0])}
    assert seed_inputs(custom) == []


def _text(text: str) -> dict[str, Any]:
    return _node("CLIPTextEncode", text=text, clip=["1", 1])


_FLUX = {
    "s": _node("SamplerCustomAdvanced", noise=["n", 0], guider=["g", 0], latent_image=["l", 0]),
    "l": _node("EmptyLatentImage"), "n": _node("RandomNoise", noise_seed=1),
}


@pytest.mark.parametrize(
    ("graph", "changed"),
    [
        ({**_FLUX, "g": _node("BasicGuider", model=["m", 0], conditioning=["f", 0]),
          "f": _node("FluxGuidance", conditioning=["+", 0], guidance=3.5)}, ["+"]),
        ({**_FLUX, "g": _node("CFGGuider", negative=["-", 0], positive=["+", 0])}, ["+"]),
        ({**_FLUX, "g": _node("BasicGuider", conditioning=["e", 0]),
          "e": _node("CLIPTextEncodeFlux", clip_l="old", t5xxl="old", guidance=3.5)}, ["e"]),
        ({"s": _node("KSamplerAdvanced", negative=["-", 0], positive=["e", 0]),
          "e": _node("CLIPTextEncodeSDXL", text_g="old", text_l="old")}, ["e"]),
        ({"s": _node("SamplerCustom", negative=["-", 0], positive=["e", 0]),
          "e": _node("CLIPTextEncodeSD3", clip_l="old", clip_g="old", t5xxl="old")}, ["e"]),
        # SDXL base, then a refiner, listed first, with its own copy of the text.
        ({"r": _node("KSamplerAdvanced", positive=["re", 0], negative=["-", 0], latent_image=["s", 0]),
          "re": _node("CLIPTextEncodeSDXLRefiner", text="old"),
          "s": _node("KSamplerAdvanced", positive=["+", 0], negative=["-", 0])}, ["+", "re"]),
        # The base has two texts, the refiner one of them; a blank second pass stays blank.
        ({"s": _node("KSampler", positive=["e", 0]), "e": _node("CLIPTextEncodeSDXL", text_g="old", text_l=""),
          "r": _node("KSampler", positive=["re", 0], latent_image=["s", 0]), "re": _text("old"),
          "z": _node("KSampler", positive=["b", 0], latent_image=["r", 0]), "b": _text("")}, ["e", "re"]),
        # A detail pass with its own text keeps it.
        ({"r": _node("KSampler", positive=["d", 0], negative=["-", 0], latent_image=["v", 0]), "d": _text("sharp face"),
          "v": _node("VAEEncode", pixels=["w", 0]), "w": _node("VAEDecode", samples=["s", 0]),
          "s": _node("KSampler", positive=["+", 0], negative=["-", 0])}, ["+"]),
        ({**_FLUX, "g": _node("SomeCustomGuider", pos=["+", 0], base_Negative=["b", 0]), "b": _text("old")}, ["+"]),
        # Not certain, so nothing changes.
        ({"s": _node("KSampler", positive=["c", 0], negative=["-", 0]), "d": _text("studio light"),
          "c": _node("ConditioningCombine", conditioning_1=["+", 0], conditioning_2=["d", 0])}, []),
        ({"s": _node("KSampler", positive=["+", 0]), "p": _node("KSampler", positive=["d", 0]), "d": _text("other")}, []),
        ({**_FLUX, "g": _node("SomeCustomGuider", negative=["-", 0])}, []),
        ({"s": _node("SomeCustomSampler", positive=["+", 0], negative=["-", 0])}, []),
        ({}, []),
    ],
)
def test_prompt_reaches_the_positive_text_of_the_core_samplers(graph, changed):
    """L-i: without a KSampler it went to the first CLIPTextEncode, here the negative prompt."""
    graph = _save_all({"-": _text("blurry"), "+": _text("old"), **graph})
    patched = patch_graph(graph, prompt_text="NEW")
    assert sorted(i for i, n in patched.items() if n != graph[i]) == sorted(changed)
    for node_id in changed:
        assert "old" not in patched[node_id]["inputs"].values()


def _titled(node: dict[str, Any], title: str = "Prompt ") -> dict[str, Any]:
    return {**node, "_meta": {"title": title}}


@pytest.mark.parametrize(
    ("graph", "changed"),
    [
        # Combined texts, and a custom sampler: only the user can say which one.
        ({"s": _node("KSampler", positive=["c", 0], negative=["-", 0]), "d": _text("studio light"),
          "c": _node("ConditioningCombine", conditioning_1=["+", 0], conditioning_2=["d", 0]),
          "+": _titled(_text("old"))}, ["+"]),
        ({"s": _node("SomeCustomSampler", text=["t", 0]), "t": _titled(_node("PrimitiveStringMultiline", value="old"))}, ["t"]),
        # It wins over the search; ComfyUI's own title and an unused copy do not count.
        ({"s": _node("KSampler", positive=["+", 0], negative=["-", 0], x=["d", 0]), "d": _titled(_text("old"))}, ["d"]),
        ({"s": _node("KSampler", positive=["+", 0], negative=["-", 0]), "u": _titled(_text("unused")),
          "-": _titled(_text("blurry"), "CLIP Text Encode (Prompt)")}, ["+"]),
    ],
)
def test_a_node_titled_prompt_gets_the_prompt(graph, changed):
    graph = {"-": _text("blurry"), "+": _text("old"), **graph, "out": _node("SaveImage", images=["s", 0])}
    patched = patch_graph(graph, prompt_text="NEW")
    assert [i for i, n in patched.items() if n != graph[i]] == changed
    assert "NEW" in patched[changed[0]]["inputs"].values()


def test_graph_hash_stable_and_order_independent():
    reordered = {k: SAMPLE_GRAPH[k] for k in reversed(list(SAMPLE_GRAPH))}
    assert graph_hash(SAMPLE_GRAPH) == graph_hash(reordered)


def test_graph_hash_sensitive_to_structure():
    changed = patch_graph(SAMPLE_GRAPH, seed=2)
    assert graph_hash(SAMPLE_GRAPH) != graph_hash(changed)


def test_strip_preview_header_splits_type_and_payload():
    frame = (2).to_bytes(4, "big") + b"\x89PNG..."
    frame_type, payload = strip_preview_header(frame)
    assert frame_type == 2
    assert payload == b"\x89PNG..."


def test_parse_queue_entries_reads_tuples_not_dicts():
    raw = [[1.0, "pid-1", {"1": {"class_type": "KSampler"}}, {"extra": True}, ["9"]]]
    entries = _parse_queue_entries(raw)
    assert entries == [QueueEntry(1.0, "pid-1", {"1": {"class_type": "KSampler"}}, {"extra": True}, ["9"])]


def test_parse_queue_entries_skips_malformed_rows_defensively():
    raw = [
        [1.0, "pid-1", {}, {}, []],
        "not-a-tuple-at-all",
        [2.0],  # short, but still shaped like a sequence
    ]
    entries = _parse_queue_entries(raw)
    assert len(entries) == 2
    assert entries[0].prompt_id == "pid-1"
    assert entries[1] == QueueEntry(2.0, "", {}, {}, [])


# -------------------------------------------------------------------- happy path


async def test_submit_and_await_outcome_happy_path(comfy: ComfyHTTP):
    prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="job-key-1")
    outcome = await comfy.await_outcome(prompt_id, timeout=5)

    assert outcome.succeeded
    assert outcome.error is None
    assert outcome.output_paths == ["job-key-1_00001_.png"]  # filename_prefix came from job_key


async def test_submit_sends_stable_client_id_used_by_both_http_and_ws(fake_comfy):
    _, base_url = fake_comfy
    comfy = ComfyHTTP(base_url)
    try:
        first_id = comfy.client_id
        prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="job-key-2")
        # Same instance keeps the same client_id across calls.
        assert comfy.client_id == first_id
        # If client_id sent on /prompt didn't match the one used on the ws
        # connection, execution_error/execution_success would never reach us
        # (FakeComfy sends them broadcast=False) and this would time out.
        outcome = await comfy.await_outcome(prompt_id, timeout=5)
        assert outcome.succeeded
    finally:
        await comfy.close()


async def test_two_instances_get_different_client_ids(fake_comfy):
    _, base_url = fake_comfy
    a, b = ComfyHTTP(base_url), ComfyHTTP(base_url)
    try:
        assert a.client_id != b.client_id
    finally:
        await a.close()
        await b.close()


# ------------------------------------------------------------------- node error


async def test_node_error_populates_execution_error(fake_comfy):
    fc, base_url = fake_comfy
    fc.state.fault = Fault.NODE_ERROR
    fc.state.fault_after_n_jobs = 0

    comfy = ComfyHTTP(base_url)
    try:
        prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="job-key-err")
        outcome = await comfy.await_outcome(prompt_id, timeout=5)

        assert not outcome.succeeded
        assert outcome.error is not None
        assert outcome.error.prompt_id == prompt_id
        assert outcome.error.node_id == "1"
        assert outcome.error.node_type == "KSampler"
        assert outcome.error.exception_type == "RuntimeError"
        assert outcome.error.exception_message == "node blew up"
    finally:
        await comfy.close()


# ----------------------------------------------------------------- GPU seconds


@pytest.mark.parametrize("fault", [Fault.SLOW, Fault.NODE_ERROR])
async def test_gpu_seconds_are_the_execution_time_not_the_wait(fake_comfy, fault):
    """H14: two jobs queued together; the second one's wait behind the first is not GPU time."""
    fc, base_url = fake_comfy
    fc.state.fault, fc.state.slow_seconds = fault, 0.3
    comfy = ComfyHTTP(base_url)
    try:
        ids = [await comfy.submit(SAMPLE_GRAPH, job_key=f"k{i}") for i in range(2)]
        for pid in ids:
            outcome = await comfy.await_outcome(pid, timeout=5)
            messages = fc._history[pid]["status"]["messages"]
            executed = (messages[-1][1]["timestamp"] - messages[0][1]["timestamp"]) / 1000
            assert outcome.succeeded is (fault is Fault.SLOW)
            assert outcome.gpu_seconds == executed
    finally:
        await comfy.close()


def test_gpu_seconds_of_an_interrupted_job_and_of_one_without_timestamps():
    end = ["execution_interrupted", {"prompt_id": "p", "timestamp": 8_500}]
    messages = [["execution_start", {"prompt_id": "p", "timestamp": 1_000}], end]
    assert outcome_from_history("p", {"status": {"status_str": "error", "messages": messages}}).gpu_seconds == 7.5
    # Unknown is None, never 0: the runner must not read it as "no GPU used".
    assert outcome_from_history("p", {"status": {"status_str": "error", "messages": [end]}}).gpu_seconds is None


# ------------------------------------- execution_success before its history entry


async def _wait_for_event(comfy: ComfyHTTP, etype: str) -> None:
    async for event in comfy.events():
        if event["type"] == etype:
            return


async def test_success_waits_for_its_history_entry_without_holding_up_the_reader(
    fake_comfy, comfy: ComfyHTTP, monkeypatch
):
    """ComfyUI sends execution_success first and writes history after its clean-up.
    Reading history at once turned a good job into "success, no files"."""
    monkeypatch.setattr(comfy_http, "_LOST_CHECK_S", 0.05)  # the lost check fires many times in the gap
    fc, _ = fake_comfy
    fc.state.history_delay = 0.5
    seen = asyncio.create_task(_wait_for_event(comfy, "execution_success"))
    prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="late")
    waiting = asyncio.create_task(comfy.await_outcome(prompt_id, timeout=5))
    await asyncio.wait_for(seen, timeout=5)

    other = asyncio.create_task(_wait_for_event(comfy, "ping"))
    await asyncio.sleep(0)  # let it subscribe
    await fc._send("ping", {}, None)
    await asyncio.wait_for(other, timeout=0.3)  # the reader still delivers other events
    assert prompt_id not in fc._history and not waiting.done()

    outcome = await waiting
    assert outcome.succeeded and outcome.output_paths == ["late_00001_.png"]


async def test_restart_between_success_and_its_history_entry_is_a_lost_prompt(fake_comfy, comfy: ComfyHTTP):
    fc, _ = fake_comfy
    fc.state.history_delay = 60.0
    seen = asyncio.create_task(_wait_for_event(comfy, "execution_success"))
    prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="late")
    await asyncio.wait_for(seen, timeout=5)
    await fc.restart()
    outcome = await comfy.await_outcome(prompt_id, timeout=10)
    assert outcome.error is not None and outcome.error.exception_type == "PromptLost"


async def test_history_entry_that_never_comes_is_bounded_by_the_timeout_and_by_close(fake_comfy):
    fc, base_url = fake_comfy
    fc.state.history_delay = 60.0
    comfy = ComfyHTTP(base_url)
    seen = asyncio.create_task(_wait_for_event(comfy, "execution_success"))
    prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="late")
    await asyncio.wait_for(seen, timeout=5)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(comfy.await_outcome(prompt_id, timeout=0.2), timeout=5)
    assert comfy._waiters == {}

    waiting = asyncio.create_task(comfy.await_outcome(prompt_id, timeout=30))
    await asyncio.sleep(0.05)
    await asyncio.wait_for(comfy.close(), timeout=2)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting


async def test_success_without_files_is_still_a_success_and_may_end_before_anyone_waits(
    fake_comfy, comfy: ComfyHTTP
):
    fc, _ = fake_comfy
    fc._history["p"] = {"prompt": [], "outputs": {}, "status": {"status_str": "success", "messages": []}}
    comfy._dispatch_event({"type": "executing", "data": {"node": None, "prompt_id": "p"}})
    outcome = await asyncio.wait_for(comfy.await_outcome("p", timeout=30), timeout=5)
    assert outcome.succeeded and outcome.output_paths == [] and outcome.error is None


# ------------------------------------------------------------- rejected graphs


@pytest.mark.parametrize(
    ("graph", "kind"),
    [
        ({"1": {"class_type": "NoSuchNode", "inputs": {}}, "9": SAMPLE_GRAPH["9"]}, "missing_node_type"),
        ({"1": SAMPLE_GRAPH["1"]}, "prompt_no_outputs"),
        (SAMPLE_GRAPH, "prompt_outputs_failed_validation"),
    ],
)
async def test_http_400_rejection_raises_validation_error(fake_comfy, comfy: ComfyHTTP, graph, kind):
    """M1: real ComfyUI answers a bad graph with HTTP 400 (node_errors empty
    for the first two kinds); that must be a validation error, not UNKNOWN."""
    fc, _ = fake_comfy
    fc.state.reject_node_errors = {"3": {"errors": [{"type": "value_not_in_list"}]}}
    with pytest.raises(ComfyValidationError, match=kind):
        await comfy.submit(graph, job_key="bad")
    assert fc.state.submitted_count == 0


async def test_200_with_node_errors_stops_the_prompt_and_raises():
    """M1: a 200 can still carry node_errors -- the prompt was queued with
    some outputs dropped. It must be interrupted (it is usually already
    running) and taken back out of the queue."""
    fc = FakeComfy()
    original = fc._post_prompt
    accepted: list[str] = []

    async def drops_an_output(request: web.Request) -> web.Response:
        body = json.loads((await original(request)).body)
        accepted.append(body["prompt_id"])
        body["node_errors"] = {"9": {"errors": [{"type": "required_input_missing"}]}}
        return web.json_response(body)

    fc._post_prompt = drops_an_output  # type: ignore[method-assign]
    base_url = await fc.start()
    fc._worker.cancel()  # keep the job pending so the delete is visible
    comfy = ComfyHTTP(base_url)
    try:
        with pytest.raises(ComfyValidationError):
            await comfy.submit(SAMPLE_GRAPH, job_key="partial")
        assert fc.state.submitted_count == 1
        assert fc.state.interrupted == accepted  # stopped if running
        assert fc._queue == []  # and dropped if still queued
    finally:
        await comfy.close()
        await fc.stop()


# ------------------------------------------------------------ lost replies


async def test_lost_reply_does_not_queue_the_prompt_twice(fake_comfy, comfy: ComfyHTTP):
    """M2: ComfyUI queued the job, then the reply was lost. Retrying the POST
    blind queued it a second time; now the client's own prompt_id is looked up."""
    fc, _ = fake_comfy
    fc.state.queue_then_drop_response = True
    prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="once")
    assert fc.state.submitted_count == 1
    assert (await comfy.await_outcome(prompt_id, timeout=5)).succeeded  # the id of the job that ran


async def test_lost_request_is_resubmitted_once_with_the_same_id():
    """M2: the connection dropped before ComfyUI queued anything -- the
    lookup finds nothing, so the same prompt is sent once more, same id."""
    fc = FakeComfy()
    original = fc._post_prompt
    seen: list[str] = []

    async def drop_first_request(request: web.Request) -> web.Response:
        seen.append((await request.json())["prompt_id"])
        if len(seen) == 1:
            assert request.transport is not None
            request.transport.close()
            raise web.HTTPInternalServerError()
        return await original(request)

    fc._post_prompt = drop_first_request  # type: ignore[method-assign]
    comfy = ComfyHTTP(await fc.start())
    try:
        prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="again")
        assert seen == [prompt_id, prompt_id]
        assert fc.state.submitted_count == 1
    finally:
        await comfy.close()
        await fc.stop()


async def test_comfyui_that_ignores_our_prompt_id_is_a_clear_error():
    """Review: an old ComfyUI picks its own id; without this every job would
    later look lost instead of failing once with the reason."""
    fc = FakeComfy()
    original = fc._post_prompt

    async def own_id(request: web.Request) -> web.Response:
        body = json.loads((await original(request)).body)
        body["prompt_id"] = "server-made-id"
        return web.json_response(body)

    fc._post_prompt = own_id  # type: ignore[method-assign]
    comfy = ComfyHTTP(await fc.start())
    try:
        with pytest.raises(RuntimeError, match="ignored our prompt_id"):
            await comfy.submit(SAMPLE_GRAPH, job_key="old-comfyui")
        assert "server-made-id" in fc.state.interrupted  # the job it queued under its own id is stopped
    finally:
        await comfy.close()
        await fc.stop()


# ------------------------------------------------------------------- queue ids


async def test_queue_ids_reads_running_and_pending_from_tuples(fake_comfy):
    fc, base_url = fake_comfy
    fc.state.fault = Fault.SLOW
    fc.state.fault_after_n_jobs = 0
    fc.state.slow_seconds = 0.4

    comfy = ComfyHTTP(base_url)
    try:
        running_id = await comfy.submit(SAMPLE_GRAPH, job_key="job-running")
        await asyncio.sleep(0.05)  # let FakeComfy pick it up as "running"
        pending_id = await comfy.submit(SAMPLE_GRAPH, job_key="job-pending")

        assert await comfy.queue_ids() == {running_id, pending_id}

        await comfy.await_outcome(running_id, timeout=5)  # drain so fixture teardown is clean
    finally:
        await comfy.close()


# ------------------------------------------------------------- lost prompts


async def test_prompt_lost_in_a_comfyui_restart_is_reported_on_reconnect(fake_comfy, comfy: ComfyHTTP):
    """H10: a restart empties ComfyUI's in-memory queue. The reconnect that
    follows must report the prompt lost at once, not after the full timeout."""
    fc, _ = fake_comfy
    fc.state.fault = Fault.ZOMBIE  # keeps the job in the queue until the restart
    prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="lost")
    await fc.restart()
    outcome = await comfy.await_outcome(prompt_id, timeout=10)
    assert outcome.error is not None and outcome.error.exception_type == "PromptLost"
    assert DEFAULT_CLASSIFIER.classify(outcome.error) is ErrorClass.TEMPORARY


async def test_prompt_lost_without_a_reconnect_is_found_by_the_periodic_check(fake_comfy, comfy: ComfyHTTP, monkeypatch):
    """H10: no websocket drop to trigger a reconcile -- the sliced wait itself
    must notice ComfyUI no longer knows the prompt."""
    monkeypatch.setattr(comfy_http, "_LOST_CHECK_S", 0.2)
    fc, _ = fake_comfy
    fc.state.fault = Fault.ZOMBIE
    prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="lost")
    await asyncio.sleep(0.1)
    fc._running = None  # gone, as after a restart, but the socket stays up
    fc._queue.clear()
    outcome = await asyncio.wait_for(comfy.await_outcome(prompt_id, timeout=30), timeout=5)
    assert outcome.error is not None and outcome.error.exception_type == "PromptLost"


# --------------------------------------------------------------- front ordering


async def test_submit_front_true_jumps_the_queue(fake_comfy):
    fc, base_url = fake_comfy
    fc.state.fault = Fault.SLOW
    fc.state.fault_after_n_jobs = 0
    fc.state.slow_seconds = 0.4

    comfy = ComfyHTTP(base_url)
    try:
        running_id = await comfy.submit(SAMPLE_GRAPH, job_key="job-running")
        await asyncio.sleep(0.05)  # let it start running so the next two queue up
        back_id = await comfy.submit(SAMPLE_GRAPH, job_key="job-back", front=False)
        front_id = await comfy.submit(SAMPLE_GRAPH, job_key="job-front", front=True)

        data = await comfy._get_json("/queue")
        pending = _parse_queue_entries(data["queue_pending"])
        pending_ids = [e.prompt_id for e in pending]

        assert pending_ids[0] == front_id  # jumped ahead despite being submitted last
        assert back_id in pending_ids
        # front jobs are given a negative sequence number by ComfyUI/FakeComfy
        front_entry = next(e for e in pending if e.prompt_id == front_id)
        assert front_entry.number < 0

        await comfy.await_outcome(running_id, timeout=5)
    finally:
        await comfy.close()


# ------------------------------------------------------------------ binary frame


async def _binary_then_text_ws_server() -> tuple[web.AppRunner, str]:
    """A tiny standalone ws server (not FakeComfy — Wave 0 is frozen) that
    sends one binary preview-shaped frame before a normal text event, to
    prove ComfyHTTP's event loop survives interleaved binary frames."""

    async def handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        header = (1).to_bytes(4, "big")  # 1 = JPEG
        await ws.send_bytes(header + b"\xff\xd8\xff\xfake-jpeg-bytes")
        await ws.send_str(json.dumps({"type": "status", "data": {"sid": "x"}}))
        await asyncio.sleep(0.2)  # keep the socket open briefly for the client to read
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/ws", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


async def test_binary_frame_does_not_break_the_text_event_loop():
    runner, base_url = await _binary_then_text_ws_server()
    comfy = ComfyHTTP(base_url)
    try:
        events = comfy.events()
        first_event = await asyncio.wait_for(events.__anext__(), timeout=5)
        assert first_event == {"type": "status", "data": {"sid": "x"}}
    finally:
        await comfy.close()
        await runner.cleanup()


# ------------------------------------------------------------- reconnect/reconcile


async def test_reconciles_missed_outcome_via_history_after_reconnect(fake_comfy):
    """Simulates a dropped connection: the execution_error event is sent while
    nobody is listening on this client_id (identical to what a real ws drop
    looks like from the client's side), then verifies ComfyHTTP recovers the
    outcome from /history/{prompt_id} once it (re)connects and reconciles a
    prompt_id it already knows is in flight."""
    fc, base_url = fake_comfy
    fc.state.fault = Fault.NODE_ERROR
    fc.state.fault_after_n_jobs = 0

    comfy = ComfyHTTP(base_url)
    try:
        async with aiohttp.ClientSession() as raw:
            resp = await raw.post(
                f"{base_url}/prompt",
                json={"client_id": comfy.client_id, "prompt": SAMPLE_GRAPH},
            )
            body = await resp.json()
        prompt_id = body["prompt_id"]

        for _ in range(200):
            if prompt_id in fc._history:
                break
            await asyncio.sleep(0.01)
        assert prompt_id in fc._history  # confirm it really finished before we ever connected

        # This is what startup reconciliation (or a resumed reader after a
        # drop) would have recorded: "we submitted this, we don't know how it
        # ended yet".
        comfy._waiters[prompt_id] = asyncio.Event()

        outcome = await comfy.await_outcome(prompt_id, timeout=5)
        assert not outcome.succeeded
        assert outcome.error is not None
        assert outcome.error.prompt_id == prompt_id
    finally:
        await comfy.close()


# ------------------------------------------------------------------- misc port


async def test_is_responding_is_http_only(comfy: ComfyHTTP):
    assert await comfy.is_responding() is True


async def test_free_posts_flags(fake_comfy):
    fc, base_url = fake_comfy
    comfy = ComfyHTTP(base_url)
    try:
        await comfy.free(unload_models=True, free_memory=False)
        assert fc.state.free_calls[-1] == {"unload_models": True, "free_memory": False}
    finally:
        await comfy.close()


async def test_interrupt_posts_prompt_id_and_drops_it_from_the_queue(fake_comfy):
    fc, base_url = fake_comfy
    fc._worker.cancel()  # keep it pending: /interrupt alone would leave it to run later
    comfy = ComfyHTTP(base_url)
    try:
        prompt_id = await comfy.submit(SAMPLE_GRAPH, job_key="timed-out")
        await comfy.interrupt(prompt_id)
        assert fc.state.interrupted[-1] == prompt_id
        assert fc._queue == []
        await comfy.interrupt()
        assert fc.state.interrupted[-1] == "*"
    finally:
        await comfy.close()


async def test_history_returns_none_for_unknown_prompt(comfy: ComfyHTTP):
    assert await comfy.history("does-not-exist") is None
