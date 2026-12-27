"""The fake ComfyUI must behave like the real one where the controller's bugs live:
validation errors, restarts that lose the queue, and replies that race or get lost."""

import asyncio
import uuid

import aiohttp
import pytest

from comfy_controller.testing.fake_comfy import FakeComfy, FakeComfyState, Fault

_GRAPH = {"9": {"class_type": "SaveImage", "inputs": {}}}


async def test_rejects_like_real_comfyui():
    # Unknown node types and graphs with no output node get a 400 with an EMPTY
    # node_errors -- a client that only checks node_errors misses them.
    fc = FakeComfy()
    base = await fc.start()
    try:
        async with aiohttp.ClientSession() as s:
            cases = [({"1": {"class_type": "NoSuchNode", "inputs": {}}}, "missing_node_type"),
                     ({"1": {"class_type": "KSampler", "inputs": {}}}, "prompt_no_outputs"),
                     ({}, "no_prompt")]
            for graph, kind in cases:
                r = await s.post(f"{base}/prompt", json={"prompt": graph})
                body = await r.json()
                assert r.status == 400 and body["error"]["type"] == kind and body["node_errors"] == {}
            fc.state.reject_node_errors = {"9": {"errors": ["bad input"]}}
            r = await s.post(f"{base}/prompt", json={"prompt": _GRAPH})
            body = await r.json()
            assert body["error"]["type"] == "prompt_outputs_failed_validation" and body["node_errors"]
            assert fc.state.submitted_count == 0
    finally:
        await fc.stop()


async def test_restart_loses_queue_and_history_and_keeps_client_prompt_id():
    fc = FakeComfy(FakeComfyState(fault=Fault.ZOMBIE))
    base = await fc.start()
    try:
        async with aiohttp.ClientSession() as s:
            pid = str(uuid.uuid4())
            r = await s.post(f"{base}/prompt", json={"prompt": _GRAPH, "prompt_id": pid})
            assert (await r.json())["prompt_id"] == pid
            await asyncio.sleep(0.1)
            await fc.restart()
            q = await (await s.get(f"{base}/queue")).json()
            assert q == {"queue_running": [], "queue_pending": []}
            assert await (await s.get(f"{base}/history/{pid}")).json() == {}
            r = await s.post(f"{base}/prompt", json={"prompt": _GRAPH, "prompt_id": "not-a-uuid"})
            assert r.status == 400
    finally:
        await fc.stop()


async def test_race_switches():
    fc = FakeComfy(FakeComfyState(emit_before_response=True, step_delay=0.0))
    base = await fc.start()
    try:
        async with aiohttp.ClientSession() as s:
            r = await s.post(f"{base}/prompt", json={"prompt": _GRAPH})
            pid = (await r.json())["prompt_id"]
            assert pid in await (await s.get(f"{base}/history/{pid}")).json()  # done before the reply
            fc.state.emit_before_response = False
            fc.state.queue_then_drop_response = True
            with pytest.raises(aiohttp.ClientError):
                await s.post(f"{base}/prompt", json={"prompt": _GRAPH})
            assert fc.state.submitted_count == 2  # queued even though the reply was lost
    finally:
        await fc.stop()


async def test_object_info_and_argv():
    fc = FakeComfy(FakeComfyState(argv=["main.py", "--cache-none"]))
    base = await fc.start()
    try:
        async with aiohttp.ClientSession() as s:
            info = await (await s.get(f"{base}/object_info")).json()
            assert info["PreviewImage"]["output_node"] and not info["EmptyImage"]["output_node"]
            stats = await (await s.get(f"{base}/system_stats")).json()
            assert stats["system"]["argv"] == ["main.py", "--cache-none"]
    finally:
        await fc.stop()


@pytest.mark.parametrize("fault,end", [(Fault.NONE, "execution_success"), (Fault.NODE_ERROR, "execution_error")])
async def test_history_entry_comes_after_the_end_event_and_before_executing_none(fault, end):
    """ComfyUI's order: end event, clean-up, task_done() (queue to history in
    one step), then `executing` with node None."""
    fc = FakeComfy(FakeComfyState(fault=fault, step_delay=0.0, history_delay=0.2))
    base = await fc.start()
    try:
        async with aiohttp.ClientSession() as s, s.ws_connect(f"{base}/ws?clientId=c") as ws:
            pid = str(uuid.uuid4())
            await s.post(f"{base}/prompt", json={"prompt": _GRAPH, "prompt_id": pid, "client_id": "c"})

            async def in_queue_and_history() -> tuple[bool, bool]:
                running = (await (await s.get(f"{base}/queue")).json())["queue_running"]
                return bool(running), pid in await (await s.get(f"{base}/history/{pid}")).json()

            while (await ws.receive_json(timeout=5))["type"] != end:
                pass
            assert await in_queue_and_history() == (True, False)
            event = await ws.receive_json(timeout=5)
            assert event == {"type": "executing", "data": {"node": None, "prompt_id": pid}}
            assert await in_queue_and_history() == (False, True)
    finally:
        await fc.stop()
