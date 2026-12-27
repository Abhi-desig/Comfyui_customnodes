"""A fake ComfyUI server with failure injection.

The highest-leverage file in the project: it lets every other module be built and
tested in parallel, at full speed, on a laptop with no GPU.

Faithful to the real server where it matters:
  * `execution_error` is sent only to the submitting client_id (broadcast=False)
  * `/queue` returns arrays of *tuples*, not dicts
  * `/free` sets flags consumed between jobs; it is not synchronous
  * `front=True` jumps the queue
  * the ZOMBIE fault keeps HTTP answering 200 while nothing ever executes,
    exactly as issue #16312 behaves
  * `/prompt` validates like the real server: unknown node types and graphs
    with no output node are rejected with HTTP 400 and an EMPTY node_errors
  * queue and history live in memory, so `restart()` loses them
  * a job's end event goes out first; a moment later it moves from the queue to
    history in one step, and only then does `executing` with node None follow
"""

from __future__ import annotations

import asyncio
import base64
import enum
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

# Smallest valid PNG: 1x1, fully transparent. Decodable by Pillow.
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


# Node types this fake "has installed", and which of them are output nodes.
# Real ComfyUI refuses anything else with error.type "missing_node_type".
KNOWN_NODES: dict[str, bool] = {
    "CheckpointLoaderSimple": False, "CLIPTextEncode": False, "KSampler": False,
    "EmptyLatentImage": False, "VAEDecode": False, "LoadImage": False, "EmptyImage": False,
    "SaveImage": True, "PreviewImage": True,
}


class Fault(str, enum.Enum):
    NONE = "none"
    ZOMBIE = "zombie"          # #16312: HTTP fine, worker thread dead, no WS events ever
    NODE_ERROR = "node_error"  # ordinary per-node failure -> execution_error
    OOM = "oom"                # caught per-node upstream: FAILURE, worker SURVIVES
    MISSING_FILE = "missing_file"   # permanent error
    SILENT_MIDWAY = "silent_midway"  # emits some progress then stops (hang, not death)
    SLOW = "slow"              # legitimately long job — the watchdog must NOT restart this


@dataclass
class _Job:
    prompt_id: str
    client_id: str
    graph: dict[str, Any]
    number: float


@dataclass
class FakeComfyState:
    """Test-facing control surface."""

    fault: Fault = Fault.NONE
    fault_after_n_jobs: int = 0
    slow_seconds: float = 30.0
    step_delay: float = 0.01
    history_delay: float = 0.02  # from a job's end event to its history entry
    # When set, actually write the PNG that `/history` claims exists. Real
    # ComfyUI does, and the controller verifies the file is readable before
    # judging -- a fake that only reports filenames lets that check pass
    # vacuously. Left None by default so existing callers are unaffected.
    output_dir: Path | None = None
    executed_count: int = 0
    submitted_count: int = 0
    free_calls: list[dict[str, bool]] = field(default_factory=list)
    interrupted: list[str] = field(default_factory=list)
    # Set to a node_errors dict to make the next submit fail input validation.
    reject_node_errors: dict[str, Any] | None = None
    # Race switches: run the whole job before answering the POST (M5), or
    # queue the job and then drop the connection without answering (M2).
    emit_before_response: bool = False
    queue_then_drop_response: bool = False
    argv: list[str] = field(default_factory=lambda: ["main.py"])

    def fault_active(self) -> bool:
        return self.fault is not Fault.NONE and self.submitted_count > self.fault_after_n_jobs


class FakeComfy:
    def __init__(self, state: FakeComfyState | None = None) -> None:
        self.state = state or FakeComfyState()
        self._queue: list[_Job] = []
        self._running: _Job | None = None
        self._history: dict[str, dict[str, Any]] = {}
        self._sockets: dict[str, web.WebSocketResponse] = {}
        self._number = 0.0
        self._worker: asyncio.Task[None] | None = None
        self._runner: web.AppRunner | None = None
        self.port = 0

    # ------------------------------------------------------------------ lifecycle

    async def start(self, port: int = 0) -> str:
        app = web.Application()
        app.router.add_post("/prompt", self._post_prompt)
        app.router.add_get("/queue", self._get_queue)
        app.router.add_post("/queue", self._post_queue)
        app.router.add_get("/history", self._get_history)
        app.router.add_get("/history/{prompt_id}", self._get_history_one)
        app.router.add_post("/free", self._post_free)
        app.router.add_post("/interrupt", self._post_interrupt)
        app.router.add_get("/system_stats", self._system_stats)
        app.router.add_get("/object_info", self._object_info)
        app.router.add_get("/ws", self._ws)

        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self._worker = asyncio.create_task(self._prompt_worker())
        return f"http://127.0.0.1:{self.port}"

    async def stop(self) -> None:
        if self._worker:
            self._worker.cancel()
        if self._runner:
            await self._runner.cleanup()

    async def restart(self) -> None:
        """What a real ComfyUI restart does to clients: the in-memory queue and
        history are gone, every WebSocket drops, and the worker starts fresh."""
        if self._worker:
            self._worker.cancel()
        self._queue.clear()
        self._running = None
        self._history.clear()
        for ws in list(self._sockets.values()):
            await ws.close()
        self._sockets.clear()
        self.state.fault = Fault.NONE
        self._worker = asyncio.create_task(self._prompt_worker())

    # ------------------------------------------------------------------- ws plumbing

    async def _send(self, event: str, data: dict[str, Any], client_id: str | None) -> None:
        """client_id=None broadcasts. Real ComfyUI sends execution_error with
        broadcast=False, so it reaches only the submitting client."""
        msg = json.dumps({"type": event, "data": data})
        targets = (
            [self._sockets[client_id]] if client_id and client_id in self._sockets
            else (list(self._sockets.values()) if client_id is None else [])
        )
        for ws in targets:
            if not ws.closed:
                await ws.send_str(msg)

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        sid = request.rel_url.query.get("clientId") or uuid.uuid4().hex
        self._sockets[sid] = ws
        await ws.send_str(
            json.dumps({"type": "status",
                        "data": {"status": {"exec_info": {"queue_remaining": len(self._queue)}},
                                 "sid": sid}})
        )
        async for msg in ws:
            if msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                break
        self._sockets.pop(sid, None)
        return ws

    # ---------------------------------------------------------------------- routes

    @staticmethod
    def _reject(kind: str, message: str, node_errors: dict[str, Any] | None = None) -> web.Response:
        # Same body shape as ComfyUI's server.py post_prompt on a failed validate_prompt.
        return web.json_response(
            {"error": {"type": kind, "message": message, "details": "", "extra_info": {}},
             "node_errors": node_errors or {}},
            status=400)

    def _validate(self, graph: Any) -> web.Response | None:
        if not isinstance(graph, dict) or not graph:
            return self._reject("no_prompt", "No prompt provided")
        for node in graph.values():
            if not isinstance(node, dict) or "class_type" not in node:
                return self._reject("invalid_prompt", "a node is missing the class_type property")
            if node["class_type"] not in KNOWN_NODES:
                return self._reject("missing_node_type", f"Node '{node['class_type']}' not found")
        if not any(KNOWN_NODES[n["class_type"]] for n in graph.values()):
            return self._reject("prompt_no_outputs", "Prompt has no outputs")
        if self.state.reject_node_errors is not None:
            errors, self.state.reject_node_errors = self.state.reject_node_errors, None
            return self._reject("prompt_outputs_failed_validation",
                                "Prompt outputs failed validation", errors)
        return None

    async def _post_prompt(self, request: web.Request) -> web.Response:
        body = await request.json()
        graph = body.get("prompt")
        rejected = self._validate(graph)
        if rejected is not None:
            return rejected
        prompt_id = body.get("prompt_id") or uuid.uuid4().hex
        try:
            uuid.UUID(str(prompt_id))
        except ValueError:
            return web.json_response({"error": "prompt_id must be a valid UUID"}, status=400)
        self._number += 1
        number = -self._number if body.get("front") else self._number
        job = _Job(str(prompt_id), body.get("client_id", ""), graph, number)
        self.state.submitted_count += 1
        if self.state.emit_before_response:
            await self._execute(job)
            await asyncio.sleep(0.05)  # so the client really reads the events before the reply
        else:
            # A zombie still accepts jobs into the queue and returns 200. That is the bug.
            self._queue.append(job)
            self._queue.sort(key=lambda j: j.number)
        if self.state.queue_then_drop_response:
            self.state.queue_then_drop_response = False
            assert request.transport is not None
            request.transport.close()
            raise web.HTTPInternalServerError()  # never reaches the client: the socket is gone
        return web.json_response({"prompt_id": job.prompt_id, "number": number, "node_errors": {}})

    async def _object_info(self, request: web.Request) -> web.Response:
        return web.json_response({name: {"name": name, "output_node": out, "input": {"required": {}}}
                                  for name, out in KNOWN_NODES.items()})

    async def _get_queue(self, request: web.Request) -> web.Response:
        def tup(j: _Job) -> list[Any]:
            return [j.number, j.prompt_id, j.graph, {}, []]
        running = [tup(self._running)] if self._running else []
        return web.json_response({"queue_running": running,
                                  "queue_pending": [tup(j) for j in self._queue]})

    async def _post_queue(self, request: web.Request) -> web.Response:
        body = await request.json()
        if body.get("clear"):
            self._queue.clear()
        for pid in body.get("delete", []):
            self._queue = [j for j in self._queue if j.prompt_id != pid]
        return web.Response(status=200)

    async def _get_history(self, request: web.Request) -> web.Response:
        return web.json_response(self._history)

    async def _get_history_one(self, request: web.Request) -> web.Response:
        pid = request.match_info["prompt_id"]
        return web.json_response({pid: self._history[pid]} if pid in self._history else {})

    async def _post_free(self, request: web.Request) -> web.Response:
        self.state.free_calls.append(await request.json())
        return web.Response(status=200)

    async def _post_interrupt(self, request: web.Request) -> web.Response:
        try:
            pid = (await request.json()).get("prompt_id")
        except Exception:
            pid = None
        self.state.interrupted.append(pid or "*")
        return web.Response(status=200)

    async def _system_stats(self, request: web.Request) -> web.Response:
        # Deliberately keeps answering 200 during a zombie — this is why it must
        # never be used as a health check.
        return web.json_response({"system": {"comfyui_version": "fake", "argv": self.state.argv},
                                  "devices": []})

    # ----------------------------------------------------------------- the worker

    async def _prompt_worker(self) -> None:
        while True:
            if self.state.fault_active() and self.state.fault is Fault.ZOMBIE:
                # Thread is dead. Jobs pile up in queue_running forever, no events.
                if self._running is None and self._queue:
                    self._running = self._queue.pop(0)
                await asyncio.sleep(0.05)
                continue

            if not self._queue:
                await asyncio.sleep(0.01)
                continue

            self._running = self._queue.pop(0)
            try:
                await self._execute(self._running)
            finally:
                self._running = None

    async def _execute(self, job: _Job) -> None:
        cid, pid = job.client_id, job.prompt_id
        fault = self.state.fault if self.state.fault_active() else Fault.NONE
        messages: list[tuple[str, dict[str, Any]]] = []

        async def message(event: str, data: dict[str, Any]) -> None:
            # Real ComfyUI's add_message: one timestamped payload, sent and kept in history.
            data = {**data, "timestamp": int(time.time() * 1000)}
            messages.append((event, data))
            await self._send(event, data, cid)

        async def finish(status: str, outputs: dict[str, Any]) -> None:
            # Real ComfyUI cleans up, then task_done() swaps queue for history under one lock.
            await asyncio.sleep(self.state.history_delay)
            if self._running is job:
                self._running = None
            self._history[pid] = {"prompt": [], "outputs": outputs,
                                  "status": {"status_str": status, "completed": status == "success",
                                             "messages": messages}}
            await self._send("executing", {"node": None, "prompt_id": pid}, cid)

        await message("execution_start", {"prompt_id": pid})
        await self._send("executing", {"node": "1", "prompt_id": pid}, cid)

        if fault is Fault.SILENT_MIDWAY:
            await self._send("progress", {"node": "1", "prompt_id": pid, "value": 3, "max": 20}, cid)
            return  # never completes; job leaves queue_running but nothing follows

        if fault is Fault.SLOW:
            for i in range(20):
                await asyncio.sleep(self.state.slow_seconds / 20)
                await self._send("progress", {"node": "1", "prompt_id": pid,
                                              "value": i + 1, "max": 20}, cid)

        if fault in (Fault.NODE_ERROR, Fault.OOM, Fault.MISSING_FILE):
            err = {
                Fault.NODE_ERROR: ("RuntimeError", "node blew up"),
                # OOM is caught per-node upstream: the prompt fails, worker survives.
                Fault.OOM: ("torch.cuda.OutOfMemoryError", "CUDA out of memory"),
                Fault.MISSING_FILE: ("FileNotFoundError", "No such file or directory: input.png"),
            }[fault]
            payload = {"prompt_id": pid, "node_id": "1", "node_type": "KSampler",
                       "exception_type": err[0], "exception_message": err[1],
                       "traceback": [], "current_inputs": {}, "current_outputs": []}
            await message("execution_error", payload)   # submitting client only
            await finish("error", {})
            return

        if fault is Fault.NONE:
            for i in range(4):
                await asyncio.sleep(self.state.step_delay)
                await self._send("progress", {"node": "1", "prompt_id": pid,
                                              "value": i + 1, "max": 4}, cid)

        prefix = self._filename_prefix(job.graph)
        filename = f"{prefix}_00001_.png"
        self._write_output(filename)
        outputs = {"9": {"images": [{"filename": filename,
                                     "subfolder": "", "type": "output"}]}}
        await self._send("executed", {"node": "9", "output": outputs["9"], "prompt_id": pid}, cid)
        await message("execution_success", {"prompt_id": pid})
        await finish("success", outputs)
        self.state.executed_count += 1

    def _write_output(self, filename: str) -> None:
        """Write a real, decodable 1x1 PNG so the controller's readability
        check (and any prefilter that opens the image) exercises the true
        path rather than passing vacuously."""
        if self.state.output_dir is None:
            return
        out = self.state.output_dir / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_PNG_1X1)

    @staticmethod
    def _filename_prefix(graph: dict[str, Any]) -> str:
        for node in graph.values():
            if isinstance(node, dict):
                p = node.get("inputs", {}).get("filename_prefix")
                if p:
                    return str(p)
        return "ComfyUI"
