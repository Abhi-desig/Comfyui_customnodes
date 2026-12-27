"""ComfyPort implementation talking to a real (or FakeComfy) ComfyUI server.

Two things make ComfyUI's HTTP+WS API easy to get subtly wrong, and both are
load-bearing here:

  * A prompt's events are sent with broadcast=False — they only reach the
    websocket connection whose `clientId` matches the `client_id` the prompt
    was submitted with. Get that mismatched (or reconnect without keeping the
    same id) and the end of a job goes unnoticed.
  * `execution_success` goes out before `/history/{prompt_id}` has the entry.
    So events only wake the waiting `await_outcome`; the outcome itself is
    always read from history.
  * The websocket *will* drop. A batch runs for hours; a reconnect must not
    lose track of prompts already in flight, so it wakes every waiter to ask.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import json
import uuid
from collections.abc import AsyncIterator, Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple

import aiohttp
import stamina

from ..models import ExecutionError, JobOutcome

# --------------------------------------------------------------------- errors


class ComfyValidationError(RuntimeError):
    """ComfyUI rejected the graph itself: POST /prompt answered HTTP 400, or
    200 with non-empty `node_errors` (queued minus some outputs). Not a
    transient failure; retrying the same graph will not help."""


# How often await_outcome checks that ComfyUI still knows the prompt.
_LOST_CHECK_S = 60.0

_END_EVENTS = ("execution_success", "execution_error", "execution_interrupted")

# ---------------------------------------------------------------- pure helpers


def graph_hash(graph: dict[str, Any]) -> str:
    """Stable hash of an API-format graph's structure.

    Used by `Asset.job_key` (see models.py) so the same graph shape always
    contributes the same component to the job key, independent of dict
    ordering.
    """
    payload = json.dumps(graph, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def validate_filename_prefix(filename_prefix: str) -> str:
    """Reject anything that could make ComfyUI's `SaveImage` write outside its
    own output directory.

    `filename_prefix` is joined against ComfyUI's output dir server-side, so a
    prefix carrying a path separator or a `..` component is a path-traversal
    primitive. It is also what startup reconciliation globs for on disk, and a
    key with a separator in it silently lands in a subdirectory the glob never
    looks at. Both reasons say the same thing: keep it a flat, relative name.
    """
    if not filename_prefix:
        raise ValueError("filename_prefix must not be empty")
    if "/" in filename_prefix or "\\" in filename_prefix or "\x00" in filename_prefix:
        raise ValueError(f"filename_prefix must not contain a path separator: {filename_prefix!r}")
    if ".." in filename_prefix:
        raise ValueError(f"filename_prefix must not contain '..': {filename_prefix!r}")
    if Path(filename_prefix).is_absolute():
        raise ValueError(f"filename_prefix must be relative: {filename_prefix!r}")
    return filename_prefix


# Where ComfyUI's own nodes (nodes.py, comfy_extras/nodes_custom_sampler.py) keep a noise seed.
_SEED_INPUTS = {
    "KSampler": "seed", "KSamplerAdvanced": "noise_seed", "SamplerCustom": "noise_seed", "RandomNoise": "noise_seed",
}


# The input that leads each core sampler to its positive conditioning.
_SAMPLERS = {
    "KSampler": "positive", "KSamplerAdvanced": "positive", "SamplerCustom": "positive",
    "SamplerCustomAdvanced": "guider",
}


def _links(node: dict[str, Any]) -> dict[str, str]:
    """Input name -> id of the node it is linked to."""
    return {name: str(v[0]) for name, v in (node.get("inputs") or {}).items() if isinstance(v, list) and v}


def _all_sources(node: dict[str, Any]) -> list[str]:
    return list(_links(node).values())


def _upstream(
    graph: dict[str, Any], start: Iterable[str | None], sources: Callable[[dict[str, Any]], list[str]] = _all_sources
) -> list[str]:
    queue, seen = list(start), []
    for node_id in queue:  # grows while we walk
        node = graph.get(node_id)
        if node_id not in seen and isinstance(node, dict) and node.get("class_type"):
            seen.append(node_id)
            queue += sources(node)
    return seen


def used_nodes(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The nodes that lead to a saved image, in file order: a leftover sampler
    never runs. Only ComfyUI knows which custom nodes are outputs, so: every
    class named "...Save...", or without one, whatever nothing else uses."""
    nodes = {i: n for i, n in graph.items() if isinstance(n, dict) and n.get("class_type")}
    linked = {i for n in nodes.values() for i in _all_sources(n)}
    outputs = [i for i, n in nodes.items() if "save" in n["class_type"].lower()] or [
        i for i, n in nodes.items() if i not in linked and n["class_type"] not in {**_SEED_INPUTS, **_SAMPLERS}
    ]
    used = set(_upstream(graph, outputs))
    return {i: n for i, n in nodes.items() if i in used}


def seed_inputs(graph: dict[str, Any]) -> list[tuple[str, str]]:
    """(node id, input name) of every seed that changes the image: each core
    node with one that leads to a saved image. `add_noise` off (a refiner)
    counts too, because ancestral and SDE samplers draw from the seed anyway.

    Setting them, `patch_graph` writes the number into the node itself, also
    over a link to another node. All of them change, so it doesn't matter which
    sampler makes the saved image. The first in the file that adds noise gets
    exactly the asked seed; inputs that were equal (or linked to the same node)
    stay equal, and different ones stay different, because the same noise twice
    can spoil a second pass.

    shortcut: custom samplers are not known here; add them to `_SEED_INPUTS`
    once a real workflow needs one."""
    seeded = [(i, n) for i, n in used_nodes(graph).items() if n["class_type"] in _SEED_INPUTS]
    seeded.sort(key=lambda item: (item[1].get("inputs") or {}).get("add_noise") in ("disable", False))
    return [(i, _SEED_INPUTS[n["class_type"]]) for i, n in seeded]


# Core text encoders (nodes.py, comfy_extras/nodes_{clip_sdxl,flux,sd3}.py) and their text inputs.
_TEXT_INPUTS = {
    "CLIPTextEncode": ("text",), "CLIPTextEncodeSDXL": ("text_g", "text_l"), "CLIPTextEncodeSDXLRefiner": ("text",),
    "CLIPTextEncodeFlux": ("clip_l", "t5xxl"), "CLIPTextEncodeSD3": ("clip_l", "clip_g", "t5xxl"),
}

# What a node titled "prompt" may be. A core text box can feed any custom node.
_PROMPT_INPUTS = {**_TEXT_INPUTS, "PrimitiveString": ("value",), "PrimitiveStringMultiline": ("value",)}


def _conditioning_sources(node: dict[str, Any]) -> list[str]:
    if node["class_type"] in _TEXT_INPUTS or node["class_type"] in _SAMPLERS:
        return []  # found it, or walked into another sampler's image
    links = _links(node)
    if "positive" in links:  # a node carrying both sides (ControlNet, CFGGuider): stay on this one
        return [links["positive"]]
    return [i for name, i in links.items() if "neg" not in name.lower()]


def positive_text_nodes(graph: dict[str, Any]) -> list[str]:
    """The nodes holding the workflow's positive prompt, or [] when that isn't
    certain: then nothing may be overwritten, since the wrong node could be the
    negative prompt.

    Nodes the user titled "prompt" win, and then only those get it (ComfyUI's API
    export keeps titles in `_meta`, and the server ignores them). Otherwise it is
    the text behind the sampler that starts the image (none of its latent comes
    from another sampler), plus every later sampler's encoder holding only that
    text or a part of its inputs, such as an SDXL refiner's. A later pass with its
    own text, or a blank one, keeps it. Two different texts, combined or in
    parallel, are not certain.
    """
    used = used_nodes(graph)
    titled = [
        i for i, n in used.items()
        if n["class_type"] in _PROMPT_INPUTS and str((n.get("_meta") or {}).get("title")).strip().lower() == "prompt"
    ]
    if titled:
        return titled
    samplers = {i: n for i, n in used.items() if n["class_type"] in _SAMPLERS}

    def texts(node_id: str) -> set[str]:
        node = graph[node_id]
        return {str((node.get("inputs") or {}).get(name)) for name in _TEXT_INPUTS[node["class_type"]]}

    encoders = {
        i: [e for e in _upstream(graph, [_links(n).get(_SAMPLERS[n["class_type"]])], _conditioning_sources)
            if graph[e]["class_type"] in _TEXT_INPUTS]
        for i, n in samplers.items()
    }
    first = [
        i for i, n in samplers.items()
        if samplers.keys().isdisjoint(_upstream(graph, [_links(n).get("latent_image")]))
    ]
    main = [e for i in first for e in encoders[i]]
    if not all(encoders[i] for i in first) or any(texts(e) != texts(main[0]) for e in main):
        return []
    return list(dict.fromkeys(
        e for found in encoders.values() for e in found
        if main and (texts(e) == texts(main[0]) or {""} != texts(e) <= texts(main[0]))
    ))


def patch_graph(
    graph: dict[str, Any],
    *,
    seed: int | None = None,
    prompt_text: str | None = None,
    filename_prefix: str | None = None,
    filename_prefix_node: str | None = None,
) -> dict[str, Any]:
    """Return a patched deep copy of an API-format graph. Never mutates `graph`.

    Each of `seed` / `prompt_text` / `filename_prefix` is applied only when
    given (None = leave alone). `seed_inputs` and `positive_text_nodes` say
    where the first two go; the prompt fills every text input of its nodes.

    `filename_prefix` is the exception: it is applied to EVERY `SaveImage`
    node (unless `filename_prefix_node` names one explicitly). A graph that
    saves more than one image would otherwise leave the second `SaveImage`
    writing under whatever prefix the workflow author baked in, which both
    collides across assets and hides that output from reconciliation's
    job_key glob. It is validated by `validate_filename_prefix` first.
    """
    patched = copy.deepcopy(graph)

    def _targets(class_type: str, override: str | None) -> list[dict[str, Any]]:
        if override is not None:
            node = patched.get(override)
            return [node] if isinstance(node, dict) else []
        return [
            node
            for node in patched.values()
            if isinstance(node, dict) and node.get("class_type") == class_type
        ]

    if seed is not None:
        originals: list[Any] = []
        for node_id, name in seed_inputs(patched):
            inputs = patched[node_id].setdefault("inputs", {})
            original = inputs.get(name)
            if original not in originals:
                originals.append(original)
            inputs[name] = seed + originals.index(original)

    if prompt_text is not None:
        for node_id in positive_text_nodes(patched):
            node = patched[node_id]
            node.setdefault("inputs", {}).update(dict.fromkeys(_PROMPT_INPUTS[node["class_type"]], prompt_text))

    if filename_prefix is not None:
        validate_filename_prefix(filename_prefix)
        for node in _targets("SaveImage", filename_prefix_node):
            node.setdefault("inputs", {})["filename_prefix"] = filename_prefix

    return patched


def strip_preview_header(frame: bytes) -> tuple[int, bytes]:
    """ComfyUI preview frames are a 4-byte big-endian type header (1=JPEG,
    2=PNG) followed by the encoded image. We only need to not choke on them,
    but split it out as a pure function so the framing logic is testable
    without a live socket."""
    if len(frame) < 4:
        return (0, frame)
    frame_type = int.from_bytes(frame[:4], "big")
    return (frame_type, frame[4:])


def outcome_from_history(prompt_id: str, entry: dict[str, Any]) -> JobOutcome:
    """The one reading of a `/history/{prompt_id}` entry, for the adapter and
    for startup reconciliation alike, so a failure keeps its real exception_type."""
    status = entry.get("status") or {}
    output_paths = _extract_output_paths(entry.get("outputs") or {})
    gpu_seconds = _execution_seconds(status.get("messages"))
    if status.get("status_str") == "success":
        return JobOutcome(prompt_id=prompt_id, succeeded=True, output_paths=output_paths, gpu_seconds=gpu_seconds)
    error = _error_from_history_messages(prompt_id, status.get("messages"))
    return JobOutcome(
        prompt_id=prompt_id, succeeded=False, output_paths=output_paths, error=error, gpu_seconds=gpu_seconds
    )


def _execution_seconds(messages: list[Any] | None) -> float | None:
    """Time ComfyUI spent running the prompt, from its `(event, data)` status
    messages (`timestamp` in epoch ms). None when either end is missing or the clock stepped back."""
    stamps = {
        msg[0]: msg[1].get("timestamp")
        for msg in messages or []
        if isinstance(msg, (list, tuple)) and len(msg) == 2 and isinstance(msg[1], dict)
    }
    start = stamps.get("execution_start")
    end = next((stamps[e] for e in _END_EVENTS if e in stamps), None)
    if start is None or end is None or end < start:
        return None
    return (end - start) / 1000.0


def _error_from_history_messages(prompt_id: str, messages: list[Any] | None) -> ExecutionError:
    for msg in messages or []:
        if isinstance(msg, (list, tuple)) and len(msg) == 2 and msg[0] == "execution_error":
            data = msg[1] if isinstance(msg[1], dict) else {}
            return ExecutionError(
                prompt_id=prompt_id,
                node_id=data.get("node_id"),
                node_type=data.get("node_type"),
                exception_message=data.get("exception_message", ""),
                exception_type=data.get("exception_type", ""),
                traceback=data.get("traceback", []) or [],
            )
    # No detailed message survived -- surface that the job failed rather
    # than silently reporting success.
    return ExecutionError(prompt_id=prompt_id, exception_message="execution failed; no detail in history")


def _extract_output_paths(outputs: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for node_output in (outputs or {}).values():
        for image in node_output.get("images", []) or []:
            subfolder = image.get("subfolder") or ""
            filename = image.get("filename", "")
            paths.append(f"{subfolder}/{filename}" if subfolder else filename)
    return paths


class QueueEntry(NamedTuple):
    """ComfyUI's `/queue` returns arrays of *tuples*
    `(number, prompt_id, prompt, extra_data, outputs_to_execute)`, not dicts."""

    number: float
    prompt_id: str
    prompt: dict[str, Any]
    extra_data: dict[str, Any]
    outputs_to_execute: list[Any]


def _parse_queue_entries(raw: list[Any]) -> list[QueueEntry]:
    """Defensive: skip anything that isn't shaped like the tuple we expect
    rather than raising, since this feeds the lost-prompt check and a
    malformed entry shouldn't take the whole read down."""
    entries: list[QueueEntry] = []
    for item in raw:
        if not isinstance(item, (list, tuple)):
            continue
        entries.append(
            QueueEntry(
                number=item[0] if len(item) > 0 else 0.0,
                prompt_id=item[1] if len(item) > 1 else "",
                prompt=item[2] if len(item) > 2 else {},
                extra_data=item[3] if len(item) > 3 else {},
                outputs_to_execute=item[4] if len(item) > 4 else [],
            )
        )
    return entries


def _is_transient_http_error(exc: BaseException) -> bool:
    """Retry connection failures and 5xx; never retry a 4xx (that graph, or
    that request, will not start working the second time)."""
    if isinstance(exc, (aiohttp.ClientConnectionError, asyncio.TimeoutError, aiohttp.ServerTimeoutError)):
        return True
    if isinstance(exc, aiohttp.ClientResponseError):
        return exc.status >= 500
    return False


# ------------------------------------------------------------------ the port


class ComfyHTTP:
    """Talks to one ComfyUI server over HTTP + a single reconnecting websocket."""

    def __init__(
        self,
        base_url: str,
        *,
        session: aiohttp.ClientSession | None = None,
        client_id: str | None = None,
        ws_backoff_initial: float = 0.5,
        ws_backoff_max: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # Generated once per controller instance and reused for both POST
        # /prompt and the ws connection — see module docstring.
        self.client_id = client_id or uuid.uuid4().hex

        self._session = session
        self._owns_session = session is None
        self._ws_backoff_initial = ws_backoff_initial
        self._ws_backoff_max = ws_backoff_max

        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._ws_task: asyncio.Task[None] | None = None
        self._connected_once = asyncio.Event()
        self._closed = False

        # Event fan-out for events() consumers.
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []

        # Per unfinished prompt_id: set when it is worth asking ComfyUI how it ended.
        self._waiters: dict[str, asyncio.Event] = {}

    # ------------------------------------------------------------- lifecycle

    async def close(self) -> None:
        self._closed = True
        if self._ws_task is not None:
            self._ws_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ws_task
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    def _ensure_reader_started(self) -> None:
        if self._ws_task is None or self._ws_task.done():
            self._ws_task = asyncio.create_task(self._ws_reader_loop())

    async def _wait_connected(self, timeout: float = 10.0) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._connected_once.wait(), timeout=timeout)

    # ------------------------------------------------------------- HTTP calls

    @stamina.retry(on=_is_transient_http_error, attempts=4, wait_initial=0.2, wait_max=2.0, timeout=10)
    async def _get_json(self, path: str) -> dict[str, Any]:
        session = await self._ensure_session()
        async with session.get(f"{self.base_url}{path}", timeout=aiohttp.ClientTimeout(total=10)) as resp:
            resp.raise_for_status()
            return await resp.json()

    @stamina.retry(on=_is_transient_http_error, attempts=4, wait_initial=0.2, wait_max=2.0, timeout=10)
    async def _post_json(self, path: str, payload: dict[str, Any] | None) -> dict[str, Any] | None:
        session = await self._ensure_session()
        async with session.post(
            f"{self.base_url}{path}", json=payload, timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            resp.raise_for_status()
            if resp.content_type == "application/json":
                return await resp.json()
            return None

    # Only a request that never left is safe to send again blind; see submit() for the rest.
    @stamina.retry(on=aiohttp.ClientConnectorError, attempts=4, wait_initial=0.2, wait_max=2.0, timeout=10)
    async def _post_prompt(self, payload: dict[str, Any]) -> dict[str, Any]:
        session = await self._ensure_session()
        async with session.post(
            f"{self.base_url}/prompt", json=payload, timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status == 400:  # ComfyUI refused the graph; the body says why
                raise ComfyValidationError(f"ComfyUI rejected the graph: {await resp.text()}")
            resp.raise_for_status()
            return await resp.json()

    # ------------------------------------------------------------- ComfyPort

    async def submit(self, graph: dict[str, Any], job_key: str, front: bool = False) -> str:
        # filename_prefix is forced from job_key (not left to whatever the
        # graph already had) so startup reconciliation can find this job's
        # outputs on disk even if the prompt_id itself was never recorded.
        patched = patch_graph(graph, filename_prefix=job_key)

        self._ensure_reader_started()
        await self._wait_connected()  # avoid racing our own execution_start

        # Our own id, so a lost reply can be looked up instead of queued twice.
        prompt_id = str(uuid.uuid4())
        payload = {"client_id": self.client_id, "prompt": patched, "front": front, "prompt_id": prompt_id}
        try:
            data = await self._post_prompt(payload)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            # The reply was lost, maybe not the request. shortcut: a POST still being
            # handled server-side reads as unknown and is sent again; fine while
            # /prompt answers in well under the 10 s timeout.
            if prompt_id in await self.queue_ids() or await self.history(prompt_id) is not None:
                data = {"prompt_id": prompt_id}
            else:
                data = await self._post_prompt(payload)  # once, same id
        if str(data.get("prompt_id")) != prompt_id:
            # Otherwise every job would later look lost: we would wait on an id it never used.
            # It is already queued under ComfyUI's own id: stop it, or every retry runs it again.
            with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError):
                await self.interrupt(str(data.get("prompt_id")))
            raise RuntimeError(
                f"ComfyUI ignored our prompt_id (sent {prompt_id}, got {data.get('prompt_id')}) -- pin a newer ComfyUI"
            )
        node_errors = data.get("node_errors") or {}
        if node_errors:
            # Queued with some outputs dropped, and often already running: stop it,
            # it is not the job we asked for.
            with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError):
                await self.interrupt(prompt_id)
            raise ComfyValidationError(f"ComfyUI rejected part of the graph: {node_errors}")

        self._waiters.setdefault(prompt_id, asyncio.Event())
        return prompt_id

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        self._ensure_reader_started()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            with contextlib.suppress(ValueError):
                self._subscribers.remove(queue)

    async def await_outcome(self, prompt_id: str, timeout: float) -> JobOutcome:
        self._ensure_reader_started()

        waiter = self._waiters.setdefault(prompt_id, asyncio.Event())
        # Every exit path — resolved, timed out or cancelled — must drop the
        # waiter, or a batch that runs for hours grows the dict without bound.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        try:
            while True:
                # Unwoken, ask anyway: an event was missed, or a restart emptied the queue.
                with contextlib.suppress(asyncio.TimeoutError):
                    slice_s = max(0.0, min(_LOST_CHECK_S, deadline - loop.time()))
                    await asyncio.wait_for(waiter.wait(), timeout=slice_s)
                waiter.clear()
                found = await self._finished_or_lost(prompt_id)
                if found is not None:
                    return found
                if loop.time() >= deadline:
                    raise asyncio.TimeoutError
        finally:
            self._waiters.pop(prompt_id, None)

    async def queue_ids(self) -> set[str]:
        """prompt_ids ComfyUI holds right now, running or pending."""
        data = await self._get_json("/queue")
        entries = _parse_queue_entries(data.get("queue_running", [])) + _parse_queue_entries(
            data.get("queue_pending", [])
        )
        return {e.prompt_id for e in entries}

    async def _finished_or_lost(self, prompt_id: str) -> JobOutcome | None:
        """The outcome from history; a PromptLost failure when ComfyUI knows
        nothing of the prompt (its queue and history are in memory only, so a
        restart forgets them); None while it is still queued or ComfyUI is down."""
        try:
            # Queue first: a prompt only moves queue -> history (in one step,
            # under ComfyUI's lock), so once it is not queued, history alone
            # decides. The other order races.
            if prompt_id in await self.queue_ids():
                return None
            entry = await self.history(prompt_id)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None
        if entry is not None:
            return outcome_from_history(prompt_id, entry)
        return JobOutcome(
            prompt_id=prompt_id,
            succeeded=False,
            error=ExecutionError(
                prompt_id=prompt_id,
                exception_type="PromptLost",
                exception_message="ComfyUI no longer knows this prompt (restarted?)",
            ),
        )

    async def history(self, prompt_id: str) -> dict[str, Any] | None:
        data = await self._get_json(f"/history/{prompt_id}")
        return data.get(prompt_id)

    async def is_responding(self) -> bool:
        """HTTP liveness only — NOT a worker-liveness signal. ComfyUI keeps
        answering /system_stats with 200 straight through a zombie worker
        (#16312); use HealthVerdict / the canary for real liveness."""
        try:
            await self._get_json("/system_stats")
            return True
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    async def free(self, unload_models: bool = True, free_memory: bool = True) -> None:
        await self._post_json("/free", {"unload_models": unload_models, "free_memory": free_memory})

    async def interrupt(self, prompt_id: str | None = None) -> None:
        payload = {"prompt_id": prompt_id} if prompt_id else None
        await self._post_json("/interrupt", payload)
        if prompt_id:  # /interrupt only stops it while running; a queued one must be deleted
            await self._post_json("/queue", {"delete": [prompt_id]})

    # --------------------------------------------------------------- ws loop

    async def _ws_reader_loop(self) -> None:
        ws_url = self._ws_url()
        backoff = self._ws_backoff_initial
        while not self._closed:
            try:
                session = await self._ensure_session()
                async with session.ws_connect(
                    ws_url, timeout=aiohttp.ClientWSTimeout(ws_close=10)
                ) as ws:
                    self._ws = ws
                    backoff = self._ws_backoff_initial
                    self._connected_once.set()
                    # Prompts may have finished, or been lost in a restart,
                    # while we were disconnected: have every waiter ask now.
                    for waiter in self._waiters.values():
                        waiter.set()

                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                event = json.loads(msg.data)
                            except json.JSONDecodeError:
                                continue
                            self._dispatch_event(event)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            # Preview frame — strip the header and move on;
                            # must never break the text-event loop.
                            strip_preview_header(msg.data)
                        elif msg.type in (
                            aiohttp.WSMsgType.ERROR,
                            aiohttp.WSMsgType.CLOSE,
                            aiohttp.WSMsgType.CLOSED,
                        ):
                            break
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # dropped connection; fall through to backoff + retry
            finally:
                self._ws = None
                self._connected_once.clear()

            if self._closed:
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self._ws_backoff_max)

    def _ws_url(self) -> str:
        scheme = "wss" if self.base_url.startswith("https://") else "ws"
        host = self.base_url.split("://", 1)[-1]
        return f"{scheme}://{host}/ws?clientId={self.client_id}"

    def _dispatch_event(self, event: dict[str, Any]) -> None:
        for queue in list(self._subscribers):
            queue.put_nowait(event)

        # `executing` with no node is the one event ComfyUI sends after it wrote
        # the history entry, for every kind of outcome. execution_success/_error/
        # _interrupted come before it, when history has no outputs to read yet.
        data = event.get("data") or {}
        if event.get("type") == "executing" and data.get("node") is None and data.get("prompt_id"):
            self._waiters.setdefault(data["prompt_id"], asyncio.Event()).set()
