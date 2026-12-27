"""HealthSupervisor: owns ComfyUI process lifecycle (satisfies `SupervisorPort`).

Context (issue #16312): a framework-level exception can kill ComfyUI's
background `prompt_worker` thread while the HTTP server keeps answering 200
and `/prompt` keeps accepting jobs into the queue. Nothing ever executes
again. `/system_stats` and even `/queue` stay "fine" throughout, so neither
is a usable health signal on its own -- this module triangulates three
independent signals instead:

  1. WS `progress`/`executing` traffic  -> the worker is doing real work.
  2. GPU utilisation                    -> disambiguates "silent because
     legitimately busy" from "silent because dead".
  3. A `front=True` canary prompt       -> the only signal that can't lie:
     if a trivial prompt that jumps the queue never reaches `executed`,
     the worker is not consuming the queue at all.

Restart discipline exists because restart loops make VRAM fragmentation
worse, not better: hysteresis (never act on one sample), capped exponential
backoff, and a hard intensity ceiling that hands the problem to a human.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import structlog

from .adapters.comfy_http import ComfyValidationError
from .models import HealthVerdict
from .ports import ComfyPort

logger = structlog.get_logger(__name__)

# The cheapest graph real ComfyUI accepts: built-in nodes only, no model, and an
# output node (ComfyUI rejects a graph without one). PreviewImage writes to temp/,
# not output/. The canary only exists to prove the queue is being consumed.
_CANARY_GRAPH: dict[str, Any] = {
    "1": {"class_type": "EmptyImage", "inputs": {"width": 8, "height": 8, "batch_size": 1, "color": 0}},
    "2": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}},
}

# A fresh box clones ComfyUI, then waits up to 90 s for the guard node: allow for both.
_LAUNCH_READY_TIMEOUT_S = 600.0

# WS event types that count as "the worker is alive and doing something".
_PROGRESS_EVENTS = frozenset({"progress", "executing", "executed", "execution_success"})


def _signal_group(pgid: int, sig: int) -> bool:
    """Send `sig` to a process group; False once nothing is left in it."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _nvidia_smi_gpu_util() -> float | None:
    """Default GPU reader. Degrades to None when nvidia-smi is absent (dev
    laptop, CPU-only box, etc.) -- callers must treat None as 'unknown',
    never as 'idle', since silently assuming idle would restart a busy GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        first_line = out.stdout.strip().splitlines()[0]
        return float(first_line)
    except Exception:
        return None


class HealthSupervisor:
    """Implements `SupervisorPort` against a single `ComfyPort` adapter.

    Only depends on the `ComfyPort` protocol (plus the adapter's validation
    error type) so it can be driven against `FakeComfy` or any other adapter.
    """

    def __init__(
        self,
        comfy: ComfyPort,
        *,
        stall_timeout: float = 600.0,
        canary_timeout: float = 30.0,
        hard_ceiling: float = 2700.0,
        gpu_idle_threshold: float = 10.0,
        gpu_util_fn: Callable[[], float | None] | None = _nvidia_smi_gpu_util,
        hysteresis_n: int = 2,
        backoff_base: float = 10.0,
        backoff_cap: float = 300.0,
        intensity_max_restarts: int = 3,
        intensity_window: float = 600.0,
        launch_argv: Sequence[str] | None = None,
        marker_dir: str | Path = ".comfy_supervisor",
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.comfy = comfy

        self.stall_timeout = stall_timeout
        self.canary_timeout = canary_timeout
        self.hard_ceiling = hard_ceiling
        self.gpu_idle_threshold = gpu_idle_threshold
        self.gpu_util_fn = gpu_util_fn

        self.hysteresis_n = hysteresis_n
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.intensity_max_restarts = intensity_max_restarts
        self.intensity_window = intensity_window

        # ops/launch_comfyui.sh already passes --cache-none and --disable-dynamic-vram.
        self.launch_argv = list(launch_argv) if launch_argv is not None else None
        self.marker_dir = Path(marker_dir)

        self._clock = clock
        self._sleep = sleep

        self._last_progress_at = clock()
        self._pump_task: asyncio.Task[None] | None = None

        self._bad_streak = 0
        self._restart_times: list[float] = []  # recent restarts only: drives backoff and the ceiling
        self._restarts_total = 0
        self._held = False
        self._restart_lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None

    # ---------------------------------------------------------- introspection

    @property
    def held(self) -> bool:
        """True once the intensity ceiling is hit or a relaunch fails. In memory only:
        it lasts for this run, and a fresh controller process starts clear."""
        return self._held

    @property
    def restart_count(self) -> int:
        """Every restart this run. Only ever goes up, so a caller comparing two
        readings never misses one (the windowed list can stay the same size)."""
        return self._restarts_total

    async def start(self) -> None:
        """Launch ComfyUI (when `launch_argv` is set) and wait until it answers.

        The controller is the one owner of the ComfyUI process: it starts it
        here, restarts it, and stops it in `aclose()`. Nothing else may start
        one, or a restart would launch a second copy on the same port.
        """
        await self._launch_new_process()

    async def aclose(self) -> None:
        """Stop the event pump and shut down the ComfyUI process we spawned.

        The child is ours: `_launch_new_process` started it, so leaving it
        running after the controller exits strands a process holding the GPU
        and the port, which the next run then cannot bind. A ComfyUI the
        operator started themselves is never touched -- `self._proc` is only
        set for one we launched.
        """
        if self._pump_task is not None:
            self._pump_task.cancel()
            try:
                await self._pump_task
            except (asyncio.CancelledError, Exception):
                pass
            self._pump_task = None
        try:
            await self._terminate_current_process()
        except Exception:
            logger.exception("supervisor_child_termination_failed")

    # -------------------------------------------------------------- assess()

    async def assess(self) -> HealthVerdict:
        self._ensure_pump_started()

        if not await self._safe_is_responding():
            return HealthVerdict.DEAD

        silence = self._clock() - self._last_progress_at
        if silence < self.stall_timeout:
            return HealthVerdict.HEALTHY

        gpu = await self._read_gpu_util()
        # No GPU reading at all: WS has already been silent past stall_timeout,
        # so run the (harmless) canary rather than wait blindly to hard_ceiling.
        idle = gpu is None or gpu < self.gpu_idle_threshold

        if idle:
            # Escalate immediately to the canary, the only signal that can't be
            # fooled by a wedged-but-200-OK server.
            return await self._canary_verdict()

        if silence >= self.hard_ceiling:
            # BUSY for too long even by GPU-pegged standards -- verify with
            # the canary rather than waiting on faith forever.
            return await self._canary_verdict()

        return HealthVerdict.BUSY

    async def _canary_verdict(self) -> HealthVerdict:
        job_key = f"supervisor-canary-{uuid.uuid4().hex}"
        try:
            prompt_id = await self.comfy.submit(_CANARY_GRAPH, job_key, front=True)
            # The adapter keeps every outcome, so one that lands before submit() returns is not lost.
            outcome = await self.comfy.await_outcome(prompt_id, timeout=self.canary_timeout)
        except ComfyValidationError:
            # Our graph is wrong, not the worker: a restart cannot fix that, and HEALTHY
            # would reset the stall clock. BUSY claims nothing and restarts nothing.
            logger.critical("canary misconfigured", exc_info=True)
            return HealthVerdict.BUSY
        except asyncio.TimeoutError:
            return HealthVerdict.ZOMBIE
        except Exception:
            logger.warning("canary_submit_failed", exc_info=True)
            return HealthVerdict.ZOMBIE
        if outcome.error is not None and outcome.error.exception_type == "PromptLost":
            return HealthVerdict.ZOMBIE  # never ran: proves nothing about the worker
        # Any final outcome, success or a node error, means the worker took it off the queue.
        self._last_progress_at = self._clock()
        return HealthVerdict.HEALTHY

    # ----------------------------------------------------------------- tick()

    async def tick(self) -> HealthVerdict:
        """Convenience orchestration: assess, apply hysteresis, restart when
        warranted. This is the intended production entry point; `assess()`
        alone never restarts anything on its own."""
        verdict = await self.assess()
        if verdict in (HealthVerdict.ZOMBIE, HealthVerdict.DEAD):
            self._bad_streak += 1
        else:
            self._bad_streak = 0

        if self._bad_streak >= self.hysteresis_n:
            await self.restart(reason=verdict.value)
            self._bad_streak = 0
        return verdict

    # ------------------------------------------------------------- WS pump

    def _ensure_pump_started(self) -> None:
        if self._pump_task is None or self._pump_task.done():
            self._pump_task = asyncio.create_task(self._pump_events())

    async def _pump_events(self) -> None:
        try:
            async for evt in self.comfy.events():
                if evt.get("type") in _PROGRESS_EVENTS:
                    self._last_progress_at = self._clock()
        except asyncio.CancelledError:
            raise
        except Exception:
            # A dropped WS connection is a DEAD/ZOMBIE symptom, not a crash --
            # assess()'s HTTP probe and canary will catch it on the next call.
            logger.warning("event_pump_stopped", exc_info=True)

    async def _safe_is_responding(self) -> bool:
        try:
            return await self.comfy.is_responding()
        except Exception:
            return False

    # ------------------------------------------------------------------ GPU

    async def _read_gpu_util(self) -> float | None:
        if self.gpu_util_fn is None:
            return None
        try:
            return await asyncio.to_thread(self.gpu_util_fn)
        except Exception:
            return None

    # -------------------------------------------------------------- restart

    async def restart(self, reason: str) -> bool:
        async with self._restart_lock:
            if self._held:
                return False

            now = self._clock()
            self._restart_times = [t for t in self._restart_times if now - t < self.intensity_window]

            if len(self._restart_times) >= self.intensity_max_restarts:
                self._held = True
                logger.critical(
                    "restart_intensity_ceiling_hit",
                    reason=reason,
                    restarts_in_window=len(self._restart_times),
                    window_s=self.intensity_window,
                )
                return False

            delay = min(self.backoff_base * (2 ** len(self._restart_times)), self.backoff_cap)
            logger.warning("restarting_comfyui", reason=reason, backoff_s=delay)
            await self._sleep(delay)

            try:
                await self._do_restart(reason)
            except Exception:
                # No ComfyUI and no way to get one back: hold, like the ceiling, so the run stops.
                self._held = True
                logger.critical("comfyui_relaunch_failed", reason=reason, exc_info=True)
                return False
            self._restart_times.append(self._clock())
            self._restarts_total += 1
            self._bad_streak = 0
            return True

    async def _do_restart(self, reason: str) -> None:
        self._write_marker(reason)
        await self._terminate_current_process()
        await self._launch_new_process()

    def _write_marker(self, reason: str) -> None:
        try:
            self.marker_dir.mkdir(parents=True, exist_ok=True)
            marker = self.marker_dir / f"restart-{int(time.time() * 1000)}.json"
            marker.write_text(json.dumps({"reason": reason, "at": time.time()}))
        except OSError:
            logger.warning("marker_write_failed", exc_info=True)

    async def _terminate_current_process(self) -> None:
        if self._proc is None or self._proc.returncode is not None:
            return
        # The launcher leads its own process group (start_new_session), ComfyUI
        # included: signal and wait for the whole group, or ComfyUI outlives the
        # bash script and still holds the port.
        pgid = self._proc.pid
        _signal_group(pgid, signal.SIGTERM)
        deadline = asyncio.get_running_loop().time() + 15
        while self._proc.returncode is None or _signal_group(pgid, 0):
            if asyncio.get_running_loop().time() >= deadline:
                _signal_group(pgid, signal.SIGKILL)
                break
            await asyncio.sleep(0.1)
        await self._proc.wait()

    async def _launch_new_process(self) -> None:
        # Deliberately NOT os.execv(): that replaces this process image and
        # orphans the child from its supervisor (ComfyUI-Manager's legacy
        # restart path does exactly that). We relaunch as a genuine child so
        # this supervisor keeps owning its lifecycle across restarts.
        if self.launch_argv is None:
            # Dry-run / test mode: no real ComfyUI to spawn.
            self._proc = None
            return
        if await self._safe_is_responding():
            # Something else owns that port; launching would give two copies.
            raise RuntimeError("a ComfyUI is already running on this port; stop it, the controller must own it")
        self._proc = await asyncio.create_subprocess_exec(*self.launch_argv, start_new_session=True)
        deadline = self._clock() + _LAUNCH_READY_TIMEOUT_S
        while not await self._safe_is_responding():
            if self._proc.returncode is not None:
                raise RuntimeError(f"ComfyUI launcher exited with {self._proc.returncode} before answering")
            if self._clock() >= deadline:
                raise TimeoutError(f"ComfyUI did not answer within {_LAUNCH_READY_TIMEOUT_S:.0f}s of launch")
            await self._sleep(1.0)
