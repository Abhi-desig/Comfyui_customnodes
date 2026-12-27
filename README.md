# comfy-controller

A resilient overnight batch controller for ComfyUI: pushes ~500 distinct
assets through ComfyUI unattended, on a rented GPU pod, and is designed
around the fact that both the generation engine and the rented hardware can
fail silently.

## The problem

Two failure modes drive almost everything in this repo, and both share the
same dangerous property: **neither raises an error anywhere.**

1. **[ComfyUI issue #16312](https://github.com/comfyanonymous/ComfyUI/issues/16312)**
   — a framework-level exception can kill ComfyUI's background
   `prompt_worker` thread while the HTTP server keeps answering 200 and
   `POST /prompt` keeps accepting jobs into a queue that will never drain
   again. `/system_stats` returning 200 proves nothing. There is no crash,
   no traceback, nothing to grep for — just a batch that silently stops
   producing output while looking, from the outside, exactly like it's
   still working.
2. **Quality failures raise no error at all.** A generated image can be
   anatomically wrong, off-brief, or full of artifacts, and ComfyUI will
   report success — that's not a bug in ComfyUI, it's just not ComfyUI's
   job to know what "correct" means for your brief. Nothing catches this
   except an actual quality check.

On top of both of those: this runs on **rented GPU capacity** (RunPod
Secure Cloud / Lambda on-demand), where an idle instance keeps billing —
none of RunPod, Vast, or Lambda auto-stops an idle *Pod* (RunPod's
idle-timeout auto-stop is a Serverless-only feature, it does not apply
here) — and pod-local disk is gone the instant a pod is preempted or
stopped.

## Architecture

```
                         ┌─────────────────────────────┐
                         │   deploy/comfy-controller    │
                         │   .service (systemd; OS      │
                         │   supervises the controller)  │
                         └───────────────┬───────────────┘
                                         │ owns a direct
                                         │ subprocess handle
                                         ▼
┌────────────────────┐     spawns     ┌─────────────────────────────┐
│  ops/launch_comfyui │◄───────────────┤   HealthSupervisor          │
│  .sh                │                │   (src/.../supervisor.py)   │
│  - pins commit      │   restarts on  │   - WS progress/executing   │
│  - links guard node │   ZOMBIE/DEAD  │   - GPU/CPU idle check      │
│  - verifies patch   │   verdicts,    │   - front=True canary       │
│    took, from log   │   with         │   - hysteresis + backoff +  │
│  - --cache-none     │   hysteresis   │     intensity ceiling       │
│  - --disable-       │                └───────────────┬─────────────┘
│    dynamic-vram     │                                │ drives assets
└─────────┬───────────┘                                ▼
          │ runs                        ┌─────────────────────────────┐
          ▼                             │   SQLite store (source of    │
┌────────────────────┐   custom_nodes/  │   truth: assets, run_log)    │
│      ComfyUI        │◄────────────────┤   claim_next / transition /  │
│  (+ comfyui_guard_  │   symlink        │   needing_reconciliation     │
│   node/ patches      │                 └───────────────┬─────────────┘
│   PromptExecutor)    │                                 │ terminal states
└─────────┬────────────┘                                 ▼
          │ output files              ┌───────────────────────────────┐
          ▼                            │  Judge (Claude, config/rubric │
┌────────────────────┐                 │  .yaml) -- binary checks,     │
│ ops/sync_outputs.sh │                 │  never fails open: infra      │
│ (rclone/s3 watch     │                │  failure -> JUDGE_UNAVAILABLE,│
│  loop -- streams      │                │  never auto-pass             │
│  output off-box as     │               └───────────────────────────────┘
│  produced)             │
└────────────────────────┘

  Independent of all of the above:
┌──────────────────────────────────────────────────────────────────────┐
│  Dead-man's switch (ops/deadman.sh + deploy/comfy-deadman*)           │
│  Layer 1: 11 h after boot, terminate via the provider API (a systemd  │
│           OnBootSec timer; ops/pod_entrypoint.sh on a RunPod pod).    │
│  Layer 2: systemd timer checks a controller heartbeat file; stale ->  │
│           terminate via provider API (pluggable), else local shutdown │
│           + an escalation ladder if THAT fails too.                   │
│  Layer 2.5: ops/on_controller_stop.sh calls the SAME termination path │
│           when the controller exits 0 (finished) or 3 (halted) --     │
│           never on a stop/restart or a crash.                         │
│  Layer 3: in-process budget counters -- defense in depth ONLY.        │
└──────────────────────────────────────────────────────────────────────┘
```

## Quickstart

```bash
# 1. Install
python -m venv .venv && .venv/bin/pip install -e ".[dev]"

# 2. Configure. Two root-only env files: the provider key lives ONLY in
#    deadman.env; everything else (and every path, under one name) in comfy.env.
sudo mkdir -p /etc/comfy-controller
sudo install -m 0600 -o root -g root ops/env/comfy.env.example /etc/comfy-controller/comfy.env
sudo install -m 0600 -o root -g root ops/env/deadman.env.example /etc/comfy-controller/deadman.env
sudo cp config/controller.example.yaml /etc/comfy-controller/controller.yaml
sudo cp your-manifest.yaml /etc/comfy-controller/manifest.yaml
sudoedit /etc/comfy-controller/comfy.env /etc/comfy-controller/deadman.env /etc/comfy-controller/controller.yaml

# 3. Check the box before you trust it with a night. The controller starts
#    ComfyUI itself during a run, so for preflight start it by hand, then stop it.
sudo -u comfy bash -c 'set -a; . /etc/comfy-controller/comfy.env; exec ops/launch_comfyui.sh' &
until curl -sf http://127.0.0.1:8188/system_stats >/dev/null; do sleep 2; done   # clone + guard check: up to minutes
comfyctl preflight --config /etc/comfy-controller/controller.yaml --manifest /etc/comfy-controller/manifest.yaml
kill %1

# 4. Arm the 11 h ceiling. It counts from BOOT: on a box that has already
#    been up longer than 11 h it fires at once -- start from a fresh box.
sudo systemctl enable --now comfy-deadman-ceiling.timer

# 5. Start outputs streaming off-box, then the controller (it starts ComfyUI
#    itself, and starting it also arms the heartbeat check, so a slow install
#    before this step can't trip the switch)
sudo systemctl enable --now comfy-outputs-sync.service comfy-controller.service
ops/deadman.sh status   # both layers armed? -- see docs/runbook.md §6
journalctl -u comfy-controller.service -f
```

On a RunPod pod (no systemd), set the template's start command to
`bash /opt/comfy-controller/ops/pod_entrypoint.sh` instead of steps 4–5: it
arms both layers itself and runs the controller.

## Will it finish? `comfyctl plan`

Before committing a night of rented GPU time to a manifest, ask the one
question that matters:

```bash
comfyctl plan --config /etc/comfy-controller/controller.yaml manifest.yaml \
    --deadline 07:00 --gpu-hourly-rate 2.50
```

It estimates wall-clock time, judge spend, and GPU cost from the batch's own
`run_log` history (p50 *and* p90 GPU seconds per job, and how often the judge had
images made again), then prints a verdict against `--deadline HH:MM` (or `--hours N`):
**fits comfortably**, **tight** (the p50 estimate clears it, the p90 tail
doesn't), or **will not finish**. Wall time is the serial sum of GPU times:
one ComfyUI runs one job at a time, so `concurrency` does not shorten that sum.
Judging time is not included. It normally overlaps the next job's generation,
but with `concurrency: 1` the GPU waits for each verdict, so the run takes
longer than the estimate and a "fits" can be wrong. For single images, jobs repeated
after an error or a crash are not in the retry rate either, so after a run with many
errors the plan is too hopeful.
Judge spend uses assumed per-call token counts (`plan` never calls the API).

A workflow with no track record yet has no duration to measure, so `plan`
refuses to guess one -- pass `--assume-seconds` explicitly. The same goes for a
database whose runs all predate GPU-time recording, until one new run. Each workflow line
shows the sample size behind it, and thin history (under 5 jobs) gets a
warning. `--json` gives the same numbers for
scripting, and the process exits non-zero exactly when the verdict is "will
not finish", so it can gate an automated overnight start:

```bash
comfyctl plan --config ... manifest.yaml --deadline 07:00 --gpu-hourly-rate 2.50 \
    && sudo systemctl start comfy-controller.service
```

## Runbook

A broken run at 2am or 8am: go straight to **[docs/runbook.md](docs/runbook.md)**
— it has exact commands for telling a zombie from a slow render, reading
the SQLite state, resuming, approving parked assets, and verifying the
dead-man's switch.

## Config / env vars

Every environment variable the `ops/*.sh` scripts and `deploy/*.service`
units read is documented in two templates: **[ops/env/comfy.env.example](ops/env/comfy.env.example)**
and **[ops/env/deadman.env.example](ops/env/deadman.env.example)** (the provider key only).
Highlights:

| Variable | Purpose |
|---|---|
| `COMFYUI_COMMIT` | Pinned ComfyUI git SHA. No default — the launch script refuses to start without it. |
| `COMFYCTL_COMFY_OUTPUT_DIR` | The one output path: the controller reads it, `launch_comfyui.sh` passes it to ComfyUI as `--output-directory`, and `sync_outputs.sh` syncs it. |
| `COMFYCTL_HEARTBEAT_FILE` | The one heartbeat path: the controller writes it, the dead-man's switch reads it. |
| `COMFYUI_HOST` / `COMFYUI_ALLOW_NONLOOPBACK_HOST` | ComfyUI's bind address (default `127.0.0.1` — it has no auth of its own) and the loud, explicit opt-in required to bind wider. |
| `DEADMAN_HARD_CEILING_MIN` | Layer 1: terminate this long after boot (default 660min / 11h; keep equal to the ceiling timer's `OnBootSec`). |
| `DEADMAN_HEARTBEAT_STALE_MIN` | Layer 2's staleness threshold (default 20min). |
| `DEADMAN_PROVIDER` | `runpod` \| `lambda` \| `none` — which cloud API layer 2 calls to terminate the instance. |
| `SYNC_BACKEND` / `SYNC_DEST` | `rclone` or `s3`, and the remote destination outputs stream to. |
| `SYNC_LOCK_FILE` | Off-box sync's lock file — under the service user's own state dir, not `/tmp`. |

The rubric the judge checks against lives in `config/rubric.yaml`, not in
this doc — it's the single source of truth for what "quality failure" means
for this batch.

## Known limitations

Being honest about these matters more than sounding finished:

- **Neither upstream bug this repo works around has a merged fix.**
  [#16312](https://github.com/comfyanonymous/ComfyUI/issues/16312) (the
  zombie `prompt_worker`) and the DynamicVRAM OOM regression (~Feb 2026)
  are both open as of this writing. `comfyui_guard_node/` and
  `--disable-dynamic-vram` are mitigations, not fixes, and the ComfyUI
  commit is pinned (`COMFYUI_COMMIT`) specifically so moving forward is a
  deliberate, re-validated decision rather than an accidental one. Re-check
  both issues before ever bumping the pin.
- **The systemd units and the RunPod start script are tested in pieces, not
  on a real box yet.** The scripts run for real in `tests/` with `curl` and
  `shutdown` stubbed, and CI lints the units with `systemd-analyze verify`,
  but nobody has yet watched a real VM tear itself down or a throwaway RunPod
  pod delete itself with its injected key. Do that once before trusting a
  night to it, and check the provider console the first morning
  (docs/runbook.md sect 7).
- **Slack alerts from the dead-man's switch need `SLACK_WEBHOOK_URL`.**
  Without it the switch only logs to `/var/log/comfy-controller/deadman.log`
  and the journal; check `ops/deadman.sh status` before walking away.
