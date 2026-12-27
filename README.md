# comfy-controller

An overnight batch controller for ComfyUI. It makes a whole list of images
unattended on a rented GPU, has Claude check each one, and is designed around
the fact that both ComfyUI and the rented machine can fail silently.

It has **not yet been run on a real GPU box**: see
[what has never been run for real](#what-has-never-been-run-for-real).

## The problem

Two failure modes drive almost everything in this repo, and both share the
same dangerous property: **neither raises an error anywhere.**

1. **[ComfyUI issue #16312](https://github.com/Comfy-Org/ComfyUI/issues/16312)**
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

On top of both of those: this is meant for **rented GPUs** (RunPod Secure
Cloud or Lambda on-demand), where an idle instance keeps billing (RunPod's
idle auto-stop is for Serverless only) and the local disk is gone the moment
the instance is.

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
│  - links guard node │   ZOMBIE/DEAD  │   - GPU idle check (canary  │
│  - verifies patch   │   verdicts,    │     prompt if in doubt)     │
│    took, from log   │   with         │   - hysteresis + backoff +  │
│  - --cache-none     │   hysteresis   │     intensity ceiling       │
│  - --disable-       │                └───────────────┬─────────────┘
│    dynamic-vram     │                                │ drives assets
└─────────┬───────────┘                                ▼
          │ runs                        ┌─────────────────────────────┐
          ▼                             │   SQLite store (source of    │
┌────────────────────┐                  │   truth: assets, run_log)    │
│      ComfyUI        │                 │   claim_next / transition /  │
│  (+ comfyui_guard_  │                  │   needing_reconciliation     │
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

These steps are for a Linux VM with systemd. The units and scripts expect the
repo at `/opt/comfy-controller` and a service user called `comfy`.

```bash
# 1. Install the controller.
sudo useradd --system --create-home comfy
sudo git clone <this repo> /opt/comfy-controller
cd /opt/comfy-controller
sudo python3 -m venv .venv                      # Python 3.11 or newer
sudo .venv/bin/pip install -e .
sudo ln -s /opt/comfy-controller/.venv/bin/comfyctl /usr/local/bin/comfyctl
sudo chown comfy: /opt/comfy-controller         # the database lives here
sudo install -d -o comfy -g comfy output workflows /opt/ComfyUI /var/log/comfy-controller

# 2. Install ComfyUI at the commit you pin, with its Python packages. The launch
#    script checks the code out, but installs no packages, models or custom nodes.
sudo -u comfy git clone https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI
sudo -u comfy git -C /opt/ComfyUI checkout --detach <commit>
sudo -u comfy python3 -m venv /opt/ComfyUI/.venv
sudo -u comfy /opt/ComfyUI/.venv/bin/pip install -r /opt/ComfyUI/requirements.txt
#    Then copy in your models, custom nodes, and workflows (API format, to workflows/).

# 3. Configure. Two root-only env files: the provider key lives ONLY in
#    deadman.env; everything else (and every path, under one name) in comfy.env.
sudo mkdir -p /etc/comfy-controller
sudo install -m 0600 -o root -g root ops/env/comfy.env.example /etc/comfy-controller/comfy.env
sudo install -m 0600 -o root -g root ops/env/deadman.env.example /etc/comfy-controller/deadman.env
sudo cp config/controller.example.yaml /etc/comfy-controller/controller.yaml
sudo cp your-manifest.yaml /etc/comfy-controller/manifest.yaml
sudoedit /etc/comfy-controller/comfy.env /etc/comfy-controller/deadman.env /etc/comfy-controller/controller.yaml
#    At least: ANTHROPIC_API_KEY, COMFYUI_COMMIT, SYNC_DEST (comfy.env) and
#    DEADMAN_PROVIDER with its key and instance id (deadman.env). The sync tool
#    (rclone or aws) must be installed and set up for the user comfy.
sudo cp deploy/*.service deploy/*.timer /etc/systemd/system/
sudo systemctl daemon-reload

# 4. Check the box before you trust it with a night. The controller starts
#    ComfyUI itself during a run, so for this check start it by hand.
as_comfy() { sudo bash -c 'set -a; . /etc/comfy-controller/comfy.env; set +a; exec runuser -u comfy -- "$@"' _ "$@"; }
as_comfy ops/launch_comfyui.sh                  # terminal 1; wait for "guard node confirmed"
as_comfy comfyctl preflight --config /etc/comfy-controller/controller.yaml \
    --manifest /etc/comfy-controller/manifest.yaml     # terminal 2 (define as_comfy there too)
#    Preflight makes one real image and one paid judge call; --quick skips both.
#    Exit code 0: safe, 2: warnings only, 1: not safe. Then stop ComfyUI with
#    Ctrl-C: the controller refuses to start while another one is running.

# 5. Arm the 11 h ceiling. It counts from BOOT: on a box that has already
#    been up longer than 11 h it fires at once -- start from a fresh box.
sudo systemctl enable --now comfy-deadman-ceiling.timer

# 6. Start outputs streaming off-box, then the controller. It starts ComfyUI
#    itself. Starting it also arms the heartbeat check, so a slow install
#    before this step can't trip the switch.
sudo systemctl enable --now comfy-outputs-sync.service comfy-controller.service
sudo ops/deadman.sh status   # both layers armed? -- see docs/runbook.md section 6
journalctl -u comfy-controller.service -f
```

**When the run ends or gives up, the box is terminated**, after a last copy of the images,
the database and the logs to `SYNC_DEST`. Read the results from there:
docs/runbook.md section 2.

On a RunPod pod (no systemd), set the template's start command to
`bash /opt/comfy-controller/ops/pod_entrypoint.sh` instead of steps 5 and 6: it
arms both layers, starts the output sync and runs the controller. The image or
volume must already hold steps 1 to 3, without the systemd units and without the
user `comfy` (everything on a pod runs as root).

## The manifest

A YAML file (or a CSV with the same columns, `inputs` as JSON), one row per image:

```yaml
assets:
  - id: library-001              # unique
    workflow: portrait.json      # API-format export, inside workflow_dir
    seed: 42                     # optional
    inputs:
      prompt: "student reading in a sunlit library, 35mm, soft light"
      brief: "A student reading at a desk in a bright university library. Calm mood."
```

For a set of frames, add `kind: sequence` and `frame_count`.

- **`inputs.brief` is what the judge compares the image with.** Write it in plain
  English; the first 2000 characters are used. Without one the judge uses
  `inputs.prompt`. With neither, every check about the brief fails and the image
  waits for a person: `comfyctl preflight --manifest ...` warns about those rows
  (`manifest_brief`).
- **`seed` and `inputs.prompt` are written into the workflow for each row.** That is
  certain for ComfyUI's own nodes and depends on the workflow for custom ones.
  `comfyctl preflight --manifest ...` tells you before you pay for a night.

| Workflow | What happens |
|---|---|
| ComfyUI's own samplers, one or several (SD, SDXL with a refiner, Flux) | Every sampler that leads to the saved image gets the seed. The prompt goes into the positive text. |
| A custom sampler | Its seed can't be changed. If a retry would make the same image again, a rejected image waits for a person instead. Preflight warns (`workflow_seed`). |
| Two different texts combined, or a custom sampler or text node | Preflight fails (`manifest_prompt`) if a row has a `prompt`, because it can't tell which text to replace. In ComfyUI, title every node that takes the prompt `prompt` (ComfyUI's own text encoders, or its own text box feeding a custom node), a refiner's too but never the negative one, and export the workflow again. |

## Will it finish? `comfyctl plan`

Before committing a night of rented GPU time to a manifest, ask the one
question that matters:

```bash
comfyctl plan --config /etc/comfy-controller/controller.yaml /etc/comfy-controller/manifest.yaml \
    --deadline 07:00 --gpu-hourly-rate 2.50
```

It estimates wall-clock time, judge spend, and GPU cost from the batch's own
`run_log` history (p50 *and* p90 GPU seconds per job, and how often the judge had
images made again), then prints a verdict against `--deadline HH:MM` (or `--hours N`)
and the limits under `budget:` in the config, which end a run early:
**fits comfortably**, **tight** (the p50 estimate clears them, the p90 tail
doesn't), or **will not finish**. A warning names each budget that is too small. Wall time is the serial sum of GPU times:
one ComfyUI runs one job at a time, so `concurrency` does not shorten that sum.
Judging time is not included. It normally overlaps the next job's generation,
but with `concurrency: 1` the GPU waits for each verdict, so the run takes
longer than the estimate and a "fits" can be wrong. For single images, jobs repeated
after an error or a crash are not in the retry rate either, so after a run with many
errors the plan is too hopeful.
Judge spend uses the same assumed token counts as the calibration command, for
1024x1024 images; larger ones cost more (`plan` never calls the API).

A workflow with no track record yet has no duration to measure, so `plan`
refuses to guess one -- pass `--assume-seconds` explicitly. The same goes for a
database whose runs all predate GPU-time recording, until one new run. Each workflow line
shows the sample size behind it, and thin history (under 5 jobs) gets a
warning. `--json` gives the same numbers for
scripting. The exit code is 1 when the verdict is "will not finish" or the plan
could not be made, otherwise 0 (also for "tight"), so it can gate an automated
overnight start:

```bash
comfyctl plan --config ... /etc/comfy-controller/manifest.yaml --deadline 07:00 --gpu-hourly-rate 2.50 \
    && sudo systemctl start comfy-controller.service
```

## Runbook

A broken run at 2am or 8am: go straight to **[docs/runbook.md](docs/runbook.md)**
— it has exact commands for telling a zombie from a slow render, reading
the results, resuming, accepting an image or having it made again, and
verifying the dead-man's switch.

## Config / env vars

The settings to fill in are in three templates: **[ops/env/comfy.env.example](ops/env/comfy.env.example)**
(paths, ComfyUI, sync, API keys), **[ops/env/deadman.env.example](ops/env/deadman.env.example)**
(the dead-man's switch and the provider key) and
**[config/controller.example.yaml](config/controller.example.yaml)**. A path that is in both
`comfy.env` and `controller.yaml` must be the same in both: the service uses the one
in `comfy.env`, but a `comfyctl` you run by hand only sees `controller.yaml`.
Highlights:

| Variable | Purpose |
|---|---|
| `COMFYUI_COMMIT` | Pinned ComfyUI git SHA. No default — the launch script refuses to start without it. |
| `COMFYCTL_COMFY_OUTPUT_DIR` | The one output path: the controller reads it, `launch_comfyui.sh` passes it to ComfyUI as `--output-directory`, and `sync_outputs.sh` syncs it. |
| `COMFYCTL_HEARTBEAT_FILE` | The one heartbeat path: the controller writes it, the dead-man's switch reads it. |
| `COMFYUI_HOST` / `COMFYUI_ALLOW_NONLOOPBACK_HOST` | ComfyUI's bind address (default `127.0.0.1` — it has no auth of its own) and the loud, explicit opt-in required to bind wider. |
| `DEADMAN_HARD_CEILING_MIN` | Layer 1: terminate this long after boot (default 660min / 11h; keep equal to the ceiling timer's `OnBootSec`). |
| `DEADMAN_HEARTBEAT_STALE_MIN` | Layer 2's staleness threshold (default 20min). |
| `DEADMAN_PROVIDER` | `runpod` \| `lambda` \| `none` — which cloud API every layer calls to terminate the instance. `none` only shuts the OS down, which may not stop the bill. |
| `SYNC_BACKEND` / `SYNC_DEST` | `rclone` or `s3`, and the remote destination outputs stream to. |
| `SYNC_LOCK_FILE` | Off-box sync's lock file, not in `/tmp`. |

The rubric the judge checks against lives in `config/rubric.yaml`, not in
this doc — it's the single source of truth for what "quality failure" means
for this batch.

**A cheaper judge** is built in but off: a cheaper Claude model looks at every image
first, and the model named in the rubric only settles its doubts and spot-checks 5%
of what it passes. It switches on once `config/judge_calibration.yaml` exists, which
you make from about 200 images you have labelled:
[docs/calibration.md](docs/calibration.md).

## What has never been run for real

Everything here has been tested only on developer machines and in CI, against a
fake ComfyUI, a fake Claude, a fake Slack, and stubbed `curl` and `shutdown`
(`python demo/run_demo.py` shows the same thing without a GPU). Not yet run even once:

- **Real ComfyUI**: `ops/launch_comfyui.sh`, the guard node inside a running
  ComfyUI, the canary prompt, and any real workflow or model.
- **A real GPU box**: the systemd units (CI only checks their syntax), a whole
  night, and the time and cost numbers from `comfyctl plan`.
- **A RunPod pod**: `ops/pod_entrypoint.sh`, and a pod deleting itself. A Lambda
  instance terminating itself is just as untested.
- **Real Claude**: no real image has been judged, so nobody knows yet how often it
  is right. Do [docs/calibration.md](docs/calibration.md) first.
- **Real Slack**: alerts, the morning report and the contact sheet.
- **Real off-box sync** to a bucket with rclone or aws.

Try each one on a small, supervised batch before you leave it alone for a night,
and check the provider's console the first morning (docs/runbook.md section 7).

## Known limitations

- **The upstream ComfyUI problems are not fixed.**
  [#16312](https://github.com/Comfy-Org/ComfyUI/issues/16312) (the zombie
  `prompt_worker`) and DynamicVRAM out-of-memory errors (for example
  [#15255](https://github.com/Comfy-Org/ComfyUI/issues/15255)) were both open in
  December 2026. `comfyui_guard_node/` and `--disable-dynamic-vram` work around
  them, and `COMFYUI_COMMIT` pins the version. Check both before you move the pin.
- **Slack needs settings in two places.** The controller posts with `notifier: slack`
  plus either `SLACK_WEBHOOK_URL`, or `SLACK_BOT_TOKEN` and `slack_channel` (needed
  for the contact sheet). The dead-man's switch only uses `SLACK_WEBHOOK_URL`;
  without it, it logs to `/var/log/comfy-controller/deadman.log` and the journal.
