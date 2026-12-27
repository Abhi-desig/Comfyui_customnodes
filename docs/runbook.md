# Runbook

For the person who is paged at 2am, or who opens the laptop at 8am to a run
that didn't finish cleanly.

**The box is often already gone.** When the controller finishes, or gives up
(budget spent, ComfyUI didn't start, too many ComfyUI restarts), it copies the
images, the database and the logs to `SYNC_DEST` and terminates the box. Start
with §2, "The box is gone". The other sections need a shell on a running box.

Everything below uses the install paths from the README. For another setup, look
in `/etc/comfy-controller/comfy.env`. Set these once per shell:

```bash
cd /opt/comfy-controller
DB=/opt/comfy-controller/comfy_controller.db          # COMFYCTL_DB_PATH
COMFYUI_URL=http://127.0.0.1:8188                      # comfy_base_url
CONFIG=/etc/comfy-controller/controller.yaml
```

Logs: the controller's are in `journalctl -u comfy-controller.service`; ComfyUI's
and the dead-man's switch's are `comfyui-latest.log` and `deadman.log` in
`/var/log/comfy-controller/`. On a pod without systemd, the controller's log is
the container's own output.

---

## 1. Is it a zombie, or is it just a slow render?

**`/system_stats` returning HTTP 200 proves nothing.** In
[issue #16312](https://github.com/Comfy-Org/ComfyUI/issues/16312) an exception
kills ComfyUI's `prompt_worker` thread while the HTTP server keeps answering and
`POST /prompt` keeps accepting jobs that will never run. There is no crash and
nothing to grep for.

| Signal | Zombie (#16312) | Slow render |
|---|---|---|
| `curl -s $COMFYUI_URL/system_stats` | 200 OK | 200 OK |
| `curl -s $COMFYUI_URL/queue` | jobs stay in `queue_pending` | one job in `queue_running` |
| WebSocket `progress`/`executing` events | none | arriving now and then |
| GPU utilization (`nvidia-smi`) | near 0% | high |
| A tiny test prompt sent to the front of the queue | never finishes | not needed: the GPU is busy |

The controller does this check itself every 30 seconds
(`src/comfy_controller/supervisor.py`). After 10 minutes without events it reads
the GPU. If the GPU is idle, or can't be read, it sends a tiny test prompt (the
"canary"). If the GPU is busy it waits, and sends the canary only after 45 minutes
of silence. Two bad checks in a row restart ComfyUI. Each restart leaves a file
that says why:

```bash
ls -lt .comfy_supervisor/restart-*.json | head -5
cat .comfy_supervisor/restart-<timestamp>.json        # {"reason": "zombie", "at": ...}
```

To check by hand:

```bash
curl -s $COMFYUI_URL/queue | head -c 600; echo
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits

# The real test: does a tiny prompt at the front of the queue ever finish?
curl -s -X POST $COMFYUI_URL/prompt -H 'Content-Type: application/json' -d '{
  "prompt": {
    "1": {"class_type": "EmptyImage", "inputs": {"width": 8, "height": 8, "batch_size": 1, "color": 0}},
    "2": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}}
  },
  "front": true
}'
curl -s $COMFYUI_URL/history/<prompt_id>      # stays {} while it has not run
```

If the GPU is busy and one job is running, **do not restart**: it is a slow
render. The test prompt also waits behind that job. If the GPU is idle and the
test prompt never finishes, it is a zombie. Let the controller restart ComfyUI,
or restart the controller (§3), which also restarts ComfyUI.

## 2. Reading the results

### The box is gone

```bash
rclone copy "<SYNC_DEST>/_state" ./state        # s3: aws s3 cp --recursive s3://.../_state ./state
ls state                                        # one folder per run, named by its end time (UTC)
echo "db_path: state/<timestamp>/comfy_controller.db" > report.yaml
comfyctl report --config report.yaml            # needs no API key
```

The logs are in `state/<timestamp>/logs`, except the controller's own, which was
in the journal and is lost with the box. If there is no `_state` folder for the
night, the box ended through the heartbeat check or the 11 h ceiling, which
don't make that copy: only the images synced during the run are left.

`comfyctl accept` works on this copy too. To generate more images from it, put it
on a new box as `comfy_controller.db`, owned by `comfy`, before the controller
starts.

### Counts and queries

The database is the only source of truth: don't work out states from the logs.

```bash
sudo comfyctl status --config $CONFIG          # counts by state
sudo comfyctl report --config $CONFIG          # the morning report, any time

# Rows in progress now, or cut off by a crash and not picked up again yet
sudo sqlite3 -header -column "$DB" \
  "SELECT id, state, attempt, comfy_prompt_id, crash_count FROM assets WHERE state IN ('claimed','submitted');"

# Rows that were in progress when the controller crashed, twice or more. The
# third crash is the last: then the row is given up (skipped_review, or
# parked_approval for a sequence).
sudo sqlite3 -header -column "$DB" "SELECT id, state, crash_count FROM assets WHERE crash_count >= 2;"

# Attempts and successes by workflow, as in the morning report
sudo sqlite3 -header -column "$DB" "
  SELECT json_extract(asset_json, '\$.workflow') AS workflow,
         SUM(MAX(attempt, 1)) AS attempts,
         SUM(state = 'saved') AS successes
  FROM assets GROUP BY workflow;"

# Everything that happened to one asset, in order
sudo sqlite3 -header -column "$DB" \
  "SELECT attempt, datetime(ts,'unixepoch') AS at, state, prompt_id, error_type, verdict_summary
   FROM run_log WHERE asset_id='<id>' ORDER BY log_id;"

# Assets waiting for a timed retry, and until when (UTC)
sudo sqlite3 -header -column "$DB" \
  "SELECT id, attempt, datetime(retry_after,'unixepoch') AS retry_at FROM assets WHERE state='retry_wait';"
```

## 3. How to resume a run

Starting the controller again IS resuming: it reads the same database and skips
what is finished. A `kill -9` at any moment is safe. For each image that was in
progress, the controller first asks ComfyUI's `/history` for the job, then looks
for its file in the output folder, and makes the image again if it finds neither.
A sequence that was cut off starts again from its first frame.

```bash
sudo systemctl restart comfy-controller.service   # does not terminate the box
journalctl -u comfy-controller.service -f
```

Don't start ComfyUI yourself. The controller starts and stops it, and refuses to
run ("a ComfyUI is already running on this port") when another one answers. That
counts as giving up, so **the box is terminated**: stop any ComfyUI you started by
hand first.

Without systemd, use one of these (`resume` without a manifest continues with the
rows already in the database):

```bash
comfyctl run --config $CONFIG /etc/comfy-controller/manifest.yaml
comfyctl resume --config $CONFIG
```

### Restart limits

| Limit | What happens |
|---|---|
| ComfyUI needs a 4th restart within 10 minutes (log: `restart_intensity_ceiling_hit`), or can't be started again (`comfyui_relaunch_failed`) | An alert, then the controller stops with exit code 3 and the box is terminated. There is no "hold" to clear: a new start begins from zero. |
| The controller itself crashes 5 times within 10 minutes | systemd stops trying and the unit shows `failed`. The box stays up until the heartbeat is 20 minutes old. `sudo systemctl reset-failed comfy-controller.service` allows a new start. |

Find the cause before you start again (§1, and ComfyUI's log): the same problem
will use up the limit the same way.

## 4. Accept an image, or have it made again

`parked_approval` and `skipped_review` rows wait for a person. Look at the image,
then choose:

- **`accept`: the image is good after all.** It becomes `saved`. Nothing is generated.
- **`regenerate`: make it again.** The old result is cleared, the row goes back to
  `pending` with a full set of retries and a new seed, and the next run (§3) picks
  it up. A workflow whose only sampler is a custom one gets no new seed, so expect
  the same image again: see "The manifest" in the README.

```bash
# What is waiting, and why (failed checks, or the error)
sudo sqlite3 -header -column "$DB" "SELECT id, state, output_paths_json, last_verdict_json, last_error_json
  FROM assets WHERE state IN ('parked_approval','skipped_review');"

# The images are in /opt/comfy-controller/output/ (and in SYNC_DEST), under the
# path in output_paths_json.

sudo comfyctl accept --config $CONFIG <id>
sudo comfyctl regenerate --config $CONFIG <id>
```

`approve` is the old name of `regenerate` and still works. It does **not**
accept the image.

| State | `accept` | `regenerate` |
|---|---|---|
| `parked_approval`, `skipped_review` | yes, if there is an image and no recorded error (`RepeatedCheckFailure` is fine) | yes |
| `judge_unavailable` (never judged), `permanent_error` | no | yes |
| `saved` | no | only if its manifest row was edited (below) |
| `pending`, `claimed`, `submitted`, `retry_wait` | no | no |

A refused command exits 1, names the current state and changes nothing. Both
commands are recorded in `run_log` (`accepted_by_reviewer`,
`approved_for_regeneration`), so never `UPDATE assets SET state=...` by hand.

**Edited the manifest?** Start the controller again with it. Rows that still wait
to be generated take the new inputs, also after a crash. Rows already processed
keep their image, and the log line `manifest_edits_not_applied` lists their ids:
run `comfyctl regenerate` on the ones you want made again with the new inputs.

## 5. Why is an image not `saved`?

| State | Meaning |
|---|---|
| `parked_approval` | The judge failed the image and a person has to decide: it failed the same check twice, the judge's votes were split, or the judge had no fix to try (always so without a brief). A sequence lands here whenever it can't be finished. |
| `skipped_review` | The retries ran out. Either the judge kept failing the image (up to 3 repairs), or there is an error: ComfyUI kept failing, the file was missing or unreadable, or the controller crashed three times on it. |
| `permanent_error` | It can't work as it is: a bad graph, a missing model or node, an unreadable workflow file. |
| `judge_unavailable` | **The image was never judged.** Claude was rate limited, overloaded or unreachable, refused, or sent an unusable answer. This says nothing about the image. |

A failed image raises no error anywhere: that is the judge working normally. An
image that was not judged never counts as passed. At the end of the run, before
the morning report, the controller judges the `judge_unavailable` images again from
the files on disk (up to three passes, about 2.5 minutes of waiting). One that
fails then goes to `parked_approval`. What is left in the morning is what Claude
still couldn't judge: check the API key, the quota and Claude's status page, then
`regenerate` those ids.

```bash
sudo sqlite3 -header -column "$DB" "SELECT id, last_error_json FROM assets WHERE state='judge_unavailable';"
```

## 6. Is the dead-man's switch armed?

Check both layers before you leave the box for the night.

```bash
sudo ops/deadman.sh status        # sudo: it reads the provider from the root-only deadman.env

# Layer 1 (terminate 11 h after boot): the timer must show a NEXT time
systemctl list-timers comfy-deadman-ceiling.timer
#   on a RunPod pod (no systemd) look for the ceiling process instead:
pgrep -fa 'layer1 ceiling'
# If neither shows anything, arm it:
sudo systemctl enable --now comfy-deadman-ceiling.timer   # only on a box up < 11 h: it fires at once otherwise

# Layer 2 (heartbeat check, every 2 minutes): starting the controller arms it
systemctl list-timers comfy-deadman.timer
stat .comfy_supervisor/heartbeat   # COMFYCTL_HEARTBEAT_FILE: seconds or minutes old, not hours
```

If `provider:` shows `none`, the switch only shuts the OS down, which may not stop
the bill. If layer 1 is not armed, **fix that before you leave**: it is the layer
that must work when everything else fails. Layer 3 (the budgets inside the
controller) can't replace it, because a dead controller counts nothing.

### Heartbeat contract (implemented in `runner.py`)

- **Path**: `COMFYCTL_HEARTBEAT_FILE`, read by the controller and by
  `ops/deadman.sh` (`heartbeat_file` in `controller.yaml`). Default
  `/opt/comfy-controller/.comfy_supervisor/heartbeat`.
- **Only the modification time counts.** The controller also writes a little JSON
  (`{"ts": ..., "iteration": N}`) for people. `ops/deadman.sh` terminates the box
  when the file is older than `DEADMAN_HEARTBEAT_STALE_MIN` (20 minutes).
- **Who writes it**: the workers, as they move from job to job, at most every 30
  seconds. While they all wait for one long job, the supervisor writes it as long as
  ComfyUI is healthy or busy, but only for one job timeout plus 10 minutes
  (40 minutes by default). It is not a separate timer on purpose: a stuck run must
  let the file go stale.
- **Starting up**: `comfy-controller.service` creates a fresh file at every start,
  and nothing writes it again until ComfyUI answers (10 minutes at most). When the
  file doesn't exist at all, as on a new pod, `ops/deadman.sh` waits
  `DEADMAN_STARTUP_GRACE_MIN` (15 minutes) before it terminates the box.
- **After a normal finish** the stop hook terminates the box at once (§7); the
  heartbeat is only for a controller that is stuck or dead.

## 7. Did the box really terminate?

"The script ran" and "the instance is gone" are different facts. **The provider's
console is the only proof.** Three things can terminate the box, all through
`ops/deadman.sh terminate`:

1. **The controller finished (exit 0) or gave up (exit 3).** The stop hook
   (`ops/on_controller_stop.sh`) runs `sync_outputs.sh --once --state` and then
   terminates. A `systemctl stop` or `restart` (143) or a crash does not.
2. **The heartbeat went stale**, or never appeared.
3. **The box has been up for 11 hours.**

It calls the provider's API (RunPod or Lambda; no other provider is supported) and
then `shutdown -h now`. If that fails: `systemctl poweroff --force --force`, then
`/proc/sysrq-trigger`.

```bash
# In the provider's console the instance must be gone or terminated. A dropped
# SSH connection proves nothing.

# If you can still log in, it did not work. See why:
sudo tail -50 /var/log/comfy-controller/deadman.log     # provider_terminated=0|1 on each attempt
systemctl status comfy-controller.service
journalctl -u comfy-controller.service -b --no-pager | tail -50
```

`failed` on that unit means that either the controller crashed too often (§3), or
the stop hook could not power the box off: then stop it in the console now.

To test the whole path before a real night, on a box you can lose (**this really
terminates it**):

```bash
sudo ops/deadman.sh terminate "manual test"
```

## 8. Firewall / network exposure

ComfyUI has no authentication: anyone who can reach it can run any workflow
(including nodes that read and write files) and read the job history.
`ops/launch_comfyui.sh` therefore binds it to `127.0.0.1` and refuses any other
`COMFYUI_HOST` unless `COMFYUI_ALLOW_NONLOOPBACK_HOST=1`. The controller doesn't
need more than that.

```bash
ss -tlnp | grep :8188        # want 127.0.0.1:8188, NOT 0.0.0.0:8188 or [::]:8188
```

If you do open it wider, block port 8188 in the provider's firewall, security group
or exposed-ports setting. A firewall on the box itself is a second layer, not a
replacement.

## 9. How many images fit in one night?

One ComfyUI runs one job at a time, so what counts is the GPU seconds per
generation (one ComfyUI job) and how many generations each finished image needs.
A 10-hour night (`max_wall_clock_s: 36000`) fits at most this many images, if each
needs 1.2 generations on average because some are made again:

| GPU seconds per generation | Images per night, at most |
|---|---|
| 5 | 6,000 |
| 10 | 3,000 |
| 30 | 1,000 |
| 60 | 500 |

This is arithmetic, not a measurement: the 1.2 is a guess, and the table assumes
the GPU never waits. Judging has to keep up for that. With `concurrency: 1` the GPU
waits for every verdict; raise it until the GPU stays busy, more than that doesn't
help.

Before promising a batch size, run about 200 images of the real workflow on the
real GPU, then ask `comfyctl plan` about the full manifest: it uses the times and
the retry rate that run recorded. The plan can still be too hopeful: for single
images its retry rate counts only those made again after the judge rejected them,
not jobs repeated after an error or a crash. If the run had errors, leave extra room.

If an image takes much longer here than in ComfyUI by hand, look for the
workflow loading its models again for every job in the ComfyUI log:
`--cache-none` in `ops/launch_comfyui.sh` trades speed for memory safety.
