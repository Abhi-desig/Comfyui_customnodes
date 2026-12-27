# Calibrating the judge

The judge is a Claude model that looks at each image and answers the yes/no
checks in `config/rubric.yaml`. Some models cost much less than others.
Calibration tells you the cheapest one you can trust: people label about 200
images, each model judges the same images, and we count how often it gets
them wrong.

The mistake that matters most is a **miss**: the judge passes an image that a
person failed. That image would ship.

## 1. Pick about 200 images

- About **120 with a problem**. Aim for at least **40 failures for each
  required check**. One image can fail several checks.
- About **80 clean** ones.

Don't take a random night's output. Most of it is obviously fine, so it says
little about the hard cases. Look for the ones a person would hesitate over:
a slightly wrong hand, one garbled word on a sign, a colour that is almost
on-brand.

Use images the free pre-check lets through. It rejects images that are very
blurry, very dark or very bright, far from the brand colours, cropped at the
edge, or an unusual shape. Those never reach a model, so they are left out of
the count and the command lists them. This can leave too few failures for
`brand_palette_match` in particular: look for ones that are only slightly
off-palette. The cost-only command warns you when a check is short.

## 2. Fill in the CSV

One row per image, one column per **required** check, named exactly as in
`config/rubric.yaml`. Write `pass` or `fail` in every one.

```csv
path,brief,subject_present,no_artifacts,anatomy_correct,matches_brief,brand_palette_match,lighting_quality
images/001.png,"A student reading in a bright, tidy room",pass,pass,pass,pass,pass,pass
images/002.png,Two friends cooking in a shared kitchen,pass,pass,fail,pass,pass,fail
```

- `path` is relative to the folder the CSV is in.
- `brief` is what the image was meant to show. You can leave the column out,
  but the checks that mention the brief are then guesswork.
- A brief with a comma in it needs double quotes around it. Excel and Google
  Sheets do that for you.
- From Excel, save as "CSV UTF-8".

If something is wrong, the command lists every row to fix.

## 3. Run it

See what it will cost. This spends nothing:

```bash
python -m comfy_controller.calibration --labels labels.csv
```

Then run it. This needs `ANTHROPIC_API_KEY` to be set:

```bash
python -m comfy_controller.calibration --labels labels.csv --yes
```

It compares the two models named in the rubric (`cost_lever_model` and
`model`). To compare others, add `--models claude-a claude-b`; each needs a
price under `pricing:` in the rubric. The rubric's `model` is always asked too
when a cheaper one is on the list, even if you leave it out: the two will work
together, so neither can be judged without the other's answers.

Each model answers as many times per image as `self_consistency.n` in the
rubric says (3). What counts is what a real run would do with those answers:

- **The rubric's `model`** decides alone, by majority.
- **A cheaper model** votes first. If all its votes on every required check
  are "pass", the image passes. If any is "fail", the rubric's `model` judges
  the whole image again and its majority decides every check. So a bad image is
  missed when the cheaper model never objects to anything, or when it does and
  the rubric's `model` overrules it.

A real run is a little stricter: when the deciding model's votes are split,
the image goes to a person instead of passing.

Every answer is saved straight away in `labels.votes.jsonl`, next to your
CSV. If the run stops, use the same command again and it only pays for what
is missing. Fixing a label and running again is free. Changing anything
the judge is asked or shown is not: the old answers no longer count.

A check marked `decided_by: code` in the rubric is measured, not asked. Its row
is the same for every model, and trying another limit for it (under
`prefilter:`) is free: change it and run again. That also renews the approval,
which stops counting when a limit changes. If you can't get such a check
to OK, set it back to `judge`; no model can be approved until every row is OK.

## 4. Read the result

```
claude-sonnet-5: 200 of 200 images answered
  check                   bad images missed       good images rejected    result
  subject_present         0/45 (0% to 8%)         4/155 (1% to 6%)        OK
  anatomy_correct         6/52 (5% to 23%)        3/148 (1% to 6%)        NOT GOOD ENOUGH: may miss up to 23%
  lighting_quality        0/12 (0% to 24%)        2/188 (0% to 4%)        CAN'T TELL: 12 human failures, need at least 22
```

The range in brackets is where the true rate probably is (95% sure). More
labels make it narrower. What counts is the **top** of the "missed" range: it
has to be under 15% on every check. Change that with `--target`.

- **OK**: good enough on this check.
- **NOT GOOD ENOUGH**: it misses too much, or there are too few labels to
  prove otherwise. With 40 bad images it may miss 1; with 60 it may miss 3.
  If every model does badly on one check, reword that check first.
- **CAN'T TELL**: too few bad images for this check. Even a perfect judge
  could not prove itself. Add more; this is not a pass.

"Good images rejected" doesn't block a model, but each one is a wasted retry.

Under a cheaper model's table there is also:

```
  It sends 12 of 80 all-good images on to claude-opus-5: about $0.0699 per image,
  against $0.1180 for claude-opus-5 alone. OK
```

Every image it fails is paid for twice, once for each model, and so is the 5%
spot check of the images it passes (section 5). If it fails so
many good ones that the two together cost as much as the rubric's `model`
alone, this says **NOT WORTH IT** and the model isn't approved, however accurate.
The same happens when the CSV has no all-good images, because then there is
nothing to measure this on. The prices are estimates.

The cheapest model that is OK on all of this is saved to
`config/judge_calibration.yaml`. If there is none, the command says so, saves
nothing and exits with code 1. (Code 2 means there was something to fix, such
as the CSV.)

If a model leaves images unanswered that are needed to judge it, and no cheaper model is already OK,
no model is approved: the command names those images and exits with code 1.
Run it again. If the same images keep failing
(a model can refuse one), remove those rows from the CSV.

A missing answer can't protect a model that is already out: if it would fall
short even with every missing answer right, it counts as not good enough.

**An approval you already have** is only taken away when this run proves
something against that model: a row says NOT GOOD ENOUGH, or it says NOT WORTH
IT. With `--yes` the file is then deleted and the command says why (a dearer
model that is OK gets a new file). Without `--yes` it only tells you.
CAN'T TELL, or a CSV without all-good images, never removes an approval, so
trying a small CSV is safe. Do keep `--yes` for the full CSV: a few images can
look like proof by bad luck. To get a file back, run again with the full CSV;
its answers are saved, so that is free.

## 5. After a model is approved

The next run uses the file by itself, as long as it approves a model that is
cheaper than the rubric's `model`. The log then says `judge.two_tiers` at the
start. For each image:

1. The cheaper model answers every check, three times as usual.
2. If all its answers on the required checks are "pass", the image passes.
3. If any answer is "fail", the rubric's `model` judges the whole image again,
   also three times, and only its answers count. So the cheaper model can't
   reject an image by itself.
4. If the cheaper model gives no usable answer, the rubric's `model` judges the
   whole image, as it does without calibration.

**The 5% spot check.** The rubric's `model` also judges 5% of the images the
cheaper model passed. Which ones depends only on the asset's id, so a repeated
run checks the same ones. When both pass the image, the log says
`judge.spot_check_agreed`. When they don't, it says
`judge.spot_check_disagreed` and the image is parked for a person. In a
sequence, one such frame parks the whole sequence.

**What to do about a disagreement:** look at the parked image.

- The image is fine: accept it. The cheaper model was right.
- The image is bad: the cheaper model missed it, and has probably passed
  others like it that weren't checked. One now and then is expected, because
  calibration allows some misses. If the bad ones come to more than a
  few, or they are all the same kind of mistake, add those
  images to your CSV with the right labels and calibrate again.

**To switch it off,** delete `config/judge_calibration.yaml`. The rubric's
`model` then judges everything, from the next run on.

If the file can't be used, the log says `judge.calibration_ignored` with the
reason, and the rubric's `model` judges everything. The usual reason is that
the rubric has changed since, or its `model`: calibrate again.

## The result file

```yaml
model: claude-sonnet-5
second_model: claude-opus-5       # judges again what the first one fails; empty if `model` judges alone
rule: 'any fail vote of model: second_model decides every check'
votes: 3                          # answers per image, majority counts
target_miss_rate: 0.15
images: 200                       # labelled images this model answered
date: '2026-12-27'
checks:                           # one entry per required check
  subject_present:
    human_failures: 45
    missed: 0
    human_passes: 155
    false_rejects: 4
rubric_hash: 66ea07d5a819b8dd     # fingerprint of what the judge was asked
```

The judge works out the miss rates from these counts itself. It ignores a file
that is damaged, incomplete or doesn't prove what it claims, and the log says
`judge.calibration_ignored`.

`rule` says how the two models work together. If a later version changes that,
the file stops counting: calibrate again, which is free while the saved answers
still count.

If `rubric_hash` no longer matches, the file is out of date and the judge
ignores it: calibrate again. The hash covers everything sent to the judge
except the image and its brief: the questions, the example images, `effort`,
`max_image_edge_px`, and the prompt text inside `claude_judge.py`. It also
covers which checks are decided by code, and their limits. A new version of the
Anthropic library can change it too, if it changes what is sent.
