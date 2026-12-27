"""Pick the cheapest judge model that is accurate enough, using hand-labelled images.

    python -m comfy_controller.calibration --labels labels.csv         # shows the cost only
    python -m comfy_controller.calibration --labels labels.csv --yes   # runs it

docs/calibration.md covers the CSV format, how to read the table, and the
shape of the `judge_calibration.yaml` this writes next to the rubric.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, TextIO

import yaml
from PIL import Image

from .adapters import prefilter
from .adapters.claude_judge import ClaudeJudge, CostTracker, RubricConfig, build_client, rubric_hash
from .config import ConfigError
from .models import Asset
from .ports import JudgeUnavailable

_Z95 = 1.959964

# Rough sizes for the cost estimate; the real spend is printed after a run.
_TEXT_TOKENS = 1500
_REPLY_TOKENS = 700
_PX_PER_TOKEN = 750
_MAX_IMAGE_TOKENS = 4784

Vote = dict[str, bool]  # check name -> passed
Votes = dict[tuple[str, str, str], list[Vote]]  # (image key, model, rubric hash) -> answers


class CalibrationError(RuntimeError):
    """A problem the person running this can fix; the message says how."""


@dataclass(frozen=True)
class LabelledImage:
    path: Path
    brief: str
    labels: Vote
    key: str  # hash of the image and its brief, i.e. of what the judge is asked about
    tokens: int


# --------------------------------------------------------------------- labels


def load_labels(csv_path: Path, required: list[str]) -> list[LabelledImage]:
    try:
        # utf-8-sig: Excel puts an invisible marker in front of the first column name.
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise CalibrationError(f'{csv_path} is not a plain CSV file. Save it as "CSV UTF-8".') from exc

    header = [h.strip() for h in rows[0]] if rows else []
    problems = [f'column "{c}" is missing' for c in ("path", *required) if c not in header]
    for name, times in Counter(h for h in header if h).items():
        if name not in ("path", "brief", *required):
            problems.append(f'column "{name}" is not a required check in the rubric; fix the spelling or remove it')
        elif times > 1:
            problems.append(f'column "{name}" appears {times} times')
    if problems:
        raise CalibrationError(_problem_list(csv_path, problems))

    images: list[LabelledImage] = []
    first_row: dict[str, int] = {}
    for number, cells in enumerate(rows[1:], 2):  # numbered as a spreadsheet shows them
        if not any(c.strip() for c in cells):
            continue
        if any(c.strip() for c in cells[len(header) :]):
            problems.append(f'row {number}: too many columns. A brief with a comma needs "double quotes" around it')
            continue
        row = {h: c.strip() for h, c in zip(header, cells)}
        labels = {c: row.get(c, "").lower() for c in required}
        problems += [
            f'row {number}: "{c}" must be pass or fail, not "{v}"' for c, v in labels.items() if v not in ("pass", "fail")
        ]
        name = row.get("path", "")
        path = csv_path.parent / name
        try:
            with Image.open(path) as img:
                img.load()  # a half-copied file only fails here
                width, height = img.size
            content = path.read_bytes()
        except OSError as exc:
            problems.append(f'row {number}: cannot open the image "{name}" ({exc})')
            continue
        brief = row.get("brief", "")
        key = hashlib.sha256(content + b"\0" + brief.encode()).hexdigest()
        if key in first_row:
            problems.append(f"row {number}: same image and brief as row {first_row[key]}; remove one")
        first_row.setdefault(key, number)
        tokens = min(width * height // _PX_PER_TOKEN, _MAX_IMAGE_TOKENS)
        images.append(LabelledImage(path, brief, {c: v == "pass" for c, v in labels.items()}, key, tokens))

    if not images and not problems:
        problems.append("there are no images in it")
    if problems:
        raise CalibrationError(_problem_list(csv_path, problems))
    return images


def _problem_list(csv_path: Path, problems: list[str]) -> str:
    return f"please fix {csv_path}:\n" + "\n".join(f"  - {p}" for p in problems)


# ----------------------------------------------------------------------- votes


def load_votes(cache_path: Path) -> Votes:
    votes: Votes = defaultdict(list)
    for line in cache_path.read_text().splitlines() if cache_path.exists() else ():
        try:
            entry = json.loads(line)
        except ValueError:  # a line cut short by a crash
            continue
        votes[entry["image"], entry["model"], entry["rubric"]].append(entry["votes"])
    return votes


async def _ask(judge: ClaudeJudge, image: LabelledImage, key: tuple[str, str, str], votes: Votes, cache: TextIO) -> str | None:
    """Buys one vote and saves it at once. Returns the reason if there was no answer."""
    # The id goes into the prompt, so a file name like "bad_hand.png" must not be in it.
    asset = Asset(id=image.key[:8], workflow="calibration", inputs={"brief": image.brief} if image.brief else {})
    try:
        verdict = await judge.judge(asset, [image.path])
    except JudgeUnavailable as exc:
        return str(exc)
    vote = {c.name: c.passed for c in verdict.checks}
    # Newline first, so a line cut short by a crash can't swallow this one.
    cache.write("\n" + json.dumps({"image": key[0], "model": key[1], "rubric": key[2], "votes": vote}))
    cache.flush()
    votes[key].append(vote)
    return None


async def collect_votes(
    todo: list[tuple[LabelledImage, str, int]], rubric: RubricConfig, client: Any, votes: Votes, cache_path: Path
) -> None:
    """`todo` is (image, model, number of votes still needed)."""
    cost = CostTracker(rubric.pricing, rubric.cache_read_multiplier, rubric.cache_write_multiplier)
    # With one vote per call, the judge's combined verdict is the raw vote.
    judges = {
        model: ClaudeJudge(client, dataclasses.replace(rubric, model=model, self_consistency_n=1), cost_tracker=cost)
        for _, model, _ in todo
    }
    version = rubric_hash(rubric)
    failures: Counter[str] = Counter()
    with cache_path.open("a") as cache:
        for image, model, missing in todo:
            key = (image.key, model, version)
            results = await asyncio.gather(*[_ask(judges[model], image, key, votes, cache) for _ in range(missing)])
            failures.update(r for r in results if r)
    print(f"Spent ${cost.total_usd:.2f}.")
    for reason, count in failures.most_common():
        print(f"  {count} calls gave no answer: {reason}")
    if failures:
        print("  Run the same command again to retry only those.")


# -------------------------------------------------------------------- analysis


def wilson(hits: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for hits/n."""
    if n == 0:
        return 0.0, 1.0
    p, z2 = hits / n, _Z95**2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = _Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def failures_needed(target: float) -> int:
    """With fewer human failures than this, even a judge that misses none can't prove itself."""
    return math.floor(_Z95**2 * (1 / target - 1)) + 1


def would_pass(check: str, first: list[Vote], second: list[Vote] | None) -> bool:
    """What a run would do with this check. `second` is None when one model decides alone:
    then the majority counts. With two (see ClaudeJudge.judge), the first model passes a
    check only if all its votes do; otherwise the second model's majority decides."""
    if second is not None:
        if all(v[check] for v in first):
            return True
        first = second
    return sum(v[check] for v in first) > len(first) / 2


def measure(check: str, answers: list[tuple[LabelledImage, Vote]]) -> dict[str, int]:
    """What a run would pass against the human label, for one check."""
    judged = [(image.labels[check], passed[check]) for image, passed in answers]
    on_fails = [judge for human, judge in judged if not human]
    on_passes = [judge for human, judge in judged if human]
    missed, rejected = sum(on_fails), len(on_passes) - sum(on_passes)
    return {
        "human_failures": len(on_fails),
        "missed": missed,
        "human_passes": len(on_passes),
        "false_rejects": rejected,
    }


def problem_with(missed: int, human_failures: int, target: float) -> str | None:
    """Why a check with these counts does not clear the target, or None if it does."""
    if human_failures < failures_needed(target):
        return f"CAN'T TELL: {human_failures} human failures, need at least {failures_needed(target)}"
    if (worst := wilson(missed, human_failures)[1]) >= target:
        return f"NOT GOOD ENOUGH: may miss up to {worst:.0%}"
    return None


def _cell(hits: int, n: int) -> str:
    low, high = wilson(hits, n)
    return f"{hits}/{n} ({low:.0%} to {high:.0%})"


# ------------------------------------------------------------------------- CLI


def call_cost(rubric: RubricConfig, model: str, image: LabelledImage) -> float:
    rates = rubric.pricing[model]
    tokens_in = _TEXT_TOKENS + image.tokens + sum(_MAX_IMAGE_TOKENS for c in rubric.checks for _ in c.exemplar_images)
    return (tokens_in * rates["input_per_mtok"] + _REPLY_TOKENS * rates["output_per_mtok"]) / 1_000_000


def run(args: argparse.Namespace, client: Any) -> int:
    if not 0 < args.target < 1:
        raise CalibrationError("--target must be between 0 and 1, for example 0.15")
    try:
        rubric = RubricConfig.from_yaml(args.rubric)
    except yaml.YAMLError as exc:
        raise CalibrationError(f"{args.rubric} is not valid YAML: {exc}") from exc
    checks = [c.name for c in rubric.checks if c.required]
    # The models are only asked these, so moving a limit of a code check doesn't make old votes useless.
    asked = dataclasses.replace(rubric, checks=tuple(c for c in rubric.checks if c.decided_by == "judge"))
    if not asked.required_check_names:
        raise CalibrationError(f"code decides every required check in {args.rubric}, so there is no model to choose")
    models = list(dict.fromkeys(args.models or [rubric.cost_lever_model, rubric.model]))
    if unpriced := [m for m in models if m not in rubric.pricing]:
        raise CalibrationError(f'no price for {", ".join(unpriced)} under "pricing:" in {args.rubric}')

    labelled = load_labels(args.labels, checks)
    images = [i for i in labelled if not prefilter.evaluate([i.path], rubric.prefilter)]
    if left_out := [i.path.name for i in labelled if i not in images]:
        print(f"{len(left_out)} images left out, because the free pre-check rejects them first: {', '.join(left_out)}")
    if rubric.model not in models and any(rubric.votes_first(m) for m in models):
        models.append(rubric.model)
        print(f"{rubric.model} is included too: in a real run it answers again whatever a cheaper model fails.")
    models.sort(key=lambda m: sum(call_cost(rubric, m, i) for i in images))
    for check in checks:
        failed = sum(not i.labels[check] for i in images)
        if failed < failures_needed(args.target):
            print(f"Warning: {check} has {failed} human failures. No model can be approved with fewer than {failures_needed(args.target)}.")

    n, version = max(1, rubric.self_consistency_n), rubric_hash(asked)
    cache_path = args.labels.with_suffix(".votes.jsonl")
    votes = load_votes(cache_path)
    todo = [(i, m, n - len(votes[i.key, m, version])) for m in models for i in images]
    todo = [t for t in todo if t[2] > 0]
    if todo:
        calls = sum(missing for _, _, missing in todo)
        cost = sum(missing * call_cost(rubric, m, i) for i, m, missing in todo)
        print(f"This needs {calls} paid calls to {', '.join(models)}: about ${cost:.2f}.")
        if not args.yes:
            print("Nothing was spent. Add --yes to go ahead.")
            return 1
        if client is None:
            if not (api_key := os.environ.get("ANTHROPIC_API_KEY")):
                raise CalibrationError("ANTHROPIC_API_KEY is not set")
            client = build_client(api_key)
        asyncio.run(collect_votes(todo, asked, client, votes, cache_path))

    # Code's answers are free, so they are measured in every run and not saved with the votes.
    by_code = {
        i.key: {
            c.name: prefilter.decide(c.name, [i.path], rubric.prefilter).passed
            for c in rubric.checks
            if c.required and c.decided_by == "code"
        }
        for i in images
    }

    chosen = blocked = None
    ruled_out: dict[str, list[str]] = {}  # model -> what this run proves against it; can be nothing
    for model in models:  # cheapest first
        # A cheaper model is measured together with the rubric's own, because that is how it will be used.
        second_model = rubric.model if rubric.votes_first(model) else None
        answers, best_case, unanswered, silent = [], [], [], set()
        good = good_sent_on = 0
        for i in images:
            first = votes[i.key, model, version][:n]
            second = votes[i.key, second_model, version][:n] if second_model else None
            # The second model is only needed where the first one failed something.
            second_needed = second is not None and not all(all(v.values()) for v in first)
            if all(i.labels.values()):
                good += 1
                good_sent_on += second_needed and len(first) == n
            # The best a missing answer can still do is agree with the person, but what every
            # vote of the first model passed stays passed, whatever the second one says.
            settled = {c: True for c in asked.required_check_names if len(first) == n and all(v[c] for v in first)}
            passed = i.labels | settled | by_code[i.key]
            if len(first) < n:
                unanswered.append(i.path.name)
                silent.add(model)
            elif second_needed and len(second) < n:
                unanswered.append(i.path.name)
                silent.add(second_model)
            else:
                passed = {c: would_pass(c, first, second) for c in asked.required_check_names} | by_code[i.key]
                answers.append((i, passed))
            best_case.append((i, passed))
        rows = {check: measure(check, answers) for check in checks}
        print(f"\n{model}: {len(answers)} of {len(images)} images answered")
        if second_model:
            print(f"  (what it fails, {second_model} answers again, as in a real run)")
        print(f"  {'check':24}{'bad images missed':24}{'good images rejected':24}result")
        for check, r in rows.items():
            missed = _cell(r["missed"], r["human_failures"])
            rejected = _cell(r["false_rejects"], r["human_passes"])
            print(f"  {check:24}{missed:24}{rejected:24}{problem_with(r['missed'], r['human_failures'], args.target) or 'OK'}")
        # Every image it sends on is paid for twice, so a model that fails nearly everything saves nothing.
        saves = True
        if second_model:
            alone, first_cost = (n * sum(call_cost(rubric, m, i) for i in images) / len(images) for m in (second_model, model))
            both = first_cost + (good_sent_on / good if good else 1) * alone
            saves = both < alone
            print(f"  It sends {'at least ' if model in silent else ''}{good_sent_on} of {good} all-good images on to {second_model}: about ${both:.4f} per image,")
            print(f"  against ${alone:.4f} for {second_model} alone. {'OK' if saves else 'NOT WORTH IT'}")
        # Out for good if it falls short even in the best case: one refused image can't hide that.
        best = [measure(check, best_case) for check in checks]
        problems = [(check, r, problem_with(r["missed"], r["human_failures"], args.target)) for check, r in zip(checks, best)]
        if any(problem for *_, problem in problems) or not saves:
            # Too few images to tell is a reason not to approve a model, but says nothing against it.
            enough = failures_needed(args.target)
            proof = [f"{check}: {problem}" for check, r, problem in problems if problem and r["human_failures"] >= enough]
            if good and not saves:
                proof.append(f"it sends {good_sent_on} of {good} all-good images on: NOT WORTH IT")
            ruled_out[model] = proof
        if chosen or blocked or model in ruled_out:
            continue
        # Refused images are often the hard ones, so numbers without them flatter the model.
        if unanswered:
            blocked = " and ".join(sorted(silent)), unanswered
        else:
            chosen = model, second_model, len(answers), rows

    out = args.rubric.parent / "judge_calibration.yaml"
    if chosen is None:
        if blocked:
            who, unanswered = blocked
            print(f"\n{who} did not answer for {len(unanswered)} images: {', '.join(unanswered)}")
            print("No model was approved. Run the same command again, or remove those rows if they keep failing.")
        else:
            print("\nNo model is OK on everything above. No model was approved.")
    try:
        approved = yaml.safe_load(out.read_text())["model"] if out.exists() else None
    except (ValueError, TypeError, KeyError, yaml.YAMLError):
        approved = ""
    # Approving a dearer model would take the approval of this one away just the same.
    if approved in models and approved in ruled_out and (not chosen or models.index(approved) < models.index(chosen[0])):
        if not ruled_out[approved]:
            print(f"{out} still approves {approved}: this run has too few images to say anything against it. Nothing was changed.")
            return 1
        reasons = "; ".join(ruled_out[approved])
        if not args.yes:
            print(f"{out} still approves {approved}, but it fell short here ({reasons}). Add --yes to remove that approval.")
            return 1
        out.unlink()
        print(f"Deleted {out}: it approved {approved}, which fell short here ({reasons}).")
    elif not chosen and approved is not None:
        if approved and isinstance(approved, str):
            print(f"{out} still approves {approved}, which this run did not test completely.")
        else:
            print(f"{out} can't be read, so the judge ignores it.")
    if not chosen:
        return 1
    model, second_model, count, rows = chosen
    result = {
        "model": model,
        "second_model": second_model,
        "votes": n,
        "target_miss_rate": args.target,
        "images": count,
        "date": date.today().isoformat(),
        "checks": rows,
        "rubric_hash": rubric_hash(rubric),  # last: it shows the judge that the file is complete
    }
    out.write_text("# Written by comfy_controller.calibration. Don't edit by hand.\n" + yaml.safe_dump(result, sort_keys=False))
    print(f"\nApproved: {model}. Saved to {out}")
    return 0


def main(argv: list[str] | None = None, *, client: Any = None) -> int:
    p = argparse.ArgumentParser(prog="python -m comfy_controller.calibration", description=__doc__.splitlines()[0])
    p.add_argument("--labels", type=Path, required=True, help="CSV of hand-labelled images (see docs/calibration.md)")
    p.add_argument("--rubric", type=Path, default=Path("config/rubric.yaml"))
    p.add_argument("--models", nargs="+", help="models to compare (default: the two named in the rubric)")
    p.add_argument("--target", type=float, default=0.15, help="highest acceptable miss rate (default: 0.15)")
    p.add_argument("--yes", action="store_true", help="go ahead: spend the estimated amount, and remove an approval that fell short")
    try:
        return run(p.parse_args(argv), client)
    except (CalibrationError, ConfigError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
