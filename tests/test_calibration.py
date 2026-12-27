"""Tests for calibration.py. The real ClaudeJudge runs against a fake client:
no network, no API key, no spend."""

from __future__ import annotations

import base64
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from comfy_controller.adapters.claude_judge import ClaudeJudge, RubricConfig
from comfy_controller.calibration import CalibrationError, load_labels, main, rubric_hash, wilson
from comfy_controller.models import CheckResult, QCVerdict

CHEAP, DEAR, DEAREST = "claude-sonnet-5", "claude-opus-5", "claude-dearest"
CHECKS = ["subject_present", "anatomy_correct"]

RUBRIC = {
    "model": DEAR,
    "cost_lever_model": CHEAP,
    "self_consistency": {"n": 3},
    "checks": [
        {"name": "subject_present", "question": "Is the subject visible?"},
        {"name": "anatomy_correct", "question": "Is the anatomy right?"},
        {"name": "appeal", "question": "Is it appealing?", "required": False},
    ],
    "prefilter": {"max_palette_distance": 0, "edge_density_threshold": 1.0},
    "pricing": {
        DEAR: {"input_per_mtok": 5.0, "output_per_mtok": 25.0},
        CHEAP: {"input_per_mtok": 2.0, "output_per_mtok": 10.0},
        DEAREST: {"input_per_mtok": 50.0, "output_per_mtok": 250.0},
    },
}


class FakeClient:
    """Answers with the human label, except that a model in `blind` passes everything.
    `fail_after` makes every later call crash, like a killed process. `refuse_after`
    limits how many calls a model answers. `split` is the three votes a model gives
    on every check a person failed."""

    def __init__(
        self,
        truth: dict[bytes, dict[str, bool]],
        *,
        blind: tuple[str, ...] = (),
        fail_after: int | None = None,
        refuse_after: dict[str, int] | None = None,
        split: dict[str, list[bool]] | None = None,
    ):
        self.messages = self
        self.truth, self.blind, self.fail_after = truth, blind, fail_after
        self.refuse_after, self.split = refuse_after or {}, split or {}
        self.sees: dict[str, dict[bytes, dict[str, bool]]] = {}  # a model's own answers, if not the truth
        self.calls: Counter[str] = Counter()
        self.votes: Counter[tuple[str, bytes]] = Counter()

    async def create(self, *, model: str, messages: list[dict[str, Any]], **_: Any) -> Any:
        if self.fail_after is not None and self.calls.total() >= self.fail_after:
            raise KeyboardInterrupt
        self.calls[model] += 1
        if self.calls[model] > self.refuse_after.get(model, self.calls[model]):
            return SimpleNamespace(stop_reason="refusal", content=[], usage=None)
        image = base64.b64decode(messages[0]["content"][0]["source"]["data"])
        labels = {c: True for c in CHECKS} if model in self.blind else self.sees.get(model, self.truth)[image]
        if model in self.split:
            labels = {c: p or self.split[model][self.votes[model, image]] for c, p in labels.items()}
            self.votes[model, image] += 1
        checks = [CheckResult(name=c, evidence="described in enough detail", passed=p) for c, p in labels.items()]
        text = SimpleNamespace(type="text", text=QCVerdict(checks=checks).model_dump_json())
        return SimpleNamespace(stop_reason="end_turn", content=[text], usage=None)


class Setup:
    """A rubric, and `failures` bad images per check plus `clean` good ones."""

    def __init__(self, folder: Path, *, failures: int = 25, clean: int = 5) -> None:
        self.rubric = folder / "rubric.yaml"
        self.rubric.write_text(yaml.safe_dump(RUBRIC))
        self.labels = folder / "labels.csv"
        self.out = folder / "judge_calibration.yaml"
        self.truth: dict[bytes, dict[str, bool]] = {}
        rows = ["path,brief," + ",".join(CHECKS)]
        kinds = [{c: c != bad for c in CHECKS} for bad in CHECKS for _ in range(failures)]
        kinds += [{c: True for c in CHECKS}] * clean
        rng = np.random.default_rng(0)
        for i, labels in enumerate(kinds):
            path = folder / f"{i}.png"
            Image.fromarray(rng.integers(60, 200, (32, 32, 3), dtype=np.uint8)).save(path)
            self.truth[path.read_bytes()] = labels
            rows.append(f"{i}.png,a student in a room," + ",".join("pass" if p else "fail" for p in labels.values()))
        self.labels.write_text("\n".join(rows) + "\n")

    def run(self, client: FakeClient, *extra: str) -> int:
        return main(["--labels", str(self.labels), "--rubric", str(self.rubric), *extra], client=client)


# --------------------------------------------------------------------- numbers


@pytest.mark.parametrize(
    ("hits", "n", "low", "high"),
    # Newcombe (1998), Statistics in Medicine 17:857, Table I, Wilson score method.
    [(81, 263, 0.2553, 0.3662), (15, 148, 0.0624, 0.1605), (0, 20, 0.0, 0.1611), (1, 29, 0.0061, 0.1718)],
)
def test_wilson_matches_published_values(hits: int, n: int, low: float, high: float) -> None:
    assert wilson(hits, n) == pytest.approx((low, high), abs=5e-5)


def test_wilson_knows_nothing_without_data() -> None:
    assert wilson(0, 0) == (0.0, 1.0)


# -------------------------------------------------------------------- choosing


def test_cheaper_model_wins_when_it_qualifies(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    client = FakeClient(s.truth)

    assert s.run(client, "--yes") == 0

    assert client.calls == {CHEAP: 55 * 3, DEAR: 55 * 3}
    result = yaml.safe_load(s.out.read_text())
    assert (result["model"], result["votes"], result["images"]) == (CHEAP, 3, 55)
    assert result["rubric_hash"] == rubric_hash(RubricConfig.from_yaml(s.rubric))
    assert result["checks"]["anatomy_correct"] == {
        "human_failures": 25,
        "missed": 0,
        "human_passes": 30,
        "false_rejects": 0,
    }


def test_cheap_but_inaccurate_model_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)

    assert s.run(FakeClient(s.truth, blind=(CHEAP,)), "--yes") == 0

    assert yaml.safe_load(s.out.read_text())["model"] == DEAR
    assert "NOT GOOD ENOUGH: may miss up to 100%" in capsys.readouterr().out


def test_no_model_qualifies(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)

    assert s.run(FakeClient(s.truth, blind=(CHEAP, DEAR)), "--yes") == 1

    assert not s.out.exists()
    assert "No model was approved" in capsys.readouterr().out


def test_disproved_approval_is_deleted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)
    s.out.write_text(yaml.safe_dump({"model": CHEAP}))

    assert s.run(FakeClient(s.truth, blind=(CHEAP, DEAR)), "--yes") == 1

    assert not s.out.exists()
    assert f"Deleted {s.out}" in capsys.readouterr().out


def test_approval_of_a_model_not_in_this_run_is_kept(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)
    s.out.write_text(yaml.safe_dump({"model": "claude-old"}))

    assert s.run(FakeClient(s.truth, blind=(CHEAP, DEAR)), "--yes", "--models", CHEAP) == 1

    assert yaml.safe_load(s.out.read_text()) == {"model": "claude-old"}
    assert "still approves claude-old" in capsys.readouterr().out


def test_an_approval_is_never_removed_without_yes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)
    assert s.run(FakeClient(s.truth), "--yes") == 0
    approval = s.out.read_text()
    flipped = s.labels.read_text().replace("pass,pass", "pass,fail")  # now both models miss 5 bad images
    s.labels.write_text(flipped)

    assert s.run(FakeClient(s.truth)) == 1  # every answer is saved, so nothing needs buying
    assert s.out.read_text() == approval
    assert "anatomy_correct: NOT GOOD ENOUGH" in (out := capsys.readouterr().out) and "Add --yes to remove" in out

    assert s.run(FakeClient(s.truth), "--yes") == 1
    assert not s.out.exists()
    assert f"Deleted {s.out}: it approved {CHEAP}, which fell short here (anatomy_correct: NOT GOOD" in capsys.readouterr().out


def test_a_dearer_model_does_not_replace_an_approval_without_yes(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.out.write_text(yaml.safe_dump({"model": CHEAP}))
    s.run(FakeClient(s.truth, blind=(CHEAP,)), "--yes")  # buys the answers
    assert yaml.safe_load(s.out.read_text())["model"] == DEAR
    s.out.write_text(yaml.safe_dump({"model": CHEAP}))

    assert s.run(FakeClient(s.truth)) == 1

    assert yaml.safe_load(s.out.read_text()) == {"model": CHEAP}


@pytest.mark.parametrize("trial", ["5 rows", "--target 0.1", "no good images"])
def test_too_few_images_never_remove_an_approval(tmp_path: Path, capsys: pytest.CaptureFixture[str], trial: str) -> None:
    s = Setup(tmp_path)
    assert s.run(FakeClient(s.truth), "--yes") == 0
    approval = s.out.read_text()
    rows = s.labels.read_text().splitlines()
    if trial == "5 rows":
        s.labels.write_text("\n".join(rows[:6]))
    elif trial == "no good images":
        s.labels.write_text("\n".join(rows[:-5]))
    target = ["--target", "0.1"] if trial == "--target 0.1" else []

    for yes in ([], ["--yes"]):
        assert s.run(FakeClient(s.truth), *target, *yes) == 1
        assert s.out.read_text() == approval
        assert "too few images to say anything against it" in capsys.readouterr().out


def test_disproved_approval_is_deleted_even_if_another_model_has_a_gap(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.out.write_text(yaml.safe_dump({"model": CHEAP}))

    assert s.run(FakeClient(s.truth, blind=(CHEAP,), refuse_after={DEAR: 55 * 3 - 1}), "--yes") == 1

    assert not s.out.exists()


@pytest.mark.parametrize("blind", [(), (CHEAP,)])
def test_unanswered_images_block_approval(tmp_path: Path, capsys: pytest.CaptureFixture[str], blind: tuple[str, ...]) -> None:
    """One vote short on the last image, from the model that would otherwise be decided next."""
    s = Setup(tmp_path)
    s.out.write_text("model: from an earlier run\n")
    short = DEAR if blind else CHEAP

    assert s.run(FakeClient(s.truth, blind=blind, refuse_after={short: 55 * 3 - 1}), "--yes") == 1

    assert s.out.read_text() == "model: from an earlier run\n"
    out = capsys.readouterr().out
    assert f"{short}: 54 of 55 images answered" in out
    assert f"{short} did not answer for 1 images: 54.png" in out


def test_unanswered_images_of_a_dearer_model_do_not_matter(tmp_path: Path) -> None:
    s = Setup(tmp_path)

    assert s.run(FakeClient(s.truth, refuse_after={DEAREST: 10}), "--yes", "--models", CHEAP, DEAR, DEAREST) == 0

    assert yaml.safe_load(s.out.read_text())["model"] == CHEAP


@pytest.mark.parametrize(("split", "exit_code"), [([True, False, False], 0), ([False, True, True], 1)])
def test_a_model_alone_is_measured_by_its_majority(tmp_path: Path, split: list[bool], exit_code: int) -> None:
    s = Setup(tmp_path)

    assert s.run(FakeClient(s.truth, blind=(CHEAP,), split={DEAR: split}), "--yes") == exit_code

    assert s.out.exists() == (exit_code == 0)


# A cheaper model is measured as it will be used: whatever it fails, the rubric's own model answers again.


def test_one_fail_vote_is_enough_to_catch_an_image(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)

    assert s.run(FakeClient(s.truth, split={CHEAP: [True, True, False]}), "--yes") == 0

    result = yaml.safe_load(s.out.read_text())
    assert (result["model"], result["second_model"]) == (CHEAP, DEAR)
    assert f"any image it fails, {DEAR} judges again" in capsys.readouterr().out


def test_a_catch_the_second_model_overrules_is_a_miss(tmp_path: Path) -> None:
    s = Setup(tmp_path)

    assert s.run(FakeClient(s.truth, blind=(DEAR,)), "--yes") == 1  # CHEAP fails every bad image, 3 votes out of 3

    assert not s.out.exists()


@pytest.mark.parametrize(("rejected", "chosen"), [(0, CHEAP), (2, CHEAP), (4, DEAR), (5, DEAR)])
def test_a_model_that_sends_too_many_good_images_on_saves_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rejected: int, chosen: str
) -> None:
    s = Setup(tmp_path)
    s.out.write_text(yaml.safe_dump({"model": CHEAP}))
    client = FakeClient(s.truth)
    clean = [k for k, labels in s.truth.items() if all(labels.values())]
    client.sees = {CHEAP: {**s.truth, **{k: dict.fromkeys(CHECKS, False) for k in clean[:rejected]}}}

    assert s.run(client, "--yes") == 0

    assert yaml.safe_load(s.out.read_text())["model"] == chosen
    out = capsys.readouterr().out
    assert f"sends {rejected} of 5 all-good images on to {DEAR}" in out
    assert ("NOT WORTH IT" in out) == (chosen == DEAR)


def test_the_spot_check_counts_as_a_cost(tmp_path: Path) -> None:
    """CHEAP costs 40% of DEAR and sends 58.3% on: 98.3% together, but 100.4% with the spot check."""
    s = Setup(tmp_path, clean=12)
    client = FakeClient(s.truth)
    clean = [k for k, labels in s.truth.items() if all(labels.values())]
    client.sees = {CHEAP: {**s.truth, **{k: dict.fromkeys(CHECKS, False) for k in clean[:7]}}}

    assert s.run(client, "--yes") == 0

    assert yaml.safe_load(s.out.read_text())["model"] == DEAR


def test_without_good_images_a_cheaper_model_is_not_approved(tmp_path: Path) -> None:
    s = Setup(tmp_path, clean=0)
    assert s.run(FakeClient(s.truth), "--yes") == 0
    assert yaml.safe_load(s.out.read_text())["model"] == DEAR


def test_the_second_model_is_always_asked_too(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)
    client = FakeClient(s.truth)

    assert s.run(client, "--models", CHEAP) == 1
    out = capsys.readouterr().out
    assert f"{DEAR} is included too" in out and "330 paid calls" in out
    assert s.run(client, "--yes", "--models", CHEAP) == 0
    assert client.calls == {CHEAP: 165, DEAR: 165}


def test_a_gap_in_the_second_model_matters_only_where_it_is_needed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    s = Setup(tmp_path)  # images 50 to 54 are clean, so CHEAP passes them alone
    assert s.run(FakeClient(s.truth, refuse_after={DEAR: 50 * 3}), "--yes") == 0

    s.labels.with_suffix(".votes.jsonl").unlink()
    s.out.unlink()
    assert s.run(FakeClient(s.truth, refuse_after={DEAR: 49 * 3}), "--yes") == 1
    assert f"{DEAR} did not answer for 1 images: 49.png" in capsys.readouterr().out
    assert not s.out.exists()


@pytest.mark.parametrize("dear_is_blind", [True, False])
def test_a_refusal_cannot_save_a_disproved_approval(tmp_path: Path, dear_is_blind: bool) -> None:
    s = Setup(tmp_path)
    s.out.write_text(yaml.safe_dump({"model": CHEAP}))
    blind = (CHEAP, DEAR) if dear_is_blind else (CHEAP,)

    s.run(FakeClient(s.truth, blind=blind, refuse_after={CHEAP: 55 * 3 - 1}), "--yes")

    if dear_is_blind:
        assert not s.out.exists()
    else:  # CHEAP is out for good, so its gap doesn't hold up the next model either
        assert yaml.safe_load(s.out.read_text())["model"] == DEAR


def test_the_second_model_decides_the_whole_image(tmp_path: Path) -> None:
    """CHEAP passes every bad subject but objects to the anatomy there. DEAR then sees both."""
    s = Setup(tmp_path)
    client = FakeClient(s.truth)
    client.sees = {CHEAP: {
        k: {"subject_present": True, "anatomy_correct": labels["anatomy_correct"] and labels["subject_present"]}
        for k, labels in s.truth.items()
    }}

    assert s.run(client, "--yes") == 0

    result = yaml.safe_load(s.out.read_text())
    assert (result["model"], result["checks"]["subject_present"]["missed"]) == (CHEAP, 0)
    assert RubricConfig.from_yaml(s.rubric).first_tier_model == CHEAP


def test_an_approval_survives_answers_that_could_still_support_it(tmp_path: Path) -> None:
    """An outage: CHEAP is right as far as it got, but it didn't get far."""
    s = Setup(tmp_path)
    s.out.write_text(yaml.safe_dump({"model": CHEAP}))

    assert s.run(FakeClient(s.truth, refuse_after={CHEAP: 9, DEAR: 9}), "--yes") == 1

    assert yaml.safe_load(s.out.read_text()) == {"model": CHEAP}


def test_a_gap_in_the_second_model_cannot_save_a_disproved_approval(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.out.write_text(yaml.safe_dump({"model": CHEAP}))

    client = FakeClient(s.truth, refuse_after={DEAR: 49 * 3})
    # CHEAP misses every bad subject and catches every bad anatomy.
    client.sees = {CHEAP: {k: {**labels, "subject_present": True} for k, labels in s.truth.items()}}

    assert s.run(client, "--yes") == 1

    assert not s.out.exists()


def test_order_of_models_does_not_matter(tmp_path: Path) -> None:
    s = Setup(tmp_path)

    assert s.run(FakeClient(s.truth), "--yes", "--models", DEAR, CHEAP) == 0

    assert yaml.safe_load(s.out.read_text())["model"] == CHEAP


def test_image_the_pre_check_rejects_is_left_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)
    Image.new("RGB", (32, 32)).save(tmp_path / "black.png")
    with s.labels.open("a") as f:
        f.write("black.png,a student in a room,fail,fail\n")
    client = FakeClient(s.truth)

    assert s.run(client, "--yes") == 0

    assert client.calls.total() == 330
    assert yaml.safe_load(s.out.read_text())["images"] == 55
    assert "1 images left out" in (out := capsys.readouterr().out) and "black.png" in out


def test_too_few_failures_is_unknown_not_a_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path, failures=21)

    assert s.run(FakeClient(s.truth), "--yes") == 1  # every answer was right

    assert not s.out.exists()
    assert "CAN'T TELL: 21 human failures, need at least 22" in capsys.readouterr().out


def test_an_approval_cut_off_anywhere_is_ignored(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.run(FakeClient(s.truth), "--yes")
    whole = s.out.read_text()
    assert RubricConfig.from_yaml(s.rubric).first_tier_model == CHEAP

    for length in range(len(whole) - 1):  # without only its last line break, it is still whole
        s.out.write_text(whole[:length])
        assert RubricConfig.from_yaml(s.rubric).first_tier_model is None, whole[:length]


@pytest.mark.parametrize("text", ["", "[]", "model: [", "just text", "model: [a, b]", "model: !!bool maybe", "[" * 5000])
def test_a_damaged_approval_does_not_stop_calibration(tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str) -> None:
    s = Setup(tmp_path)
    s.out.write_text(text)

    assert s.run(FakeClient(s.truth, blind=(CHEAP, DEAR)), "--yes") == 1
    assert "can't be read, so the judge ignores it" in capsys.readouterr().out


# -------------------------------------------------------------- money and cache


def test_without_yes_nothing_is_called(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)
    client = FakeClient(s.truth)

    assert s.run(client) == 1

    assert not client.calls
    out = capsys.readouterr().out
    # 330 calls; per call 1,501 tokens in and 700 out: 165 x ($0.010002 + $0.025005)
    assert "330 paid calls" in out and "about $5.78" in out and "Nothing was spent" in out


def test_second_run_is_free_and_needs_no_yes(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.run(FakeClient(s.truth), "--yes")
    again = FakeClient(s.truth)

    assert s.run(again) == 0
    assert not again.calls


def test_crash_keeps_the_votes_already_paid_for(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        s.run(FakeClient(s.truth, fail_after=30), "--yes")
    cache = s.labels.with_suffix(".votes.jsonl")
    with cache.open("a") as f:
        f.write('\n{"image": "cut sho')
    resumed = FakeClient(s.truth)

    assert s.run(resumed, "--yes") == 0

    assert resumed.calls.total() == 330 - 30
    assert sum(1 for line in cache.read_text().splitlines() if line.endswith("}}")) == 330


def test_changed_question_is_asked_again(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.run(FakeClient(s.truth), "--yes")
    s.rubric.write_text(s.rubric.read_text().replace("Is the anatomy right?", "Are the hands right?"))
    again = FakeClient(s.truth)

    s.run(again, "--yes")

    assert again.calls.total() == 330


def _hash(s: Setup, **changes: Any) -> str:
    s.rubric.write_text(yaml.safe_dump({**RUBRIC, **changes}))
    return rubric_hash(RubricConfig.from_yaml(s.rubric))


def test_the_hash_covers_everything_the_judge_is_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = Setup(tmp_path, failures=1)
    lighting = {"name": "lighting_quality", "question": "Is the light good?"}
    same = _hash(s)
    hashes = [
        same,
        _hash(s, max_image_edge_px=1568),
        _hash(s, effort="high"),
        _hash(s, checks=[*RUBRIC["checks"], lighting]),
        _hash(s, checks=[*RUBRIC["checks"], {**lighting, "question": "Is it lit?"}]),
        _hash(s, checks=[{**RUBRIC["checks"][0], "exemplar_images": ["0.png"]}, *RUBRIC["checks"][1:]]),
    ]
    monkeypatch.setattr("comfy_controller.adapters.claude_judge._NO_BRIEF", "No brief.")
    hashes.append(_hash(s))
    monkeypatch.undo()
    build = ClaudeJudge._build_system_blocks
    monkeypatch.setattr(ClaudeJudge, "_build_system_blocks", lambda self: [*build(self), {"type": "text", "text": "Be kind."}])
    hashes.append(_hash(s))
    monkeypatch.undo()

    assert len(set(hashes)) == len(hashes)
    assert _hash(s) == same
    # Moving a check between Claude and code changes the prompt; the model's price or name doesn't.
    by_code = [*RUBRIC["checks"], {**lighting, "decided_by": "code"}]
    code_hashes = [_hash(s, checks=by_code)] + [
        _hash(s, checks=by_code, prefilter={**RUBRIC["prefilter"], limit: 1})
        for limit in ("max_clipped_fraction", "max_palette_delta_e")
    ]
    assert len({*code_hashes, *hashes}) == len(code_hashes) + len(hashes)
    assert _hash(s, model=CHEAP) == same


def test_changed_prompt_is_asked_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = Setup(tmp_path)
    s.run(FakeClient(s.truth), "--yes")
    monkeypatch.setattr("comfy_controller.adapters.claude_judge._NO_BRIEF", "No brief.")
    again = FakeClient(s.truth)

    s.run(again, "--yes")

    assert again.calls.total() == 330


def test_a_code_check_is_measured_afresh_for_free(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)
    s.labels.write_text(s.labels.read_text().replace("anatomy_correct", "lighting_quality"))
    rubric = {**RUBRIC, "checks": [RUBRIC["checks"][0], {"name": "lighting_quality", "question": "?", "decided_by": "code"}]}
    s.rubric.write_text(yaml.safe_dump(rubric))

    assert s.run(FakeClient(s.truth), "--yes") == 1  # no picture is blown out, so code misses all 25
    assert capsys.readouterr().out.count("lighting_quality        25/25") == 2  # both models

    s.rubric.write_text(yaml.safe_dump({**rubric, "prefilter": {**RUBRIC["prefilter"], "max_clipped_fraction": -1.0}}))
    again = FakeClient(s.truth)
    assert s.run(again) == 0  # now it fails every picture, good ones too, so it misses none
    assert not again.calls


def test_nothing_to_calibrate_when_code_decides_everything(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path, failures=1)
    s.rubric.write_text(yaml.safe_dump({**RUBRIC, "checks": [{"name": "lighting_quality", "question": "?", "decided_by": "code"}]}))
    assert s.run(FakeClient(s.truth), "--yes") == 2
    assert "no model to choose" in capsys.readouterr().err


# ------------------------------------------------------------------ label files


@pytest.fixture()
def picture(tmp_path: Path) -> Path:
    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(path)
    return path


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "column \"path\" is missing"),
        ("path,subject_present\na.png,pass\n", 'column "anatomy_correct" is missing'),
        ("path,subject_present,anatomy_corect\n", 'column "anatomy_corect" is not a required check'),
        ("path,subject_present,anatomy_correct,path\n", 'column "path" appears 2 times'),
        ("path,subject_present,anatomy_correct\na.png,pass,maybe\n", 'row 2: "anatomy_correct" must be pass or fail, not "maybe"'),
        ("path,subject_present,anatomy_correct\na.png,pass\n", 'row 2: "anatomy_correct" must be pass or fail, not ""'),
        ("path,subject_present,anatomy_correct\nb.png,pass,pass\n", 'row 2: cannot open the image "b.png"'),
        ("path,brief,subject_present,anatomy_correct\na.png,a desk, a lamp,pass,pass\n", "row 2: too many columns"),
        ("path,subject_present,anatomy_correct\na.png,pass,pass\n,,\na.png,pass,fail\n", "row 4: same image and brief as row 2"),
        ("path,subject_present,anatomy_correct\n", "there are no images in it"),
    ],
)
def test_bad_csv_says_what_to_fix(tmp_path: Path, picture: Path, text: str, message: str) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text(text)
    with pytest.raises(CalibrationError) as exc:
        load_labels(labels, CHECKS)
    assert message in str(exc.value)


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_half_copied_image_is_named(tmp_path: Path, suffix: str) -> None:
    whole = tmp_path / f"whole{suffix}"
    Image.effect_noise((64, 64), 50).save(whole)
    (tmp_path / f"half{suffix}").write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    labels = tmp_path / "labels.csv"
    labels.write_text(f"path,subject_present,anatomy_correct\nhalf{suffix},pass,pass\n")
    with pytest.raises(CalibrationError, match=f'row 2: cannot open the image "half{suffix}".*truncated'):
        load_labels(labels, CHECKS)


@pytest.mark.parametrize(("text", "message"), [("checks: [", "rubric.yaml"), ("checks: []", "required")])
def test_broken_rubric_gives_an_error_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    s = Setup(tmp_path)
    s.rubric.write_text(text)

    assert s.run(FakeClient(s.truth)) == 2
    assert message in capsys.readouterr().err


def test_excel_file_is_not_a_csv(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_bytes(b"PK\x03\x04\xff\xfe\x00")
    with pytest.raises(CalibrationError, match="CSV UTF-8"):
        load_labels(labels, CHECKS)


def test_csv_saved_by_excel_loads(tmp_path: Path, picture: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text('path,brief,subject_present,anatomy_correct\r\na.png,"a desk, a lamp",PASS, Fail\r\n,,,\r\n', "utf-8-sig")

    (image,) = load_labels(labels, CHECKS)

    assert image.path == picture
    assert image.brief == "a desk, a lamp"
    assert image.labels == {"subject_present": True, "anatomy_correct": False}


def test_errors_reach_the_user_as_one_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = Setup(tmp_path)
    client = FakeClient(s.truth)

    assert s.run(client, "--yes", "--models", "claude-unknown") == 2
    assert "no price for claude-unknown" in capsys.readouterr().err
    assert s.run(client, "--yes", "--target", "15") == 2
    assert not client.calls


def test_votes_file_holds_the_raw_answers(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.run(FakeClient(s.truth), "--yes")

    entry = json.loads(s.labels.with_suffix(".votes.jsonl").read_text().splitlines()[1])

    assert entry["model"] == CHEAP
    assert entry["votes"] == {"subject_present": False, "anatomy_correct": True}
