"""Tests for reporting.py (pure logic) and the two NotifierPort adapters.

No network anywhere: Slack is always a fake client/webhook object we inject
and inspect, never the real slack_sdk transport.
"""

from __future__ import annotations

import re
from io import BytesIO

import pytest
from PIL import Image
from slack_sdk.webhook import WebhookResponse

from comfy_controller.adapters.console_notifier import ConsoleNotifier
from comfy_controller.adapters.slack_notifier import SlackNotifier
from comfy_controller.cli import _build_notifier, build_parser
from comfy_controller.config import AppConfig
from comfy_controller.models import (
    Asset,
    AssetRecord,
    AssetState,
    CheckResult,
    ExecutionError,
    QCVerdict,
)
from comfy_controller.reporting import (
    AlertCoalescer,
    build_failure_rate_table,
    build_morning_report,
    error_reason,
    flagged_frame_paths,
    skip_reason,
)

# --------------------------------------------------------------------- helpers


def make_record(
    asset_id: str,
    *,
    workflow: str = "wf.json",
    state: AssetState = AssetState.SAVED,
    attempt: int = 1,
    output_paths: list[str] | None = None,
    last_error: ExecutionError | None = None,
    last_verdict: QCVerdict | None = None,
) -> AssetRecord:
    return AssetRecord(
        asset=Asset(id=asset_id, workflow=workflow),
        state=state,
        attempt=attempt,
        output_paths=output_paths or [],
        last_error=last_error,
        last_verdict=last_verdict,
    )


def make_error(msg: str = "boom") -> ExecutionError:
    return ExecutionError(prompt_id="p1", exception_type="RuntimeError", exception_message=msg)


def make_verdict(*, failed: str = "colour") -> QCVerdict:
    return QCVerdict(
        checks=[
            CheckResult(name="logo", evidence="present", passed=True),
            CheckResult(name=failed, evidence="off-brand", passed=False),
        ],
        critique="colour palette doesn't match brief",
    )


class FakeSlackClient:
    """Stands in for slack_sdk.WebClient. Records every call; can be told to
    raise, to prove a Slack outage never propagates."""

    def __init__(self, *, raise_error: bool = False) -> None:
        self.raise_error = raise_error
        self.messages: list[dict] = []
        self.files: list[dict] = []

    def chat_postMessage(self, *, channel, text, blocks=None, **kwargs):
        if self.raise_error:
            raise RuntimeError("slack is down")
        self.messages.append({"channel": channel, "text": text, "blocks": blocks})
        return {"ok": True}

    def files_upload_v2(self, *, channel, content, filename, title=None, initial_comment=None, **kwargs):
        if self.raise_error:
            raise RuntimeError("slack is down")
        self.files.append({"channel": channel, "filename": filename, "content": content, "initial_comment": initial_comment})
        return {"ok": True}


class FakeWebhookClient:
    """Stands in for slack_sdk.WebhookClient (no file uploads -- webhooks can't)."""

    def __init__(self, *, raise_error: bool = False) -> None:
        self.raise_error = raise_error
        self.status_code = 200
        self.sent: list[dict] = []

    def send(self, *, text, blocks=None, **kwargs):
        if self.raise_error:
            raise RuntimeError("webhook is down")
        self.sent.append({"text": text, "blocks": blocks})
        return WebhookResponse(url="", status_code=self.status_code, body="invalid_blocks", headers={})


# -------------------------------------------------------------- reporting.py


def test_morning_report_groups_by_terminal_state():
    records = [
        make_record("skip-1", state=AssetState.SKIPPED_REVIEW, last_verdict=make_verdict()),
        make_record("wait-1", state=AssetState.PARKED_APPROVAL),
        make_record("judge-1", state=AssetState.JUDGE_UNAVAILABLE, last_error=make_error("429 exhausted")),
        make_record("err-1", state=AssetState.PERMANENT_ERROR, last_error=make_error("missing input.png")),
        make_record("ok-1", state=AssetState.SAVED),
        make_record("inflight-1", state=AssetState.SUBMITTED),
    ]
    report = build_morning_report(None, records, output_folder="/out/batch42")

    assert report.completed_count == 1
    assert report.output_folder == "/out/batch42"
    assert [r.asset.id for r in report.skipped_for_review] == ["skip-1"]
    assert [r.asset.id for r in report.awaiting_approval] == ["wait-1"]
    assert [r.asset.id for r in report.judge_unavailable] == ["judge-1"]
    assert [r.asset.id for r in report.permanent_errors] == ["err-1"]
    assert report.still_in_progress == 1


def test_judge_unavailable_is_never_merged_into_skipped_for_review():
    records = [
        make_record("skip-1", state=AssetState.SKIPPED_REVIEW, last_verdict=make_verdict()),
        make_record("judge-1", state=AssetState.JUDGE_UNAVAILABLE, last_error=make_error("529 overloaded")),
    ]
    report = build_morning_report(None, records)

    skipped_ids = {r.asset.id for r in report.skipped_for_review}
    judge_ids = {r.asset.id for r in report.judge_unavailable}
    assert skipped_ids == {"skip-1"}
    assert judge_ids == {"judge-1"}
    assert skipped_ids.isdisjoint(judge_ids)

    # And the reasons read distinctly: a rubric failure vs. an infra error.
    assert "failed:" in skip_reason(report.skipped_for_review[0])
    assert error_reason(report.judge_unavailable[0]) == "529 overloaded"


async def test_reports_say_why_an_asset_waits_for_a_person(capsys):
    split = QCVerdict(checks=[
        CheckResult(name="logo", evidence="present", passed=True),
        CheckResult(name="_low_confidence", evidence="self-consistency split: logo: 2/3 samples passed", passed=False),
    ])
    records = [
        make_record("same", state=AssetState.PARKED_APPROVAL, last_verdict=make_verdict(),
                    last_error=make_error("a retry would make the same one again")),
        make_record("split", state=AssetState.PARKED_APPROVAL, last_verdict=split),
    ]
    client = FakeSlackClient()
    await SlackNotifier(channel="C1", client=client).morning_report({}, records)
    await ConsoleNotifier().morning_report({}, records)
    for text in (_sections(client.messages[1])[0], capsys.readouterr().out):
        assert "a retry would make the same one again; failed: colour -- colour palette" in text
        assert "the judge's votes were split: logo: 2/3 samples passed" in text


def test_completed_count_prefers_summary_over_records():
    records = [make_record("a", state=AssetState.SAVED)]
    summary = {AssetState.SAVED: 100}
    report = build_morning_report(summary, records)
    # summary is the store's authoritative count and may cover far more
    # successes than the caller bothered attaching detail records for.
    assert report.completed_count == 100


def test_todo_lists_something_for_every_non_empty_bucket():
    records = [
        make_record("wait-1", state=AssetState.PARKED_APPROVAL),
        make_record("judge-1", state=AssetState.JUDGE_UNAVAILABLE, last_error=make_error()),
    ]
    report = build_morning_report(None, records)
    waiting, unjudged = report.todo
    # M8: "approve" meant both "keep it" and "make it again"; each has its own command now.
    assert "comfyctl accept" in waiting and "comfyctl regenerate" in waiting
    assert "never judged" in unjudged and "accept" not in unjudged
    assert "approve " not in waiting + unjudged


def test_todo_commands_work_when_copied():
    states = (AssetState.PARKED_APPROVAL, AssetState.JUDGE_UNAVAILABLE, AssetState.PERMANENT_ERROR, AssetState.SKIPPED_REVIEW)
    report = build_morning_report(None, [make_record(s.value, state=s) for s in states])
    commands = re.findall(r"`comfyctl ([^`]+)`", "\n".join(report.todo))
    assert len(commands) == 6
    for command in commands:
        assert build_parser().parse_args(command.split()).asset_id == "ID"  # exits on a missing --config


def test_todo_says_nothing_needed_on_a_clean_run():
    report = build_morning_report(None, [make_record("ok-1", state=AssetState.SAVED)])
    assert report.todo == ["Nothing needs attention -- all assets completed cleanly."]


async def test_a_halted_night_says_what_is_not_finished(capsys):
    """197 of 200 never ran, and the report said "all assets completed cleanly"."""
    records = [make_record(f"ok-{i}", state=AssetState.SAVED) for i in range(3)]
    records += [make_record(f"todo-{i}", state=AssetState.PENDING, attempt=0) for i in range(196)]
    records += [make_record("stopped", state=AssetState.RETRY_WAIT, attempt=1)]
    summary = {AssetState.SAVED: 3, AssetState.PENDING: 196, AssetState.RETRY_WAIT: 1}

    report = build_morning_report(summary, records)
    assert build_morning_report(summary, []).still_in_progress == 197  # the counts alone are enough
    (todo,) = report.todo
    assert "197 asset(s) are not finished" in todo and "sections 2 and 3" in todo
    assert report.failure_rate[0].attempts == 4  # what never started did not fail

    client = FakeSlackClient()
    await SlackNotifier(channel="C1", client=client).morning_report(summary, records)
    await ConsoleNotifier().morning_report(summary, records)
    for text in (client.messages[0]["text"], str(client.messages[0]["blocks"][1]), capsys.readouterr().out):
        assert "197 not finished" in text


def test_failure_rate_table_arithmetic():
    records = [
        make_record("a1", workflow="a.json", state=AssetState.SAVED, attempt=1),
        make_record("a2", workflow="a.json", state=AssetState.PERMANENT_ERROR, attempt=2),
        make_record("b1", workflow="b.json", state=AssetState.SAVED, attempt=1),
        make_record("b2", workflow="b.json", state=AssetState.SAVED, attempt=1),
    ]
    rows = build_failure_rate_table(records)
    by_label = {r.label: r for r in rows}

    assert by_label["a.json"].attempts == 3   # 1 + 2
    assert by_label["a.json"].successes == 1
    assert by_label["a.json"].failure_rate == pytest.approx(2 / 3)

    assert by_label["b.json"].attempts == 2
    assert by_label["b.json"].successes == 2
    assert by_label["b.json"].failure_rate == 0.0

    assert by_label["TOTAL"].attempts == 5
    assert by_label["TOTAL"].successes == 3
    assert by_label["TOTAL"].failure_rate == pytest.approx(2 / 5)


def test_failure_rate_row_handles_zero_attempts():
    rows = build_failure_rate_table([])
    assert rows == []


def test_flagged_frame_paths_covers_every_flagged_bucket_but_not_completed():
    records = [
        make_record("ok-1", state=AssetState.SAVED, output_paths=["/out/ok.png"]),
        make_record("park-1", state=AssetState.PARKED_APPROVAL, output_paths=["/out/park.png"], last_verdict=make_verdict()),
        make_record("skip-1", state=AssetState.SKIPPED_REVIEW, output_paths=["/out/skip.png"], last_verdict=make_verdict()),
        make_record("judge-1", state=AssetState.JUDGE_UNAVAILABLE, output_paths=["/out/judge.png"], last_error=make_error()),
        make_record("err-1", state=AssetState.PERMANENT_ERROR, output_paths=[], last_error=make_error()),
    ]
    report = build_morning_report(None, records)
    # The images waiting for a decision come first.
    assert [str(p) for p in flagged_frame_paths(report)] == ["/out/park.png", "/out/skip.png", "/out/judge.png"]


# -------------------------------------------------------------- AlertCoalescer


async def test_alert_coalescer_batches_same_title_into_one_sink_call():
    sent: list[tuple[str, list[str]]] = []

    async def sink(title: str, details: list[str]) -> None:
        sent.append((title, details))

    coalescer = AlertCoalescer(sink, window_s=999)  # never fires on its own in this test
    for i in range(50):
        await coalescer.submit("asset failed", f"asset-{i} crashed")
    await coalescer.aclose()

    assert len(sent) == 1
    title, details = sent[0]
    assert title == "asset failed"
    assert len(details) == 50


async def test_alert_coalescer_keeps_distinct_titles_separate():
    sent: list[tuple[str, list[str]]] = []

    async def sink(title: str, details: list[str]) -> None:
        sent.append((title, details))

    coalescer = AlertCoalescer(sink, window_s=999)
    await coalescer.submit("comfyui restarted", "restart 1")
    await coalescer.submit("3 crashes in a row", "asset-9")
    await coalescer.aclose()

    assert {title for title, _ in sent} == {"comfyui restarted", "3 crashes in a row"}
    assert len(sent) == 2


# ------------------------------------------------------------------- SlackNotifier


async def test_slack_batch_started_sends_one_message():
    client = FakeSlackClient()
    notifier = SlackNotifier(channel="C1", client=client)
    await notifier.batch_started(120)
    assert len(client.messages) == 1
    assert "120" in client.messages[0]["text"]


async def test_slack_alert_burst_coalesces_into_one_message_not_fifty():
    client = FakeSlackClient()
    notifier = SlackNotifier(channel="C1", client=client, coalesce_window_s=999)
    for i in range(50):
        await notifier.alert("image failed QC", f"asset-{i}: colour check failed")
    await notifier.aclose()

    assert len(client.messages) == 1
    header = client.messages[0]["blocks"][0]["text"]["text"]
    assert header == "image failed QC (50x)"


async def test_slack_morning_report_sections_and_judge_unavailable_is_distinct():
    client = FakeSlackClient()
    notifier = SlackNotifier(channel="C1", client=client, output_folder="/out/batch42")
    records = [
        make_record("skip-1", state=AssetState.SKIPPED_REVIEW, last_verdict=make_verdict()),
        make_record("wait-1", state=AssetState.PARKED_APPROVAL),
        make_record("judge-1", state=AssetState.JUDGE_UNAVAILABLE, last_error=make_error("429 exhausted")),
        make_record("err-1", state=AssetState.PERMANENT_ERROR, last_error=make_error("missing input.png")),
        make_record("ok-1", state=AssetState.SAVED),
    ]
    summary = {AssetState.SAVED: 1}
    await notifier.morning_report(summary, records)

    text_blocks = [b["text"]["text"] for m in client.messages for b in m["blocks"] if b.get("type") == "section"]
    joined = "\n".join(text_blocks)

    assert "/out/batch42" in joined
    assert "Completed:* 1" in joined
    assert "Awaiting approval (1)" in joined
    assert "Skipped for review (1)" in joined
    assert "Judge unavailable (1)" in joined
    assert "infra issue, not a quality failure" in joined
    assert "Permanent errors (1)" in joined
    # The judge-unavailable reason and the rubric-failure reason must not
    # bleed into each other's section.
    skipped_block = next(t for t in text_blocks if "Skipped for review" in t)
    judge_block = next(t for t in text_blocks if "Judge unavailable" in t)
    assert "429 exhausted" not in skipped_block
    assert "429 exhausted" in judge_block
    assert "colour palette" not in judge_block


def _sections(message: dict) -> list[str]:
    return [b["text"]["text"] for b in message["blocks"] if b["type"] == "section"]


async def test_slack_long_report_arrives_and_says_what_was_cut():
    """slack_sdk raises above 3000 characters per section, and the whole report was lost."""
    verdict = make_verdict().model_copy(update={"critique": "<&>" * 1000})
    states = {
        "Skipped for review": AssetState.SKIPPED_REVIEW, "Awaiting approval": AssetState.PARKED_APPROVAL,
        "Judge unavailable": AssetState.JUDGE_UNAVAILABLE, "Permanent errors": AssetState.PERMANENT_ERROR,
    }
    records = [
        make_record(f"{state.value}-{i}", workflow=f"wf-{i}.json", state=state, last_error=make_error("x" * 4000),
                    last_verdict=verdict if state is AssetState.SKIPPED_REVIEW else None)
        for state in states.values() for i in range(30)
    ] + [make_record("todo", state=AssetState.PENDING)]
    client = FakeSlackClient()
    await SlackNotifier(channel="C1", client=client).morning_report({}, records)

    first, details = client.messages
    for line in build_morning_report({}, records).todo:
        assert line in _sections(first)[-1]  # whole, in a message of its own
    assert all(len(m["blocks"]) <= 50 and len(str(m["blocks"])) < 12_000 for m in client.messages)
    for title in states:
        section = next(t for t in _sections(details) if title in t)
        shown = section.count("\n- ")
        assert shown and section.endswith(f"... and {30 - shown} more")
        assert " ..." in section.split("\n")[1]  # one long line is cut, visibly
    table = _sections(details)[-1]
    assert table.endswith("```") and re.search(r"\.\.\. and \d+ more\n```$", table)


async def test_slack_twenty_ordinary_critiques_fit():
    verdict = make_verdict().model_copy(update={"critique": "c" * 130})
    records = [make_record(f"a-{i}", state=AssetState.SKIPPED_REVIEW, last_verdict=verdict) for i in range(20)]
    client = FakeSlackClient()
    await SlackNotifier(channel="C1", client=client).morning_report({}, records)
    assert "a-0" in _sections(client.messages[1])[0]


@pytest.mark.parametrize("count, length", [(20, 200), (1, 9000), (50, 9000)])
async def test_slack_long_alerts_arrive(count, length):
    client = FakeSlackClient()
    notifier = SlackNotifier(channel="C1", client=client, coalesce_window_s=999)
    for i in range(count):
        await notifier.alert("T" * 200, f"a-{i}: " + "x" * length)
    await notifier.aclose()
    (message,) = client.messages
    (section,) = _sections(message)
    assert "a-0" in section and len(message["blocks"][0]["text"]["text"]) <= 150
    shown = len(re.findall(r"a-\d+: ", section))
    assert shown == count or section.endswith(f"... and {count - shown} more")


async def test_slack_webhook_rejection_is_logged(capsys):
    """The webhook client returns an error status instead of raising."""
    webhook = FakeWebhookClient()
    webhook.status_code = 400
    await SlackNotifier(webhook_client=webhook).batch_started(1)
    out = capsys.readouterr()
    assert "slack_send_failed" in out.out + out.err and "invalid_blocks" in out.out + out.err


async def test_slack_contact_sheet_is_capped_and_says_so():
    client, seen = FakeSlackClient(), []
    notifier = SlackNotifier(channel="C1", client=client, contact_sheet_builder=lambda paths: (seen.extend(paths) or b"x", 0))
    await notifier.morning_report(
        {}, [make_record(str(i), state=AssetState.SKIPPED_REVIEW, output_paths=[f"{i}.png"]) for i in range(100)]
    )
    assert len(seen) == 40
    assert "first 40 of 100" in client.files[0]["initial_comment"]


async def test_slack_morning_report_attaches_contact_sheet_when_flagged_frames_exist():
    client = FakeSlackClient()
    calls: list[list] = []

    def fake_builder(paths):
        calls.append(paths)
        return b"fake-png-bytes", 0

    notifier = SlackNotifier(channel="C1", client=client, contact_sheet_builder=fake_builder)
    records = [
        make_record("err-1", state=AssetState.PERMANENT_ERROR, output_paths=["/out/err.png"], last_error=make_error()),
    ]
    await notifier.morning_report({}, records)

    assert len(client.files) == 1
    assert client.files[0]["content"] == b"fake-png-bytes"
    assert len(calls) == 1 and str(calls[0][0]) == "/out/err.png"


async def test_slack_contact_sheet_opens_images_in_the_output_folder_and_counts_missing_ones(tmp_path):
    """M18: relative paths were opened from the controller's own folder, so
    every image was "missing", and nothing said so."""
    out = tmp_path / "output"
    (out / "sub").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(out / "sub" / "relative.png")
    Image.new("RGB", (8, 8)).save(tmp_path / "absolute.png")
    cfg = AppConfig(notifier="slack", slack_channel="C1", slack_bot_token="test", comfy_output_dir=str(out))
    notifier = _build_notifier(cfg)
    notifier._client = client = FakeSlackClient()

    def flagged(*paths: str) -> list[AssetRecord]:
        return [make_record(p, state=AssetState.SKIPPED_REVIEW, output_paths=[p]) for p in paths]

    await notifier.morning_report({}, flagged("sub/relative.png", str(tmp_path / "absolute.png"), "gone.png"))
    (upload,) = client.files
    assert "1 of 3 image(s) could not be opened" in upload["initial_comment"]
    assert Image.open(BytesIO(upload["content"])).size[0] > 0

    # Nothing to show at all: say so instead of sending no sheet and no reason.
    await notifier.morning_report({}, flagged("gone.png"))
    assert len(client.files) == 1
    assert "1 of 1 image(s) could not be opened" in client.messages[-1]["text"]


async def test_slack_no_contact_sheet_attempt_when_nothing_flagged():
    client = FakeSlackClient()
    called = False

    def fake_builder(paths):
        nonlocal called
        called = True
        return b"x", 0

    notifier = SlackNotifier(channel="C1", client=client, contact_sheet_builder=fake_builder)
    await notifier.morning_report({AssetState.SAVED: 5}, [make_record("ok-1", state=AssetState.SAVED)])
    assert called is False
    assert client.files == []


async def test_slack_falls_back_to_webhook_when_no_bot_token():
    webhook = FakeWebhookClient()
    notifier = SlackNotifier(webhook_client=webhook)
    await notifier.batch_started(10)
    assert len(webhook.sent) == 1


async def test_slack_webhook_never_attempts_file_upload():
    # A webhook-only config has no files_upload_v2 at all; morning_report must
    # not even try, or this would blow up with AttributeError.
    webhook = FakeWebhookClient()
    notifier = SlackNotifier(webhook_client=webhook)
    records = [make_record("err-1", state=AssetState.PERMANENT_ERROR, output_paths=["/out/err.png"], last_error=make_error())]
    await notifier.morning_report({}, records)  # must not raise
    assert len(webhook.sent) == 2  # the to-do list, then the details


async def test_slack_graceful_degradation_with_no_token_and_no_webhook():
    notifier = SlackNotifier()  # nothing configured at all
    # None of these may raise -- they should quietly degrade to a log line.
    await notifier.batch_started(5)
    await notifier.milestone(2, 5)
    await notifier.alert("stalled", "asset-1 stalled > 10 min")
    await notifier.aclose()
    await notifier.morning_report({}, [make_record("ok-1")])


async def test_slack_raising_client_never_propagates():
    client = FakeSlackClient(raise_error=True)
    notifier = SlackNotifier(channel="C1", client=client)
    # Every one of these would raise inside the fake client; none may escape.
    await notifier.batch_started(1)
    await notifier.milestone(1, 2)
    await notifier.alert("crash", "boom")
    await notifier.aclose()
    await notifier.morning_report({}, [make_record("err-1", state=AssetState.PERMANENT_ERROR, last_error=make_error())])


async def test_slack_bot_token_without_channel_falls_back_safely():
    # A bot client with no channel configured can't call chat.postMessage
    # (which requires one), so the notifier must demote itself rather than
    # blow up on the first real send.
    client = FakeSlackClient()
    notifier = SlackNotifier(client=client)  # no channel=
    await notifier.batch_started(1)
    assert client.messages == []  # never touched the bot client


# ----------------------------------------------------------------- ConsoleNotifier


async def test_console_notifier_prints_morning_report_sections(capsys):
    notifier = ConsoleNotifier(output_folder="/out/batch42")
    records = [
        make_record("skip-1", state=AssetState.SKIPPED_REVIEW, last_verdict=make_verdict()),
        make_record("judge-1", state=AssetState.JUDGE_UNAVAILABLE, last_error=make_error("529 overloaded")),
        make_record("ok-1", state=AssetState.SAVED),
    ]
    await notifier.morning_report({AssetState.SAVED: 1}, records)
    out = capsys.readouterr().out

    assert "/out/batch42" in out
    assert "Skipped for review (1)" in out
    assert "Judge unavailable" in out
    assert "not a quality failure" in out


async def test_console_notifier_coalesces_alert_burst(capsys):
    notifier = ConsoleNotifier(coalesce_window_s=999)
    for i in range(10):
        await notifier.alert("image failed", f"asset-{i}")
    await notifier.aclose()
    out = capsys.readouterr().out

    assert out.count("[alert]") == 1
    assert "(10x)" in out


async def test_console_notifier_never_raises_on_a_broken_record(capsys):
    # A record with no error and no verdict at all (edge case) must still
    # render something sane rather than raising KeyError/AttributeError.
    notifier = ConsoleNotifier()
    await notifier.morning_report({}, [make_record("mystery-1", state=AssetState.PERMANENT_ERROR)])
    out = capsys.readouterr().out
    assert "mystery-1" in out
    assert "no reason recorded" in out
