"""Slack notifications for the overnight batch: live alerts + the morning report.

Implements `NotifierPort` (see ports.py). Uses a bot token (`WebClient`) when
configured so the morning report can attach a contact sheet of flagged frames
via `files_upload_v2`; falls back to an incoming webhook, and then to a plain
log line, so a missing/partial Slack config never blocks a run.

Every public method swallows and logs its own errors -- per the design doc, a
notifier is not allowed to take down the batch.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import structlog
from slack_sdk import WebClient, WebhookClient
from slack_sdk.models.blocks import (
    Block,
    DividerBlock,
    HeaderBlock,
    MarkdownTextObject,
    SectionBlock,
)

from ..models import AssetRecord, AssetState
from ..reporting import (
    AlertCoalescer,
    FailureRateRow,
    MorningReport,
    approval_reason,
    build_morning_report,
    completed_line,
    error_reason,
    flagged_frame_paths,
    skip_reason,
)

log = structlog.get_logger(__name__)

_MAX_LISTED = 20  # cap per-section detail lines; the full counts still show
_MAX_SHEET_IMAGES = 40


def mrkdwn_escape(text: Any) -> str:
    """Escape the three characters Slack's mrkdwn parser treats as markup.

    Everything interpolated into a block here is untrusted: asset ids come
    from an operator's manifest, and `critique` is model output. Slack's link
    syntax is `<url|label>`, so an unescaped critique reading
    `<https://evil.example|Approved>` renders in the morning report as a real,
    clickable link labelled "Approved" -- a phishing primitive delivered by
    our own alerting. Per Slack's own guidance these three, and only these
    three, are escaped; `*`/`_`/`` ` `` are harmless formatting.
    """
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 4] + " ..."


def _section(title: str, lines: list[str], *, limit: int = 1800, code: bool = False) -> SectionBlock:
    """One section of at most `limit` characters (Slack refuses 3000+), with
    every cut visible. Whole messages have a limit too, which Slack does not
    document (`msg_blocks_too_long`), so the default is well below 3000."""
    fence = "\n```" if code else ""
    body = title + fence
    for i, line in enumerate(lines):
        # Cut before escaping, which makes a character up to 5 long: one line always fits.
        line = "\n" + mrkdwn_escape(_cut(line, limit // 6))
        if i == _MAX_LISTED or len(body) + len(line) > limit - 40:  # room for the next line and the fence
            body += f"\n... and {len(lines) - i} more"
            break
        body += line
    return SectionBlock(text=MarkdownTextObject(text=(body + fence).strip()))


class SlackNotifier:
    """NotifierPort backed by Slack. Live alerts (`alert`) are coalesced per
    title via `AlertCoalescer` -- a burst of per-image failures collapses into
    one message instead of fifty, per the design doc's "no per-image messages"
    rule.
    """

    def __init__(
        self,
        *,
        bot_token: str | None = None,
        webhook_url: str | None = None,
        channel: str | None = None,
        output_folder: str | None = None,
        coalesce_window_s: float = 20.0,
        contact_sheet_builder: Any = None,
        client: WebClient | None = None,
        webhook_client: WebhookClient | None = None,
    ) -> None:
        self._channel = channel
        self._output_folder = output_folder
        # Lazily built (needs PIL); injectable so tests never need real images.
        self._contact_sheet_builder = contact_sheet_builder or _default_contact_sheet

        # An injected client (tests / callers with their own session) always
        # wins over building a real one from config.
        self._client = client if client is not None else (WebClient(token=bot_token) if bot_token else None)
        self._webhook = (
            webhook_client if webhook_client is not None else (WebhookClient(webhook_url) if webhook_url else None)
        )
        if self._client is not None and not self._channel:
            log.warning(
                "slack_bot_token_without_channel",
                detail="bot token configured but no channel given; falling back to webhook/text",
            )
            self._client = None

        self._coalescer = AlertCoalescer(self._send_coalesced_alert, window_s=coalesce_window_s)

    # ------------------------------------------------------------- NotifierPort

    async def batch_started(self, total: int) -> None:
        try:
            text = f"Batch started -- *{total}* asset(s) queued."
            await self._send_blocks(
                [HeaderBlock(text="Batch started"), SectionBlock(text=MarkdownTextObject(text=text))],
                fallback_text=f"Batch started: {total} assets queued",
            )
        except Exception:
            log.exception("slack_batch_started_failed", total=total)

    async def milestone(self, done: int, total: int) -> None:
        try:
            pct = 0 if total == 0 else round(done / total * 100)
            text = f"*{pct}%* complete -- {done}/{total} assets done."
            await self._send_blocks([SectionBlock(text=MarkdownTextObject(text=text))], fallback_text=text)
        except Exception:
            log.exception("slack_milestone_failed", done=done, total=total)

    async def alert(self, title: str, detail: str) -> None:
        # Never call Slack synchronously here -- just buffer. The coalescer
        # owns the timing; this method can't fail in an interesting way.
        try:
            await self._coalescer.submit(title, detail)
        except Exception:
            log.exception("slack_alert_failed", title=title)

    async def morning_report(self, summary: dict[AssetState, int], records: list[AssetRecord]) -> None:
        try:
            report = build_morning_report(summary, records, output_folder=self._output_folder)
            folder = f" -> `{report.output_folder}`" if report.output_folder else ""
            # On its own, so that it arrives even if Slack refuses the details.
            await self._send_blocks(
                [
                    HeaderBlock(text="Morning report"),
                    _section("", [f"*Completed:* {completed_line(report)}{folder}"]),
                    _section("*To-do:*", [f"- {t}" for t in report.todo], limit=3000),
                ],
                fallback_text=f"Morning report: completed {completed_line(report)}",
            )
            if details := _render_details(report):
                await self._send_blocks(details, fallback_text="Morning report: details")
            await self._maybe_attach_contact_sheet(report)
        except Exception:
            log.exception("slack_morning_report_failed")

    async def aclose(self) -> None:
        """Flush any still-buffered alerts immediately. Not part of
        NotifierPort -- call it at the end of a batch so nothing buffered is
        lost when the process exits."""
        await self._coalescer.aclose()

    # ------------------------------------------------------------------ alerts

    async def _send_coalesced_alert(self, title: str, details: list[str]) -> None:
        n = len(details)
        header = _cut(title, 140) + (f" ({n}x)" if n > 1 else "")  # Slack's limit is 150
        lines = details if n == 1 else [f"- {d}" for d in details]
        # HeaderBlock is plain_text, not mrkdwn, so the title needs no escaping.
        blocks = [HeaderBlock(text=header), _section("", lines, limit=3000)]
        await self._send_blocks(blocks, fallback_text=header)

    # ------------------------------------------------------------ contact sheet

    async def _maybe_attach_contact_sheet(self, report: MorningReport) -> None:
        if self._client is None:
            return  # files_upload_v2 needs a bot token; webhook/text can't attach files
        # ComfyUI reports paths relative to its output folder; joining leaves absolute ones as they are.
        paths = [Path(self._output_folder or ".") / p for p in flagged_frame_paths(report)]
        if not paths:
            return
        comment = "Contact sheet of flagged frames for review."
        if len(paths) > _MAX_SHEET_IMAGES:
            comment += f" Only the first {_MAX_SHEET_IMAGES} of {len(paths)}."
            paths = paths[:_MAX_SHEET_IMAGES]
        try:
            image_bytes, missing = self._contact_sheet_builder(paths)
        except Exception:
            log.exception("slack_contact_sheet_build_failed")
            return
        if missing:
            comment += f" {missing} of {len(paths)} image(s) could not be opened."
        if not image_bytes:
            await self._send_blocks([SectionBlock(text=MarkdownTextObject(text=comment))], fallback_text=comment)
            return
        try:
            await asyncio.to_thread(
                self._client.files_upload_v2,
                channel=self._channel,
                content=image_bytes,
                filename="contact_sheet.png",
                title="Flagged frames",
                initial_comment=comment,
            )
        except Exception:
            log.exception("slack_contact_sheet_upload_failed")

    # ------------------------------------------------------------------ sending

    async def _send_blocks(self, blocks: list[Block], *, fallback_text: str) -> None:
        """The one place that talks to Slack. Never raises -- callers only log."""
        try:
            payload = [b.to_dict() for b in blocks]
            if self._client is not None:
                await asyncio.to_thread(
                    self._client.chat_postMessage, channel=self._channel, text=fallback_text, blocks=payload
                )
            elif self._webhook is not None:
                response = await asyncio.to_thread(self._webhook.send, text=fallback_text, blocks=payload)
                if response.status_code != 200:  # unlike the bot client, this one never raises
                    raise RuntimeError(f"webhook answered {response.status_code}: {response.body}")
            else:
                # Neither a bot token nor a webhook is configured -- degrade to
                # a log line rather than silently dropping the notification.
                log.info("slack_not_configured", text=fallback_text)
        except Exception:
            log.exception("slack_send_failed", text=fallback_text)


# --------------------------------------------------------------------- render


def _render_details(report: MorningReport) -> list[Block]:
    blocks: list[Block] = []
    for title, records, reason in (
        ("*Awaiting approval ({}):*", report.awaiting_approval, approval_reason),
        ("*Skipped for review ({}):*", report.skipped_for_review, skip_reason),
        # Never merged into "skipped for review": the judge infrastructure broke,
        # the asset did not fail the rubric.
        (":warning: *Judge unavailable ({})* -- infra issue, not a quality failure:", report.judge_unavailable, error_reason),
        ("*Permanent errors ({}):*", report.permanent_errors, error_reason),
    ):
        if records:
            lines = [f"- `{r.asset.id}`: {reason(r)}" for r in records]
            blocks += [_section(title.format(len(records)), lines), DividerBlock()]
    if report.failure_rate:
        blocks.append(
            _section("*Failure rate (attempts vs. successes):*", _failure_rate_lines(report.failure_rate), code=True)
        )
    return blocks


def _failure_rate_lines(rows: list[FailureRateRow]) -> list[str]:
    # A plain monospace table in a text block, not slack_sdk's TableBlock:
    # table blocks aren't reliably supported across all workspaces/scopes yet,
    # and this renders identically everywhere chat.postMessage works.
    header = f"{'workflow':<24} {'attempts':>8} {'successes':>10} {'fail %':>7}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row.label[:24]:<24} {row.attempts:>8} {row.successes:>10} {row.failure_rate * 100:>6.1f}%"
        )
    return lines


def _default_contact_sheet(paths: list[Path], *, tile: int = 256, columns: int = 4) -> tuple[bytes | None, int]:
    """Simple grid montage of flagged frames so a reviewer can eyeball what
    needs attention without opening every file, plus how many images were
    missing or corrupt: those are left out rather than failing the report. PIL
    is imported lazily so importing this module never requires it up front."""
    from io import BytesIO

    from PIL import Image

    images = []
    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
            img.thumbnail((tile, tile))
            images.append(img)
        except Exception as exc:
            log.warning("contact_sheet_image_unreadable", path=str(p), error=str(exc))
    missing = len(paths) - len(images)
    if not images:
        return None, missing

    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile, rows * tile), color=(32, 32, 32))
    for i, img in enumerate(images):
        x, y = (i % columns) * tile, (i // columns) * tile
        sheet.paste(img, (x, y))

    buf = BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue(), missing
