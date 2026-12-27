"""SQLite adapter for StorePort.

The DB is the sole source of truth (req #8): every decision the caller makes —
what to claim next, what needs reconciliation, whether an asset has crashed
too many times — is answered by reading this file, never by parsing logs.

Correctness bar: a `kill -9` at any instant must resume with every asset
reaching exactly one terminal state, with no duplicate generation and no lost
asset. The design leans on three things to get there:
  * WAL + synchronous=NORMAL, so a committed transaction survives a process
    kill (only an OS/power-loss event could lose it, which is out of scope);
  * a single persistent connection, so SQLite's single-writer rule is
    trivially respected without us fighting SQLITE_BUSY under our own load;
  * conditional UPDATEs (`WHERE state IN (...)`) as the actual lock, so even
    if that single-connection assumption is ever relaxed, two racing claims
    still can't both win.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import structlog

from ..models import (
    Asset,
    AssetRecord,
    AssetState,
    ExecutionError,
    QCVerdict,
)

log = structlog.get_logger(__name__)

# Forward-only migrations: each entry is applied exactly once, in order, the
# first time a DB is opened at a version below it. Kept minimal but real —
# no down-migrations, no branching, just "get an old file to the current
# shape."
class SubmissionNotRecorded(RuntimeError):
    """`record_submission` could not pin `comfy_prompt_id` to the row.

    Loud on purpose. A dropped submission is invisible at the time and only
    surfaces much later as reconciliation acting on a stale prompt_id.
    """


class DuplicatePromptId(SubmissionNotRecorded, sqlite3.IntegrityError):
    """Two assets tried to own one `comfy_prompt_id`.

    Also a `sqlite3.IntegrityError`, because that is exactly what it is and
    what callers already catch -- the extra base just adds a message that
    names the asset and prompt involved.
    """


class ReviewRefused(RuntimeError):
    """`comfyctl accept`/`regenerate` on an unknown row, or on one whose state
    does not allow it. The row is unchanged."""


_MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE assets (
            id                 TEXT PRIMARY KEY,
            asset_json         TEXT NOT NULL,
            state              TEXT NOT NULL,
            attempt            INTEGER NOT NULL DEFAULT 0,
            job_key            TEXT,
            comfy_prompt_id    TEXT UNIQUE,   -- SQLite: multiple NULLs are not a conflict
            output_paths_json  TEXT NOT NULL DEFAULT '[]',
            last_error_json    TEXT,
            last_verdict_json  TEXT,
            crash_count        INTEGER NOT NULL DEFAULT 0,
            retry_after        REAL,
            -- Set by needing_reconciliation() on the rows it hands back, and
            -- cleared by transition(). Lets transition() tell "this row is
            -- completing normally after claim->submit" apart from "this row
            -- is being finalized after a crash found it mid-flight" —
            -- exactly the distinction req #5's crash_count needs, since both
            -- cases otherwise look identical (a CLAIMED/SUBMITTED row being
            -- transitioned out).
            reconciling        INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX idx_assets_state ON assets(state);

        -- Append-only: one row per attempt transition. This is the
        -- failure-rate table; nothing reads the process logs to compute it.
        CREATE TABLE run_log (
            log_id          INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_id        TEXT NOT NULL REFERENCES assets(id),
            attempt         INTEGER NOT NULL,
            ts              REAL NOT NULL,
            state           TEXT NOT NULL,
            prompt_id       TEXT,
            error_type      TEXT,
            verdict_summary TEXT,
            duration        REAL           -- GPU seconds of the job, on 'submitted' rows only
        );
        CREATE INDEX idx_run_log_asset ON run_log(asset_id);
        """,
    ),
    (
        2,
        """
        ALTER TABLE assets ADD COLUMN failure_count INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE assets ADD COLUMN regenerations INTEGER NOT NULL DEFAULT 0;
        """,
    ),
]


def _migrate(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
    row = conn.execute("SELECT version FROM schema_version").fetchone()
    current = row[0] if row else 0
    for version, sql in _MIGRATIONS:
        if version > current:
            # One transaction with its version row: a kill in between would
            # otherwise rerun the migration on the next open and fail for good.
            conn.executescript(
                f"""BEGIN IMMEDIATE;
                {sql}
                DELETE FROM schema_version;
                INSERT INTO schema_version (version) VALUES ({version});
                COMMIT;"""
            )


class SQLiteStore:
    """Implements StorePort. Async methods are thin `asyncio.to_thread`
    wrappers around sync sqlite3 calls, serialized through `self._lock`."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        # Real single-writer enforcement: every public op takes this before
        # touching self._conn, whether it reads or writes. Cheap here (local
        # file, short critical sections) and it sidesteps SQLITE_BUSY retries
        # entirely rather than relying on busy_timeout to paper over races
        # between threads in *our own* process.
        self._lock = threading.Lock()
        self._conn = self._connect()
        with self._lock:
            _migrate(self._conn)

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None -> autocommit; we drive BEGIN IMMEDIATE/COMMIT/
        # ROLLBACK explicitly so the conditional UPDATEs below are exactly the
        # transactions req #2/#3 describe, not whatever implicit transaction
        # sqlite3's default wrapping would pick.
        conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        # Pragmas are per-connection, not persisted in the DB file, so they
        # must be reissued every time we open one -- including the fresh
        # connection built after a simulated crash.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    async def close(self) -> None:
        await asyncio.to_thread(self._conn.close)

    # ------------------------------------------------------------- mapping

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AssetRecord:
        return AssetRecord(
            asset=Asset.model_validate_json(row["asset_json"]),
            state=AssetState(row["state"]),
            attempt=row["attempt"],
            failure_count=row["failure_count"],
            regenerations=row["regenerations"],
            job_key=row["job_key"],
            comfy_prompt_id=row["comfy_prompt_id"],
            output_paths=json.loads(row["output_paths_json"]),
            last_error=(
                ExecutionError.model_validate_json(row["last_error_json"])
                if row["last_error_json"] is not None
                else None
            ),
            last_verdict=(
                QCVerdict.model_validate_json(row["last_verdict_json"])
                if row["last_verdict_json"] is not None
                else None
            ),
            crash_count=row["crash_count"],
        )

    def _log_run(
        self,
        asset_id: str,
        attempt: int,
        state: AssetState,
        *,
        prompt_id: str | None,
        error_type: str | None,
        verdict_summary: str | None,
        duration: float | None,
    ) -> None:
        self._conn.execute(
            """INSERT INTO run_log
                 (asset_id, attempt, ts, state, prompt_id, error_type, verdict_summary, duration)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (asset_id, attempt, time.time(), state.value, prompt_id, error_type, verdict_summary, duration),
        )

    # --------------------------------------------------------------- StorePort

    async def load_batch(self, assets: list[Asset]) -> None:
        await asyncio.to_thread(self._load_batch_sync, assets)

    def _load_batch_sync(self, assets: list[Asset]) -> None:
        """Idempotent: reloading a manifest never resets progress. A row still
        waiting to be claimed takes the manifest's current inputs. Any other
        row keeps the inputs its image was made from; a manifest edit is kept
        beside them (`$.edited`, which `Asset` ignores) for `regenerate`."""
        edited: list[str] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for asset in assets:
                    row = self._conn.execute(
                        "SELECT state, asset_json FROM assets WHERE id=?", (asset.id,)
                    ).fetchone()
                    same = row is not None and Asset.model_validate_json(row["asset_json"]).model_dump(
                        mode="json"
                    ) == asset.model_dump(mode="json")
                    if row is None or row["state"] in ("pending", "retry_wait"):
                        # An edit drops the last verdict, which was about the old inputs' image,
                        # and any regenerate's seed change, so the manifest's own seed is used.
                        self._conn.execute(
                            """INSERT INTO assets (id, asset_json, state)
                               VALUES (?, ?, 'pending')
                               ON CONFLICT(id) DO UPDATE SET asset_json=excluded.asset_json,
                                   last_verdict_json=CASE WHEN ? THEN last_verdict_json END,
                                   regenerations=CASE WHEN ? THEN regenerations ELSE 0 END""",
                            (asset.id, asset.model_dump_json(), same, same),
                        )
                    elif same:
                        self._conn.execute(
                            "UPDATE assets SET asset_json=json_remove(asset_json, '$.edited') WHERE id=?", (asset.id,)
                        )
                    else:
                        self._conn.execute(
                            "UPDATE assets SET asset_json=json_set(asset_json, '$.edited', json(?)) WHERE id=?",
                            (asset.model_dump_json(), asset.id),
                        )
                        edited.append(asset.id)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        if edited:
            log.warning(
                "manifest_edits_not_applied",
                ids=edited,
                hint="already processed or in progress, so the old inputs stay; once a row is finished, "
                "`comfyctl regenerate --config CONFIG ID` makes it again with the new ones",
            )

    async def claim_next(
        self, *, job_key_fn: Callable[[Asset, int], str] | None = None
    ) -> AssetRecord | None:
        return await asyncio.to_thread(self._claim_next_sync, job_key_fn)

    def _claim_next_sync(
        self, job_key_fn: Callable[[Asset, int], str] | None = None
    ) -> AssetRecord | None:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    """SELECT * FROM assets
                       WHERE state IN ('pending', 'retry_wait')
                         AND (retry_after IS NULL OR retry_after <= ?)
                       ORDER BY id
                       LIMIT 1""",
                    (now,),
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None

                asset_id = row["id"]
                if job_key_fn is not None:
                    # Deterministic, content-derived key (Asset.job_key +
                    # this attempt number) so a re-run finds its own output
                    # on disk via filename_prefix even if comfy_prompt_id was
                    # never durably recorded -- see req #1 in the task brief.
                    # The caller supplies this because the store alone has
                    # neither model_version nor graph_hash to build it.
                    asset = Asset.model_validate_json(row["asset_json"])
                    next_attempt = row["attempt"] + 1
                    job_key = job_key_fn(asset, next_attempt)
                else:
                    # Fallback used by existing callers/tests that don't pass
                    # job_key_fn: an opaque per-attempt claim token, unique
                    # but not reproducible across a restart.
                    job_key = uuid.uuid4().hex

                # The WHERE clause here -- not the BEGIN IMMEDIATE lock -- is
                # what req #2 actually requires: even a second connection
                # racing us with the identical statement must affect 0 rows.
                # 'pending' is always a fresh start (new, or approved for another
                # go), so earlier failures don't count against it.
                cur = self._conn.execute(
                    """UPDATE assets SET state='claimed', attempt=attempt+1, job_key=?,
                              failure_count=CASE state WHEN 'pending' THEN 0 ELSE failure_count END
                       WHERE id=? AND state IN ('pending', 'retry_wait')
                         AND (retry_after IS NULL OR retry_after <= ?)""",
                    (job_key, asset_id, now),
                )
                if cur.rowcount == 0:
                    # Lost a race between the SELECT and the UPDATE.
                    self._conn.execute("COMMIT")
                    return None

                new_row = self._conn.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
                self._log_run(
                    asset_id, new_row["attempt"], AssetState.CLAIMED,
                    prompt_id=None, error_type=None, verdict_summary=None, duration=None,
                )
                self._conn.execute("COMMIT")
                return self._row_to_record(new_row)
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    async def begin_retry_round(self, asset_id: str, job_key: str, rejection: QCVerdict) -> None:
        """Before a claim's next image is submitted: a crash from here on must
        look for that one, not find and judge the rejected one again."""
        await asyncio.to_thread(self._begin_retry_round_sync, asset_id, job_key, rejection)

    def _begin_retry_round_sync(self, asset_id: str, job_key: str, rejection: QCVerdict) -> None:
        with self._lock:
            self._conn.execute(
                """UPDATE assets SET state='claimed', job_key=?, comfy_prompt_id=NULL, last_verdict_json=?
                   WHERE id=? AND state IN ('claimed', 'submitted')""",
                (job_key, rejection.model_dump_json(), asset_id),
            )

    async def record_submission(self, asset_id: str, prompt_id: str) -> None:
        await asyncio.to_thread(self._record_submission_sync, asset_id, prompt_id)

    def _record_submission_sync(self, asset_id: str, prompt_id: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # This commit is separate from claim_next's on purpose (req
                # #3). The gap between them is the one genuinely ambiguous
                # window in the whole system: if the process dies after
                # POSTing /prompt but before this UPDATE lands, ComfyUI may
                # already be running the job with no durable record of its
                # prompt_id here. That's exactly why needing_reconciliation()
                # exists -- it hands the still-CLAIMED row back so the caller
                # can probe ComfyUI's /history via the job_key-derived
                # filename_prefix rather than the store ever guessing.
                #
                # One claim submits MANY prompts: one per QC-repair round, and
                # one per frame of a sequence. `comfy_prompt_id` must always
                # name the prompt currently in flight, so 'submitted' is an
                # accepted prior state as well as 'claimed'. Guarding on
                # 'claimed' alone silently dropped every submission after the
                # first, pinning the column to round 0 -- after which a crash
                # mid-round-1 let reconciliation find round 0's *succeeded*
                # prompt and re-judge an image that had already been rejected.
                # Prior prompt_ids are not lost: each one keeps its own
                # `run_log` row, which is the audit trail for the whole claim.
                cur = self._conn.execute(
                    """UPDATE assets SET state='submitted', comfy_prompt_id=?
                       WHERE id=? AND state IN ('claimed', 'submitted')""",
                    (prompt_id, asset_id),
                )
                if cur.rowcount == 0:
                    # Never silent: either the asset id is unknown or the row
                    # moved to a state that has no business submitting a
                    # prompt. Both mean the in-flight prompt_id would go
                    # unrecorded, which is precisely the state reconciliation
                    # cannot recover from.
                    row = self._conn.execute(
                        "SELECT state FROM assets WHERE id=?", (asset_id,)
                    ).fetchone()
                    actual = row["state"] if row is not None else "<no such row>"
                    raise SubmissionNotRecorded(
                        f"record_submission({asset_id!r}, {prompt_id!r}) matched 0 rows: "
                        f"state is {actual!r}, expected 'claimed' or 'submitted'"
                    )

                row = self._conn.execute(
                    "SELECT attempt FROM assets WHERE id=?", (asset_id,)
                ).fetchone()
                self._log_run(
                    asset_id, row["attempt"], AssetState.SUBMITTED,
                    prompt_id=prompt_id, error_type=None, verdict_summary=None, duration=None,
                )
                self._conn.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                # The UNIQUE constraint on comfy_prompt_id is deliberately
                # kept (it is what structurally forbids two assets claiming
                # one generation). Re-pointing this row at a prompt_id some
                # OTHER row already owns means ComfyUI handed back a duplicate
                # id, or two assets raced onto the same prompt -- unrecoverable
                # here and never something to paper over.
                self._conn.execute("ROLLBACK")
                raise DuplicatePromptId(
                    f"record_submission({asset_id!r}, {prompt_id!r}) violates the "
                    f"UNIQUE constraint on comfy_prompt_id: {exc}"
                ) from exc
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    async def record_gpu_seconds(self, asset_id: str, prompt_id: str, seconds: float) -> None:
        """Put a job's real execution time on its own `submitted` row."""
        await asyncio.to_thread(self._record_gpu_seconds_sync, asset_id, prompt_id, seconds)

    def _record_gpu_seconds_sync(self, asset_id: str, prompt_id: str, seconds: float) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE run_log SET duration=? WHERE asset_id=? AND prompt_id=? AND state='submitted'",
                (seconds, asset_id, prompt_id),
            )

    async def transition(
        self,
        asset_id: str,
        state: AssetState,
        *,
        error: ExecutionError | None = None,
        verdict: QCVerdict | None = None,
        output_paths: list[str] | None = None,
        retry_after_s: float | None = None,
        count_failure: bool = False,
    ) -> None:
        """`count_failure` uses up one of the asset's retries. Leave it off when
        the asset isn't at fault: a halt, a crash, an unreachable server."""
        await asyncio.to_thread(
            self._transition_sync, asset_id, state, error, verdict, output_paths, retry_after_s, count_failure
        )

    def _transition_sync(
        self,
        asset_id: str,
        state: AssetState,
        error: ExecutionError | None,
        verdict: QCVerdict | None,
        output_paths: list[str] | None,
        retry_after_s: float | None,
        count_failure: bool,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK")
                    raise KeyError(f"unknown asset id: {asset_id!r}")

                prior_state = AssetState(row["state"])
                crash_count = row["crash_count"]
                # req #5: only count it as a crash when this row was actually
                # flagged by needing_reconciliation() -- i.e. we are
                # finalizing a claim/submission left over from a restart, not
                # completing one that ran start-to-finish this session.
                if row["reconciling"] and prior_state in (AssetState.CLAIMED, AssetState.SUBMITTED):
                    crash_count += 1

                retry_after = (now + retry_after_s) if retry_after_s is not None else None
                error_json = error.model_dump_json() if error is not None else None
                verdict_json = verdict.model_dump_json() if verdict is not None else None
                paths_json = json.dumps(
                    output_paths if output_paths is not None else json.loads(row["output_paths_json"])
                )

                self._conn.execute(
                    """UPDATE assets
                       SET state=?, last_error_json=?, last_verdict_json=?,
                           output_paths_json=?, retry_after=?, crash_count=?, reconciling=0,
                           failure_count=failure_count+?
                       WHERE id=?""",
                    (state.value, error_json, verdict_json, paths_json, retry_after, crash_count,
                     int(count_failure), asset_id),
                )

                verdict_summary = None
                if verdict is not None:
                    verdict_summary = "pass" if verdict.passed else "fail:" + ",".join(verdict.failed_checks)

                self._log_run(
                    asset_id, row["attempt"], state,
                    prompt_id=row["comfy_prompt_id"],
                    error_type=(error.exception_type if error is not None else None),
                    verdict_summary=verdict_summary,
                    duration=None,
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    async def requeue_for_regeneration(self, asset_id: str) -> None:
        """`comfyctl regenerate`: reset a row that waits for a person to a fresh
        PENDING one. Admin-only, so not part of the frozen `StorePort`.

        It gets the same full set of retries as any new asset (claiming a
        PENDING row zeroes `failure_count`). `attempt` keeps counting: a reused
        job_key would let crash recovery pick up the rejected image. A manifest
        edit that `load_batch` could not apply is applied here, and is also the
        one reason a SAVED row can be made again; otherwise `regenerations`
        gives the runner a new seed, or the same image would come back.
        """
        await asyncio.to_thread(
            self._review_sync,
            asset_id,
            """UPDATE assets
               SET asset_json=coalesce(json_extract(asset_json, '$.edited'), asset_json),
                   regenerations=CASE WHEN json_extract(asset_json, '$.edited') IS NULL
                                      THEN regenerations+1 ELSE 0 END,
                   state='pending', job_key=NULL, comfy_prompt_id=NULL,
                   output_paths_json='[]', last_error_json=NULL,
                   last_verdict_json=NULL, crash_count=0, retry_after=NULL,
                   reconciling=0
               WHERE id=? AND (
                   state IN ('parked_approval', 'skipped_review', 'judge_unavailable', 'permanent_error')
                   OR (state='saved' AND json_extract(asset_json, '$.edited') IS NOT NULL))""",
            "approved_for_regeneration",
            "regenerate needs parked_approval, skipped_review, judge_unavailable or permanent_error, "
            "or saved with an edited manifest row",
        )

    async def accept(self, asset_id: str) -> None:
        """`comfyctl accept`: a person overrules the judge, and the image on
        disk is the final one. Verdict and output paths stay as they are.

        Only rows the judge looked at: a recorded error means the output is
        missing, unreadable, partial or was never judged. The exception is
        RepeatedCheckFailure, the runner's reason for parking a judged image.
        """
        await asyncio.to_thread(
            self._review_sync,
            asset_id,
            """UPDATE assets SET state='saved'
               WHERE id=? AND state IN ('parked_approval', 'skipped_review')
                 AND output_paths_json != '[]'
                 AND (last_error_json IS NULL
                      OR json_extract(last_error_json, '$.exception_type') = 'RepeatedCheckFailure')""",
            "accepted_by_reviewer",
            "accept needs parked_approval or skipped_review, with a finished image and no error",
        )

    def _review_sync(self, asset_id: str, update_sql: str, note: str, needs: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # The state check is in the UPDATE itself, so a row a running
                # controller has just claimed cannot be changed under it.
                changed = self._conn.execute(update_sql, (asset_id,)).rowcount
                row = self._conn.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
                if row is None:
                    raise ReviewRefused(f"unknown asset id: {asset_id!r}")
                if not changed:
                    raise ReviewRefused(f"{asset_id!r} is {row['state']}; {needs}")
                self._log_run(
                    asset_id, row["attempt"], AssetState(row["state"]),
                    prompt_id=row["comfy_prompt_id"], error_type=None,
                    verdict_summary=note, duration=None,
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    async def needing_reconciliation(self) -> list[AssetRecord]:
        return await asyncio.to_thread(self._needing_reconciliation_sync)

    def _needing_reconciliation_sync(self) -> list[AssetRecord]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT * FROM assets WHERE state IN ('claimed', 'submitted')"
                ).fetchall()
                if rows:
                    self._conn.executemany(
                        "UPDATE assets SET reconciling=1 WHERE id=?",
                        [(r["id"],) for r in rows],
                    )
                self._conn.execute("COMMIT")
                # Never silently assume success or failure here -- just hand
                # back exactly what's ambiguous and let the caller verify
                # against ComfyUI (req #4).
                return [self._row_to_record(r) for r in rows]
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    async def summary(self) -> dict[AssetState, int]:
        return await asyncio.to_thread(self._summary_sync)

    def _summary_sync(self) -> dict[AssetState, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT state, COUNT(*) AS c FROM assets GROUP BY state"
            ).fetchall()
        return {AssetState(r["state"]): r["c"] for r in rows}
