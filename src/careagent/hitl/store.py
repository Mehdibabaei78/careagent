"""SQLite approval store: sessions, approvals and append-only audit (FR-H5, FR-H8, FR-H9).

State machine: ``pending -> approved | rejected | edited | expired`` and
``approved | edited -> consumed``. Every transition runs inside
``BEGIN IMMEDIATE`` so two racing reviewers cannot both win. The audit table
has triggers that reject UPDATE and DELETE, and each decision writes its audit
row in the same transaction; if that write fails the decision is rolled back.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from careagent.core.models import (
    AgentState,
    ApprovalDecided,
    ApprovalOutcome,
    ApprovalPending,
    ApprovalRequest,
)

ApprovalStatus = Literal["pending", "approved", "rejected", "edited", "expired", "consumed"]

TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"approved", "rejected", "edited", "expired"}),
    "approved": frozenset({"consumed"}),
    "edited": frozenset({"consumed"}),
    "rejected": frozenset(),
    "expired": frozenset(),
    "consumed": frozenset(),
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    tool TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    action_hash TEXT NOT NULL,
    final_arguments_json TEXT,
    status TEXT NOT NULL,
    reason TEXT,
    request_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    decided_by TEXT,
    decided_at TEXT,
    consumed_at TEXT
);
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    actor TEXT NOT NULL,
    approval_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT,
    original_arguments_json TEXT NOT NULL,
    final_arguments_json TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN
    SELECT RAISE(ABORT, 'audit table is append-only');
END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN
    SELECT RAISE(ABORT, 'audit table is append-only');
END;
"""


class ApprovalStateError(Exception):
    """An approval operation is not allowed in the current state."""


class ApprovalNotFound(ApprovalStateError):
    """No approval with the requested id exists."""


class IllegalTransition(ApprovalStateError):
    """The requested state transition is not allowed."""


class AlreadyDecided(IllegalTransition):
    """A reviewer already decided (or consumed) this request."""


def iso(moment: datetime) -> str:
    """Normalize a datetime to a UTC ISO string that sorts lexicographically."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat()


def _check_transition(current: str, target: str) -> None:
    if target not in TRANSITIONS.get(current, frozenset()):
        raise IllegalTransition(f"illegal transition {current} -> {target}")


def _args_json(arguments: Mapping[str, Any]) -> str:
    return json.dumps(dict(arguments), sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class StoredApproval:
    """One persisted approval request."""

    approval_id: str
    session_id: str
    step: int
    tool: str
    arguments: dict[str, Any]
    action_hash: str
    status: str
    final_arguments: dict[str, Any] | None
    reason: str | None
    request: ApprovalRequest
    created_at: str
    expires_at: str
    decided_by: str | None
    decided_at: str | None
    consumed_at: str | None

    def request_for_review(self) -> ApprovalRequest:
        """The request snapshot, with the final arguments when edited."""
        if self.status == "edited" and self.final_arguments is not None:
            return self.request.model_copy(update={"arguments": dict(self.final_arguments)})
        return self.request


def _stored(row: sqlite3.Row) -> StoredApproval:
    raw_final = row["final_arguments_json"]
    final_args = (
        dict(json.loads(str(raw_final))) if isinstance(raw_final, str) and raw_final else None
    )
    return StoredApproval(
        approval_id=str(row["approval_id"]),
        session_id=str(row["session_id"]),
        step=int(row["step"]),
        tool=str(row["tool"]),
        arguments=dict(json.loads(str(row["arguments_json"]))),
        action_hash=str(row["action_hash"]),
        status=str(row["status"]),
        final_arguments=final_args,
        reason=str(row["reason"]) if row["reason"] is not None else None,
        request=ApprovalRequest.model_validate_json(str(row["request_json"])),
        created_at=str(row["created_at"]),
        expires_at=str(row["expires_at"]),
        decided_by=str(row["decided_by"]) if row["decided_by"] is not None else None,
        decided_at=str(row["decided_at"]) if row["decided_at"] is not None else None,
        consumed_at=str(row["consumed_at"]) if row["consumed_at"] is not None else None,
    )


class ApprovalStore:
    """SQLite-backed storage for pending approvals, sessions and audit."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path.parent) not in ("", "."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
        finally:
            conn.close()

    # -- connection helpers --------------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    # -- sessions (FR-H8) ----------------------------------------------------

    def save_state(self, state: AgentState, *, now: datetime | None = None) -> None:
        """Persist one paused or updated ``AgentState`` (FR-H8)."""
        stamp = iso(now if now is not None else datetime.now(UTC))
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO sessions(session_id, state_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "state_json = excluded.state_json, updated_at = excluded.updated_at",
                (state.session_id, state.to_json(), stamp),
            )

    def load_state(self, session_id: str) -> AgentState | None:
        """Load a saved ``AgentState``, or ``None`` when it was never saved."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        return AgentState.from_json(str(row["state_json"]))

    # -- approvals -----------------------------------------------------------

    def _existing_outcome(self, row: sqlite3.Row) -> ApprovalOutcome:
        status = str(row["status"])
        approval_id = str(row["approval_id"])
        if status == "pending":
            return ApprovalPending(approval_id=approval_id)
        if status in ("approved", "rejected", "edited", "expired"):
            stored = _stored(row)
            final_status = cast(Literal["approved", "rejected", "edited", "expired"], status)
            return ApprovalDecided(
                approval_id=approval_id,
                status=final_status,
                arguments=stored.final_arguments if status == "edited" else None,
                reason=stored.reason,
            )
        raise AlreadyDecided(f"approval {approval_id!r} was already {status}")

    def request(self, req: ApprovalRequest) -> ApprovalOutcome:
        """Store a new pending request and return ``ApprovalPending`` (FR-H2)."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (req.approval_id,)
            ).fetchone()
            if row is not None:
                return self._existing_outcome(row)
            conn.execute(
                "INSERT INTO approvals (approval_id, session_id, step, tool, arguments_json, "
                "action_hash, final_arguments_json, status, reason, request_json, created_at, "
                "expires_at, decided_by, decided_at, consumed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, NULL, 'pending', NULL, ?, ?, ?, NULL, NULL, NULL)",
                (
                    req.approval_id,
                    req.session_id,
                    req.step,
                    req.tool,
                    _args_json(req.arguments),
                    req.action_hash,
                    req.model_dump_json(),
                    iso(req.created_at),
                    iso(req.expires_at),
                ),
            )
        return ApprovalPending(approval_id=req.approval_id)

    def _audit(
        self,
        conn: sqlite3.Connection,
        *,
        at: str,
        actor: str,
        row: sqlite3.Row,
        decision: str,
        reason: str | None,
        final_arguments: Mapping[str, Any],
    ) -> None:
        conn.execute(
            "INSERT INTO audit (at, actor, approval_id, session_id, decision, reason, "
            "original_arguments_json, final_arguments_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                at,
                actor,
                str(row["approval_id"]),
                str(row["session_id"]),
                decision,
                reason,
                str(row["arguments_json"]),
                _args_json(final_arguments),
            ),
        )

    def decide(
        self,
        approval_id: str,
        *,
        status: Literal["approved", "rejected", "edited"],
        actor: str,
        now: datetime,
        reason: str | None = None,
        arguments: Mapping[str, Any] | None = None,
        action_hash: str | None = None,
    ) -> ApprovalDecided:
        """Apply one reviewer decision, or expire an overdue request (FR-H6)."""
        if status not in ("approved", "rejected", "edited"):
            raise ValueError(f"not a reviewer decision: {status!r}")
        if status == "edited" and arguments is None:
            raise ValueError("an edited decision needs replacement arguments")
        stamp = iso(now)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            if row is None:
                raise ApprovalNotFound(f"approval {approval_id!r} was not found")
            current = str(row["status"])
            if current != "pending":
                raise AlreadyDecided(f"approval {approval_id!r} is already {current}")
            expires_at = datetime.fromisoformat(str(row["expires_at"]))
            if now >= expires_at:
                _check_transition(current, "expired")
                original = dict(json.loads(str(row["arguments_json"])))
                expired_reason = "approval request expired"
                updated = conn.execute(
                    "UPDATE approvals SET status = 'expired', reason = ?, decided_by = 'system', "
                    "decided_at = ? WHERE approval_id = ? AND status = 'pending'",
                    (expired_reason, stamp, approval_id),
                )
                if updated.rowcount != 1:
                    raise AlreadyDecided(f"approval {approval_id!r} changed concurrently")
                self._audit(
                    conn,
                    at=stamp,
                    actor="system",
                    row=row,
                    decision="expired",
                    reason=expired_reason,
                    final_arguments=original,
                )
                return ApprovalDecided(
                    approval_id=approval_id, status="expired", reason=expired_reason
                )
            _check_transition(current, status)
            original_args = dict(json.loads(str(row["arguments_json"])))
            final_args = (
                dict(arguments) if status == "edited" and arguments is not None else original_args
            )
            final_hash = action_hash if action_hash is not None else str(row["action_hash"])
            final_json = _args_json(final_args) if status == "edited" else None
            updated = conn.execute(
                "UPDATE approvals SET status = ?, final_arguments_json = ?, action_hash = ?, "
                "reason = ?, decided_by = ?, decided_at = ? "
                "WHERE approval_id = ? AND status = 'pending'",
                (status, final_json, final_hash, reason, actor, stamp, approval_id),
            )
            if updated.rowcount != 1:
                raise AlreadyDecided(f"approval {approval_id!r} changed concurrently")
            self._audit(
                conn,
                at=stamp,
                actor=actor,
                row=row,
                decision=status,
                reason=reason,
                final_arguments=final_args,
            )
        return ApprovalDecided(
            approval_id=approval_id,
            status=status,
            arguments=dict(arguments) if status == "edited" and arguments is not None else None,
            reason=reason,
        )

    def consume(
        self,
        approval_id: str,
        action_hash: str,
        *,
        now: datetime | None = None,
    ) -> None:
        """Consume a decided approval for exactly the arguments it is bound to (FR-H5)."""
        stamp = iso(now if now is not None else datetime.now(UTC))
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            if row is None:
                raise ApprovalNotFound(f"approval {approval_id!r} was not found")
            current = str(row["status"])
            if current == "consumed":
                raise AlreadyDecided(f"approval {approval_id!r} was already consumed")
            _check_transition(current, "consumed")
            if str(row["action_hash"]) != action_hash:
                raise IllegalTransition(f"approval {approval_id!r} is bound to different arguments")
            updated = conn.execute(
                "UPDATE approvals SET status = 'consumed', consumed_at = ? "
                "WHERE approval_id = ? AND status IN ('approved', 'edited')",
                (stamp, approval_id),
            )
            if updated.rowcount != 1:
                raise AlreadyDecided(f"approval {approval_id!r} changed concurrently")

    def expire_overdue(self, now: datetime, *, actor: str = "system") -> list[ApprovalDecided]:
        """Expire every pending request whose deadline has passed (FR-H6)."""
        stamp = iso(now)
        expired: list[ApprovalDecided] = []
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM approvals WHERE status = 'pending' ORDER BY created_at"
            ).fetchall()
            for row in rows:
                if now < datetime.fromisoformat(str(row["expires_at"])):
                    continue
                original = dict(json.loads(str(row["arguments_json"])))
                reason = "approval request expired"
                updated = conn.execute(
                    "UPDATE approvals SET status = 'expired', reason = ?, decided_by = ?, "
                    "decided_at = ? WHERE approval_id = ? AND status = 'pending'",
                    (reason, actor, stamp, str(row["approval_id"])),
                )
                if updated.rowcount != 1:
                    continue
                self._audit(
                    conn,
                    at=stamp,
                    actor=actor,
                    row=row,
                    decision="expired",
                    reason=reason,
                    final_arguments=original,
                )
                expired.append(
                    ApprovalDecided(
                        approval_id=str(row["approval_id"]), status="expired", reason=reason
                    )
                )
        return expired

    def get(self, approval_id: str) -> StoredApproval:
        """Return one stored approval request."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        if row is None:
            raise ApprovalNotFound(f"approval {approval_id!r} was not found")
        return _stored(row)

    def list_approvals(
        self,
        *,
        include_all: bool = False,
        session_id: str | None = None,
    ) -> list[StoredApproval]:
        """List pending requests, or every request when ``include_all`` is true."""
        clauses: list[str] = []
        params: list[Any] = []
        if not include_all:
            clauses.append("status = 'pending'")
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM approvals{where} ORDER BY created_at, approval_id"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [_stored(row) for row in rows]

    def list_audit(self) -> list[dict[str, Any]]:
        """Return every audit row in insertion order."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit ORDER BY seq").fetchall()
        return [dict(row) for row in rows]


__all__ = [
    "TRANSITIONS",
    "AlreadyDecided",
    "ApprovalNotFound",
    "ApprovalStateError",
    "ApprovalStatus",
    "ApprovalStore",
    "IllegalTransition",
    "StoredApproval",
    "iso",
]
