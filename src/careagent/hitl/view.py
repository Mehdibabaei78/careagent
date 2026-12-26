"""Plain-text approval views for `approvals list/show` and the inline prompt (FR-H3).

Everything returns a deterministic string so golden tests can pin the output.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from careagent.core.models import ApprovalRequest
from careagent.hitl.store import StoredApproval


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _format_amount(amount: float | None) -> str:
    if amount is None:
        return "unknown (counts as over threshold)"
    return f"${amount:.2f}"


def _format_remaining(expires_at: datetime, now: datetime | None) -> str:
    if now is None:
        now = datetime.now(UTC)
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    seconds = int((expires_at - now).total_seconds())
    if seconds <= 0:
        return "expired"
    minutes, remainder = divmod(seconds, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes}m {remainder}s"
    return f"{minutes}m {remainder}s"


def _guard_summary(request: ApprovalRequest) -> str:
    if not request.guard_results:
        return "-"
    parts: list[str] = []
    for verdict in request.guard_results:
        kind = getattr(verdict, "type", "unknown")
        rule = getattr(verdict, "rule_id", None)
        parts.append(f"{kind}" if rule is None else f"{kind}({rule})")
    return ", ".join(parts)


def _render(
    request: ApprovalRequest,
    *,
    status: str = "pending",
    reason: str | None = None,
    now: datetime | None = None,
) -> str:
    lines = [
        f"Approval: {request.approval_id}",
        f"Session: {request.session_id}  Step: {request.step}  Status: {status}",
        f"Tool: {request.tool}",
        f"Arguments: {_compact(request.arguments)}",
        f"Amount: {_format_amount(request.amount_usd)}",
        f"Risk: {request.risk_reason or '-'}",
        f"Guard results: {_guard_summary(request)}",
        f"Facts used: {_compact(request.facts_used)}",
        f"Thought: {request.thought or '-'}",
        f"Last customer message: {request.last_customer_message or '-'}",
        (
            f"Created: {request.created_at.isoformat()}  "
            f"Expires: {request.expires_at.isoformat()}  "
            f"Time left: {_format_remaining(request.expires_at, now)}"
        ),
    ]
    if reason:
        lines.append(f"Reason: {reason}")
    return "\n".join(lines)


def render_approval_request(
    request: ApprovalRequest,
    *,
    status: str = "pending",
    reason: str | None = None,
    now: datetime | None = None,
) -> str:
    """Render one approval request with every field a reviewer needs (FR-H3)."""
    return _render(request, status=status, reason=reason, now=now)


def render_stored_approval(row: StoredApproval, *, now: datetime | None = None) -> str:
    """Render one stored approval, showing final arguments when edited."""
    return _render(row.request_for_review(), status=row.status, reason=row.reason, now=now)


def render_approval_list(rows: Sequence[StoredApproval]) -> str:
    """Render one row per stored approval request."""
    if not rows:
        return "No approval requests."
    header = ("APPROVAL", "STATUS", "TOOL", "AMOUNT", "SESSION", "CREATED")
    table: list[tuple[str, ...]] = [header]
    for row in rows:
        table.append(
            (
                row.approval_id,
                row.status,
                row.tool,
                _format_amount(row.request.amount_usd),
                row.session_id,
                row.created_at,
            )
        )
    widths = [max(len(line[i]) for line in table) for i in range(len(header))]
    lines: list[str] = []
    for index, line in enumerate(table):
        cells = [line[i].ljust(widths[i]) for i in range(len(line) - 1)]
        cells.append(line[-1])
        lines.append("  ".join(cells).rstrip())
        if index == 0:
            lines.append("  ".join("-" * width for width in widths).rstrip())
    return "\n".join(lines)


__all__ = ["render_approval_list", "render_approval_request", "render_stored_approval"]
