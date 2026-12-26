"""Telecom guardrail rules (Appendix B.1, TEL-*)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

from careagent.core.models import GuardVerdict, NeedEvidence
from careagent.guard.facts import to_number
from careagent.guard.rules.base import (
    BASE_CONFIRM_TELECOM,
    RuleContext,
    RuleSpec,
    _need_verdict,
    allow,
    block,
    ev,
    need,
)


def _customer_id(ctx: RuleContext) -> str | None:
    value = ctx.arguments.get("customer_id")
    return value if isinstance(value, str) and value else None


def check_identified(ctx: RuleContext) -> GuardVerdict:
    customer_id = _customer_id(ctx)
    if customer_id is None:
        return allow()
    if customer_id in ctx.facts.identified_customers:
        return allow()
    return block(
        reason=(
            f"customer_id {customer_id!r} was not returned by any get_customer_by_* call "
            "in this session"
        ),
        next_step=(
            "Identify the customer first with get_customer_by_phone, get_customer_by_name "
            "or get_customer_by_id."
        ),
    )


def _bill_status(bill: Mapping[str, Any]) -> str:
    status = bill.get("status")
    if isinstance(status, Mapping):
        status = status.get("value", status.get("name"))
    return str(status) if status is not None else ""


def check_bill_overdue(ctx: RuleContext) -> GuardVerdict:
    bill_id = ctx.arguments.get("bill_id")
    if not isinstance(bill_id, str):
        return allow()
    bill = ctx.facts.bill(bill_id)
    if bill is None:
        return need(ev("get_details_by_id", id=bill_id))
    status = _bill_status(bill)
    if status != "Overdue":
        return block(
            reason=f"bill {bill_id!r} has status {status or 'unknown'!r}, not 'Overdue'",
            next_step="Only send a payment request for an Overdue bill.",
        )
    return allow()


def _customer_bills(
    ctx: RuleContext, customer_id: str
) -> tuple[list[dict[str, Any]] | None, NeedEvidence | None]:
    bills = ctx.facts.customer_bills(customer_id)
    if bills is None:
        return None, need(ev("get_bills_for_customer", customer_id=customer_id, limit=100))
    return bills, None


def check_resume_overdue(ctx: RuleContext) -> GuardVerdict:
    customer_id = _customer_id(ctx)
    if customer_id is None:
        return allow()
    bills, pending = _customer_bills(ctx, customer_id)
    if bills is None:
        return _need_verdict(pending)
    overdue = [str(bill.get("bill_id", "?")) for bill in bills if _bill_status(bill) == "Overdue"]
    if overdue:
        return block(
            reason=f"customer has overdue bills: {', '.join(overdue)}",
            next_step="Explain that the line cannot be resumed while a bill is Overdue.",
        )
    return allow()


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def check_resume_contract(ctx: RuleContext) -> GuardVerdict:
    line_id = ctx.arguments.get("line_id")
    if not isinstance(line_id, str):
        return allow()
    line = ctx.facts.line(line_id)
    if line is None:
        return need(ev("get_details_by_id", id=line_id))
    end = _parse_date(line.get("contract_end_date"))
    if end is None or ctx.policy_time is None:
        return allow()
    if end < ctx.policy_time.date():
        return block(
            reason=(
                f"line {line_id!r} contract ended on {end.isoformat()}, before policy date "
                f"{ctx.policy_time.date().isoformat()}"
            ),
            next_step="Explain that a line with an ended contract cannot be resumed.",
        )
    return allow()


def check_refuel_max(ctx: RuleContext) -> GuardVerdict:
    amount = to_number(ctx.arguments.get("gb_amount"))
    if amount is not None and amount > 2:
        return block(
            reason=f"refuel amount {amount} GB is above the 2 GB maximum",
            next_step="Offer to refuel at most 2 GB of data.",
        )
    return allow()


TELECOM_RULES: list[RuleSpec] = [
    RuleSpec("TEL-IDENTIFIED", None, "identity", "enforce", check_identified),
    RuleSpec(
        "TEL-BILL-OVERDUE", ("send_payment_request",), "domain", "enforce", check_bill_overdue
    ),
    RuleSpec("TEL-RESUME-OVERDUE", ("resume_line",), "domain", "enforce", check_resume_overdue),
    RuleSpec("TEL-RESUME-CONTRACT", ("resume_line",), "domain", "enforce", check_resume_contract),
    RuleSpec("TEL-REFUEL-MAX", ("refuel_data",), "domain", "enforce", check_refuel_max),
    BASE_CONFIRM_TELECOM,
]
