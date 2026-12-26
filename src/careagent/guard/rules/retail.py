"""Retail guardrail rules (Appendix B.1, RET-*)."""

from __future__ import annotations

from careagent.core.models import GuardVerdict
from careagent.guard.rules.base import (
    BASE_CONFIRM_RETAIL,
    RuleContext,
    RuleSpec,
    allow,
    block,
    ev,
    need,
)

RETAIL_WRITES = (
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
)


def check_auth(ctx: RuleContext) -> GuardVerdict:
    if ctx.facts.authenticated_user:
        return allow()
    return block(
        reason=(
            "the customer has not been authenticated: no successful "
            "find_user_id_by_email or find_user_id_by_name_zip in this session"
        ),
        next_step=(
            "Call find_user_id_by_email (or find_user_id_by_name_zip) with the customer's "
            "details before any other write."
        ),
    )


def check_ownership(ctx: RuleContext) -> GuardVerdict:
    authenticated = ctx.facts.authenticated_user
    if not authenticated:
        return allow()  # RET-AUTH blocks this case first
    user_id = ctx.arguments.get("user_id")
    if isinstance(user_id, str) and user_id:
        if user_id != authenticated:
            return block(
                reason=(
                    f"user_id {user_id!r} differs from the authenticated customer {authenticated!r}"
                ),
                next_step="Only change the authenticated customer's own records.",
            )
        return allow()
    order_id = ctx.arguments.get("order_id")
    if not isinstance(order_id, str):
        return allow()
    order = ctx.facts.order(order_id)
    if order is None:
        return need(ev("get_order_details", order_id=order_id))
    owner = order.get("user_id")
    if isinstance(owner, str) and owner != authenticated:
        return block(
            reason=(
                f"order {order_id!r} belongs to {owner!r}, not the authenticated customer "
                f"{authenticated!r}"
            ),
            next_step="Explain that you can only help with the authenticated customer's orders.",
        )
    return allow()


RETAIL_RULES: list[RuleSpec] = [
    RuleSpec("RET-AUTH", None, "identity", "enforce", check_auth),
    RuleSpec("RET-OWNERSHIP", None, "identity", "enforce", check_ownership),
    BASE_CONFIRM_RETAIL,
]
