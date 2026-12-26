"""Impact estimation: the money at stake for one proposed write (FR-H1).

Every estimate comes from facts observed in tool results (or from the tool
arguments themselves for a booking). An amount that cannot be computed is
``None``; the approval policy treats ``None`` as over the threshold.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from careagent.guard.facts import FactStore, to_number


def _list(value: Any) -> list[Any] | None:
    return value if isinstance(value, list) else None


def _dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _sum_amounts(records: Any, key: str) -> float | None:
    items = _list(records)
    if not items:
        return None
    total = 0.0
    for item in items:
        data = _dict(item)
        if data is None:
            return None
        value = to_number(data.get(key))
        if value is None:
            return None
        total += value
    return total


class ImpactEstimator:
    """Compute the money at stake per write tool from observed facts (Appendix D)."""

    def estimate(self, tool: str, arguments: dict[str, Any], facts: FactStore) -> float | None:
        """Return the dollar amount at stake, or ``None`` when it is unknown."""
        handler = _HANDLERS.get(tool)
        if handler is None:
            return None
        try:
            return handler(arguments, facts)
        except (TypeError, ValueError, KeyError):
            return None


def _book_reservation(arguments: dict[str, Any], facts: FactStore) -> float | None:
    del facts
    return _sum_amounts(arguments.get("payment_methods"), "amount")


def _cancel_reservation(arguments: dict[str, Any], facts: FactStore) -> float | None:
    reservation_id = arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return None
    reservation = facts.reservation(reservation_id)
    if reservation is None:
        return None
    return _sum_amounts(reservation.get("payment_history"), "amount")


def _update_reservation_flights(arguments: dict[str, Any], facts: FactStore) -> float | None:
    reservation_id = arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return None
    reservation = facts.reservation(reservation_id)
    if reservation is None:
        return None
    passengers = _list(reservation.get("passengers"))
    if not passengers:
        return None
    count = len(passengers)
    old_flights = _list(reservation.get("flights"))
    if old_flights is None:
        return None
    old_total = 0.0
    for item in old_flights:
        data = _dict(item)
        price = to_number(data.get("price")) if data is not None else None
        if data is None or price is None:
            return None
        old_total += price * count
    new_flights = _list(arguments.get("flights"))
    if new_flights is None:
        return None
    cabin = arguments.get("cabin")
    new_total = 0.0
    for item in new_flights:
        data = _dict(item)
        if data is None:
            return None
        number = data.get("flight_number")
        date = data.get("date")
        matching: dict[str, Any] | None = None
        for old in old_flights:
            old_data = _dict(old)
            if old_data is None:
                continue
            if (
                old_data.get("flight_number") == number
                and old_data.get("date") == date
                and cabin == reservation.get("cabin")
            ):
                matching = old_data
                break
        if matching is not None:
            price = to_number(matching.get("price"))
        else:
            fact = facts.flight(str(number)) if isinstance(number, str) else None
            if fact is None or not isinstance(fact.get("date"), str):
                return None
            if fact.get("date") not in (None, date):
                return None
            prices = _dict(fact.get("prices"))
            if prices is None or not isinstance(cabin, str):
                return None
            price = to_number(prices.get(cabin))
        if price is None:
            return None
        new_total += price * count
    return abs(new_total - old_total)


def _send_certificate(arguments: dict[str, Any], facts: FactStore) -> float | None:
    del facts
    return to_number(arguments.get("amount"))


def _retail_order(
    arguments: dict[str, Any], facts: FactStore
) -> tuple[dict[str, Any], list[Any]] | None:
    order_id = arguments.get("order_id")
    if not isinstance(order_id, str):
        return None
    order = facts.order(order_id)
    if order is None:
        return None
    items = _list(order.get("items"))
    if items is None:
        return None
    return order, items


def _item_prices(items: list[Any]) -> dict[str, float] | None:
    prices: dict[str, float] = {}
    for item in items:
        data = _dict(item)
        if data is None:
            return None
        item_id = data.get("item_id")
        price = to_number(data.get("price"))
        if not isinstance(item_id, str) or price is None:
            return None
        prices[item_id] = price
    return prices


def _cancel_pending_order(arguments: dict[str, Any], facts: FactStore) -> float | None:
    found = _retail_order(arguments, facts)
    if found is None:
        return None
    order, items = found
    payments = _sum_amounts(order.get("payment_history"), "amount")
    if payments is not None:
        return payments
    prices = _item_prices(items)
    if prices is None:
        return None
    return sum(prices.values())


def _return_delivered_order_items(arguments: dict[str, Any], facts: FactStore) -> float | None:
    found = _retail_order(arguments, facts)
    if found is None:
        return None
    _, items = found
    prices = _item_prices(items)
    requested = _list(arguments.get("item_ids"))
    if prices is None or requested is None or not requested:
        return None
    total = 0.0
    for item_id, count in Counter(str(value) for value in requested).items():
        price = prices.get(item_id)
        if price is None:
            return None
        total += price * count
    return total


def _price_change(arguments: dict[str, Any], facts: FactStore) -> float | None:
    found = _retail_order(arguments, facts)
    if found is None:
        return None
    _, items = found
    old_prices = _item_prices(items)
    old_ids = _list(arguments.get("item_ids"))
    new_ids = _list(arguments.get("new_item_ids"))
    if old_prices is None or old_ids is None or new_ids is None:
        return None
    if len(old_ids) != len(new_ids) or not old_ids:
        return None
    item_facts = facts.table("items")
    old_total = 0.0
    new_total = 0.0
    for old_id, new_id in zip(old_ids, new_ids, strict=True):
        old_price = old_prices.get(str(old_id))
        if old_price is None:
            return None
        new_data = _dict(item_facts.get(str(new_id)))
        new_price = to_number(new_data.get("price")) if new_data is not None else None
        if new_price is None:
            return None
        old_total += old_price
        new_total += new_price
    return abs(new_total - old_total)


def _refuel_data(arguments: dict[str, Any], facts: FactStore) -> float | None:
    gb = to_number(arguments.get("gb_amount"))
    line_id = arguments.get("line_id")
    if gb is None or not isinstance(line_id, str):
        return None
    line = facts.line(line_id)
    if line is None:
        return None
    plan_id = line.get("plan_id")
    plan = facts.plan(plan_id) if isinstance(plan_id, str) else None
    price = to_number(plan.get("data_refueling_price_per_gb")) if plan is not None else None
    if price is None:
        return None
    return abs(gb * price)


def _send_payment_request(arguments: dict[str, Any], facts: FactStore) -> float | None:
    bill_id = arguments.get("bill_id")
    if not isinstance(bill_id, str):
        return None
    bill = facts.bill(bill_id)
    if bill is None:
        return None
    return to_number(bill.get("total_due"))


_HANDLERS = {
    "book_reservation": _book_reservation,
    "cancel_reservation": _cancel_reservation,
    "update_reservation_flights": _update_reservation_flights,
    "send_certificate": _send_certificate,
    "cancel_pending_order": _cancel_pending_order,
    "return_delivered_order_items": _return_delivered_order_items,
    "exchange_delivered_order_items": _price_change,
    "modify_pending_order_items": _price_change,
    "refuel_data": _refuel_data,
    "send_payment_request": _send_payment_request,
}


def fact_json(value: Any) -> str:
    """Stable compact JSON used in audit and packet snapshots."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


__all__ = ["ImpactEstimator", "fact_json"]
