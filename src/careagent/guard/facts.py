"""FactStore: typed facts learned only from tool results and customer messages.

Facts are rebuilt deterministically from the private history on every guard
evaluation (FR-G3). After a successful write, facts about the touched entities
and the customer profile are invalidated and refreshed from the write's own
result when it returns the entity. In telecom every new customer message also
invalidates customer state, because the customer can pay a bill or change a
line with their own tools (FR-G5). Scalar values are coerced to numbers because
telecom tools return strings such as ``"3.2"``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from careagent.core.models import (
    AssistantMessageItem,
    HistoryItem,
    ToolResultItem,
    UserMessageItem,
)

NON_ID_RE = re.compile(r"[^a-z0-9]+")

_AIRLINE_RESERVATION_WRITES = frozenset(
    {
        "book_reservation",
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
    }
)
_RETAIL_WRITES = frozenset(
    {
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    }
)
_TELECOM_WRITES = frozenset(
    {
        "disable_roaming",
        "enable_roaming",
        "refuel_data",
        "resume_line",
        "send_payment_request",
        "suspend_line",
    }
)
_TELECOM_MUTABLE = ("bills", "customer_bills", "customers", "data_usage", "lines")


def normalize_id(value: str) -> str:
    """Fold an id for case-insensitive comparison ignoring punctuation such as '#'."""
    return NON_ID_RE.sub("", value.lower())


def to_number(value: Any) -> float | None:
    """Coerce a JSON number, numeric string or None into a float (FR-G3)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _loads(content: str) -> Any:
    try:
        return json.loads(content)
    except (ValueError, TypeError):
        return None


def _plain_text(content: str) -> str:
    """Decode a tool result that is a plain string (possibly JSON quoted)."""
    loaded = _loads(content)
    if isinstance(loaded, str):
        return loaded
    return content.strip()


def _dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


@dataclass
class FactStore:
    """All facts of one session plus the raw untrusted texts for grounding."""

    domain: str
    facts: dict[str, Any] = field(default_factory=dict)
    customer_texts: list[str] = field(default_factory=list)
    tool_texts: list[str] = field(default_factory=list)
    user_message_count: int = 0

    # -- raw text checks -----------------------------------------------------

    def all_text(self) -> str:
        return "\n".join([*self.customer_texts, *self.tool_texts])

    def text_seen(self, value: str) -> bool:
        """True when ``value`` appeared in any tool result or customer message."""
        folded = normalize_id(value)
        if not folded:
            return False
        return folded in normalize_id(self.all_text())

    def customer_stated(self, value: str) -> bool:
        """True when ``value`` appeared in a customer message."""
        folded = normalize_id(value)
        if not folded:
            return False
        return any(folded in normalize_id(text) for text in self.customer_texts)

    # -- table accessors -----------------------------------------------------

    def table(self, name: str) -> dict[str, Any]:
        raw = self.facts.get(name)
        return raw if isinstance(raw, dict) else {}

    def reservation(self, reservation_id: str) -> dict[str, Any] | None:
        return _dict(self.table("reservations").get(reservation_id))

    def user(self, user_id: str) -> dict[str, Any] | None:
        return _dict(self.table("users").get(user_id))

    def order(self, order_id: str) -> dict[str, Any] | None:
        return _dict(self.table("orders").get(order_id))

    def customer(self, customer_id: str) -> dict[str, Any] | None:
        return _dict(self.table("customers").get(customer_id))

    def line(self, line_id: str) -> dict[str, Any] | None:
        return _dict(self.table("lines").get(line_id))

    def bill(self, bill_id: str) -> dict[str, Any] | None:
        return _dict(self.table("bills").get(bill_id))

    def plan(self, plan_id: str) -> dict[str, Any] | None:
        return _dict(self.table("plans").get(plan_id))

    def flight(self, flight_number: str) -> dict[str, Any] | None:
        return _dict(self.table("flights").get(flight_number))

    def flight_status(self, flight_number: str, date: str) -> str | None:
        value = self.table("flight_status").get(f"{flight_number}|{date}")
        return value if isinstance(value, str) else None

    def customer_bills(self, customer_id: str) -> list[dict[str, Any]] | None:
        raw = self.table("customer_bills").get(customer_id)
        if not isinstance(raw, list):
            return None
        return [bill for bill in raw if isinstance(bill, dict)]

    def data_usage(self, line_id: str) -> dict[str, Any] | None:
        return _dict(self.table("data_usage").get(line_id))

    @property
    def authenticated_user(self) -> str | None:
        value = self.facts.get("authenticated_user")
        return value if isinstance(value, str) else None

    @property
    def identified_customers(self) -> list[str]:
        raw = self.facts.get("identified_customers")
        return [str(item) for item in raw] if isinstance(raw, list) else []

    # -- mutation ------------------------------------------------------------

    def _clear(self, *names: str) -> None:
        for name in names:
            self.facts.pop(name, None)

    def _invalidate_after_write(self) -> None:
        if self.domain == "airline":
            self._clear("reservations", "users")
        elif self.domain == "retail":
            self._clear("orders", "users")
        else:
            self._clear(*_TELECOM_MUTABLE)

    def _invalidate_after_customer_message(self) -> None:
        if self.domain == "telecom":
            self._clear(*_TELECOM_MUTABLE)

    def _store_entity(self, data: dict[str, Any]) -> None:
        """Store one entity dict under the table that matches its id field."""
        for key, table in (
            ("reservation_id", "reservations"),
            ("order_id", "orders"),
            ("bill_id", "bills"),
            ("line_id", "lines"),
            ("device_id", "devices"),
            ("plan_id", "plans"),
            ("user_id", "users"),
            ("customer_id", "customers"),
        ):
            value = data.get(key)
            if isinstance(value, str) and value:
                self.facts.setdefault(table, {})[value] = data
                return

    def _store_bill(self, bill: dict[str, Any]) -> None:
        bill_id = bill.get("bill_id")
        if isinstance(bill_id, str) and bill_id:
            self.facts.setdefault("bills", {})[bill_id] = bill

    def _store_customer(self, customer: dict[str, Any]) -> None:
        customer_id = customer.get("customer_id")
        if isinstance(customer_id, str) and customer_id:
            self.facts.setdefault("customers", {})[customer_id] = customer
            identified = self.facts.setdefault("identified_customers", [])
            if customer_id not in identified:
                identified.append(customer_id)

    def _ingest_flights(self, value: Any) -> None:
        """Collect flight endpoints and prices from search results (nested lists allowed)."""
        if isinstance(value, list):
            for item in value:
                self._ingest_flights(item)
            return
        data = _dict(value)
        if data is None:
            return
        number = data.get("flight_number")
        origin = data.get("origin")
        destination = data.get("destination")
        if isinstance(number, str) and isinstance(origin, str) and isinstance(destination, str):
            entry: dict[str, Any] = {"origin": origin, "destination": destination}
            prices = _dict(data.get("prices"))
            if prices is not None:
                entry["prices"] = dict(prices)
            date = data.get("date")
            if isinstance(date, str):
                entry["date"] = date
            self.facts.setdefault("flights", {})[number] = entry

    def _apply_result(
        self,
        tool: str,
        args: dict[str, Any],
        content: str,
        is_error: bool,
    ) -> None:
        if is_error:
            return
        loaded = _loads(content)
        data = _dict(loaded)
        if self.domain == "airline":
            self._apply_airline(tool, args, loaded, data, content)
        elif self.domain == "retail":
            self._apply_retail(tool, args, loaded, data, content)
        elif self.domain == "telecom":
            self._apply_telecom(tool, args, loaded, data)

    def _apply_airline(
        self,
        tool: str,
        args: dict[str, Any],
        loaded: Any,
        data: dict[str, Any] | None,
        content: str,
    ) -> None:
        if tool == "get_reservation_details" and data is not None:
            rid = data.get("reservation_id") or args.get("reservation_id")
            if isinstance(rid, str):
                self.facts.setdefault("reservations", {})[rid] = data
        elif tool == "get_user_details" and data is not None:
            uid = data.get("user_id") or args.get("user_id")
            if isinstance(uid, str):
                self.facts.setdefault("users", {})[uid] = data
        elif tool in ("search_direct_flight", "search_onestop_flight"):
            self._ingest_flights(loaded)
        elif tool == "get_flight_status":
            number = args.get("flight_number")
            date = args.get("date")
            if isinstance(number, str) and isinstance(date, str):
                self.facts.setdefault("flight_status", {})[f"{number}|{date}"] = _plain_text(
                    content
                )
        elif tool == "list_all_airports":
            if isinstance(loaded, list):
                codes = [
                    str(item["iata"])
                    for item in loaded
                    if isinstance(item, dict) and isinstance(item.get("iata"), str)
                ]
                self.facts["airports"] = codes
        elif tool in _AIRLINE_RESERVATION_WRITES:
            self._invalidate_after_write()
            if data is not None:
                self._store_entity(data)
        elif tool == "send_certificate":
            self._invalidate_after_write()

    def _apply_retail(
        self,
        tool: str,
        args: dict[str, Any],
        loaded: Any,
        data: dict[str, Any] | None,
        content: str,
    ) -> None:
        if tool == "get_order_details" and data is not None:
            oid = data.get("order_id") or args.get("order_id")
            if isinstance(oid, str):
                self.facts.setdefault("orders", {})[oid] = data
        elif tool == "get_user_details" and data is not None:
            uid = data.get("user_id") or args.get("user_id")
            if isinstance(uid, str):
                self.facts.setdefault("users", {})[uid] = data
        elif tool in ("find_user_id_by_email", "find_user_id_by_name_zip"):
            user_id = _plain_text(content)
            if user_id:
                self.facts["authenticated_user"] = user_id
        elif tool == "get_item_details" and data is not None:
            item_id = data.get("item_id") or args.get("item_id")
            if isinstance(item_id, str):
                self.facts.setdefault("items", {})[item_id] = data
        elif tool == "get_product_details" and data is not None:
            variants = _dict(data.get("variants"))
            if variants is not None:
                for variant in variants.values():
                    variant_data = _dict(variant)
                    if variant_data is not None and isinstance(variant_data.get("item_id"), str):
                        self.facts.setdefault("items", {})[variant_data["item_id"]] = variant_data
        elif tool in _RETAIL_WRITES:
            self._invalidate_after_write()
            if data is not None:
                self._store_entity(data)

    def _apply_telecom(
        self,
        tool: str,
        args: dict[str, Any],
        loaded: Any,
        data: dict[str, Any] | None,
    ) -> None:
        if tool in ("get_customer_by_id", "get_customer_by_phone"):
            if data is not None:
                self._store_customer(data)
        elif tool == "get_customer_by_name":
            if isinstance(loaded, list):
                for item in loaded:
                    if isinstance(item, dict):
                        self._store_customer(item)
            elif data is not None:
                self._store_customer(data)
        elif tool == "get_details_by_id":
            if data is not None:
                if "bill_id" in data:
                    self._store_bill(data)
                else:
                    self._store_entity(data)
        elif tool == "get_bills_for_customer":
            customer_id = args.get("customer_id")
            if isinstance(loaded, list) and isinstance(customer_id, str):
                bills = [bill for bill in loaded if isinstance(bill, dict)]
                for bill in bills:
                    self._store_bill(bill)
                self.facts.setdefault("customer_bills", {})[customer_id] = bills
        elif tool == "get_data_usage":
            line_id = args.get("line_id")
            if data is not None and isinstance(line_id, str):
                self.facts.setdefault("data_usage", {})[line_id] = data
        elif tool in _TELECOM_WRITES:
            self._invalidate_after_write()
            if data is not None:
                if "bill_id" in data:
                    self._store_bill(data)
                else:
                    self._store_entity(data)


def build_fact_store(history: Iterable[HistoryItem], domain: str) -> FactStore:
    """Rebuild a ``FactStore`` from private history in order (FR-G3, FR-G5)."""
    store = FactStore(domain=domain)
    pending_args: dict[str, dict[str, Any]] = {}
    for item in history:
        if isinstance(item, UserMessageItem):
            store.user_message_count += 1
            store.customer_texts.append(item.text)
            store._invalidate_after_customer_message()
        elif isinstance(item, AssistantMessageItem):
            for call in item.tool_calls:
                try:
                    parsed = json.loads(call.arguments) if call.arguments else {}
                except ValueError:
                    parsed = {}
                pending_args[call.call_id] = parsed if isinstance(parsed, dict) else {}
        elif isinstance(item, ToolResultItem):
            store.tool_texts.append(item.content)
            args = pending_args.pop(item.call_id, {})
            store._apply_result(item.tool, args, item.content, item.is_error)
    return store
