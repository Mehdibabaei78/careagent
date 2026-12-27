"""Unit tests for PII and secret redaction in ``careagent.trace.redact`` (T2.4)."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from careagent.trace.redact import (
    PII_KEYS,
    PII_MARK,
    SECRET_KEYS,
    SECRET_MARK,
    redact_payload,
    redact_text,
)


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("key sk-abcdefgh1234 here", "sk-abcdefgh1234"),
        ("key sk-ant-api03-abcdef here", "sk-ant-api03-abcdef"),
        ("aws AKIAABCDEFGHIJKLMNOP ok", "AKIAABCDEFGHIJKLMNOP"),
        ("google AIzaSyA1234567890abcdefghij ok", "AIzaSyA1234567890abcdefghij"),
        ("git ghp_abcdefghijklmnopqrstuvwxyz ok", "ghp_abcdefghijklmnopqrstuvwxyz"),
        ("pat github_pat_abcdefghijklmnopqrstuvwxyz ok", "github_pat_abcdefghijklmnopqrstuvwxyz"),
        ("auth Bearer abcdefgh1234 here", "abcdefgh1234"),
        ("auth bearer abcdefgh1234 here", "abcdefgh1234"),
    ],
)
def test_secret_patterns_are_always_redacted(text: str, secret: str) -> None:
    """FR-O6: API keys and bearer tokens are redacted whether or not PII redaction is on."""
    for pii in (False, True):
        out = redact_text(text, pii=pii)
        assert secret not in out
        assert SECRET_MARK in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("api_key=abc123def", f"api_key={SECRET_MARK}"),
        ('password: "hunter2"', f"password={SECRET_MARK}"),
        ("access_token = tok_value", f"access_token={SECRET_MARK}"),
        ("PASSWORD=secret", f"PASSWORD={SECRET_MARK}"),
        ("client_secret: 'xyz'", f"client_secret={SECRET_MARK}"),
        ("Authorization: Bearer abcdefgh1234", f"Authorization={SECRET_MARK}"),
        ("plain text stays", "plain text stays"),
    ],
)
def test_key_value_credentials_are_redacted(text: str, expected: str) -> None:
    """FR-O6: credential-like key=value and key: value pairs are redacted from free text."""
    assert redact_text(text, pii=False) == expected


@pytest.mark.parametrize(
    ("text", "mark"),
    [
        ("write jane.doe@example.com now", "[REDACTED_EMAIL]"),
        ("card 4111 1111 1111 1111 ok", "[REDACTED_CARD]"),
        ("card 4111111111111111 ok", "[REDACTED_CARD]"),
        ("call +1 (555) 123-4567 now", "[REDACTED_PHONE]"),
        ("call 5551234567 now", "[REDACTED_PHONE]"),
        ("born 1985-06-15", "[REDACTED_DOB]"),
        ("born 06/15/1985", "[REDACTED_DOB]"),
        ("born 15.06.1985", "[REDACTED_DOB]"),
        ("born June 15, 1985", "[REDACTED_DOB]"),
        ("born 15 June 1985", "[REDACTED_DOB]"),
        ("lives at 123 Main Street now", "[REDACTED_ADDRESS]"),
        ("lives at 4500 Innovation Boulevard now", "[REDACTED_ADDRESS]"),
    ],
)
def test_pii_patterns_redacted_only_when_enabled(text: str, mark: str) -> None:
    """FR-O6: emails, cards, phones, DOB and addresses are redacted only when pii is true."""
    redacted = redact_text(text, pii=True)
    assert mark in redacted
    assert text != redacted
    assert redact_text(text, pii=False) == text


def test_short_or_non_personal_numbers_are_left_alone() -> None:
    """FR-O6: numbers that are not valid phone, card or date shapes are not mangled."""
    for text in (
        "order 42",
        "call 123456789 now",
        "room 1234",
        "ticket 12345678901234567890",
        "version 1.2.3",
    ):
        assert redact_text(text, pii=True) == text


def test_redact_text_secrets_still_removed_when_pii_disabled() -> None:
    """FR-O6: secrets are removed even with pii=false while emails survive."""
    text = "mail jane@example.com with sk-abcdefgh1234"
    out = redact_text(text, pii=False)
    assert "jane@example.com" in out
    assert "sk-abcdefgh1234" not in out
    assert SECRET_MARK in out
    assert PII_MARK not in out


@pytest.mark.parametrize("key", sorted(SECRET_KEYS))
def test_secret_named_keys_are_redacted_without_pattern_match(key: str) -> None:
    """FR-O6: values under credential-named keys are replaced regardless of value shape."""
    for variant in (key, key.upper(), f" {key} "):
        out = redact_payload({variant: "opaque"}, pii=False)
        assert out == {variant: SECRET_MARK}
        assert redact_payload({variant: "opaque"}, pii=True) == {variant: SECRET_MARK}


@pytest.mark.parametrize("key", sorted(PII_KEYS))
def test_pii_named_keys_are_redacted_only_when_pii_is_true(key: str) -> None:
    """FR-O6: values under PII-named keys are replaced only when pii redaction is enabled."""
    for variant in (key, key.upper(), f" {key} "):
        assert redact_payload({variant: "opaque"}, pii=True) == {variant: PII_MARK}
        assert redact_payload({variant: "opaque"}, pii=False) == {variant: "opaque"}


def test_redact_payload_recurses_without_mutating_input() -> None:
    """FR-O6: nested dictionaries, lists and tuples are redacted into new containers."""
    original: dict[str, Any] = {
        "api_key": "raw",
        "email": "raw",
        "nested": {
            "text": "jane@example.com sk-abcdefgh1234",
            "items": [{"phone": "x"}, ("plain", {"password": "p"})],
        },
        "count": 3,
        "flag": True,
        "missing": None,
    }
    snapshot = {
        "api_key": "raw",
        "email": "raw",
        "nested": {
            "text": "jane@example.com sk-abcdefgh1234",
            "items": [{"phone": "x"}, ("plain", {"password": "p"})],
        },
        "count": 3,
        "flag": True,
        "missing": None,
    }
    out = redact_payload(original, pii=True)
    assert original == snapshot
    assert out["api_key"] == SECRET_MARK
    assert out["email"] == PII_MARK
    text = out["nested"]["text"]
    assert "jane@example.com" not in text and "sk-abcdefgh1234" not in text
    items = out["nested"]["items"]
    assert isinstance(items, list)
    assert items[0] == {"phone": PII_MARK}
    assert items[1] == ["plain", {"password": SECRET_MARK}]
    assert out["count"] == 3 and out["flag"] is True and out["missing"] is None

    secrets_only = redact_payload(original, pii=False)
    assert secrets_only["api_key"] == SECRET_MARK
    assert secrets_only["email"] == "raw"
    assert "jane@example.com" in secrets_only["nested"]["text"]
    assert secrets_only["nested"]["items"][0] == {"phone": "x"}
    assert secrets_only["nested"]["items"][1] == ["plain", {"password": SECRET_MARK}]


def test_redact_payload_accepts_non_string_keys_and_scalars() -> None:
    """FR-O6: non-string mapping keys become strings and scalar values survive redaction."""
    out = redact_payload({1: "value", "api_key": "raw"}, pii=True)
    assert out == {"1": "value", "api_key": SECRET_MARK}
    assert redact_payload("text", pii=True) == "text"
    assert redact_payload(7, pii=True) == 7
    assert redact_payload(None, pii=True) is None


def test_redaction_is_idempotent() -> None:
    """FR-O6: redacting an already-redacted payload or text changes nothing."""
    text = "jane@example.com +1 (555) 123-4567 4111111111111111 123 Main Street sk-abcdefgh1234"
    once = redact_text(text, pii=True)
    assert redact_text(once, pii=True) == once
    payload = {"email": "a@b.co", "note": text, "password": "x", "nested": [text]}
    redacted = redact_payload(payload, pii=True)
    assert redact_payload(redacted, pii=True) == redacted


FRAGMENTS = [
    "hello",
    "world",
    "user@example.com",
    "sk-abcdefgh1234",
    "AKIAABCDEFGHIJKLMNOP",
    "password=secretvalue",
    "5551234567",
    "4111111111111111",
    "123 Main Street",
    "1985-06-15",
    "token=abc",
    "Bearer abcdefgh1234",
    "plain",
    "42",
]


@settings(max_examples=40, deadline=None)
@given(st.lists(st.sampled_from(FRAGMENTS), min_size=1, max_size=6))
def test_property_redaction_removes_secrets_and_is_idempotent(fragments: list[str]) -> None:
    """FR-O6: for arbitrary token combinations secrets never survive and redaction is stable."""
    text = " ".join(fragments)
    for pii in (False, True):
        once = redact_text(text, pii=pii)
        assert redact_text(once, pii=pii) == once
        for secret in (
            "sk-abcdefgh1234",
            "AKIAABCDEFGHIJKLMNOP",
            "secretvalue",
            "Bearer abcdefgh1234",
        ):
            if secret in fragments or any(secret in item for item in fragments):
                assert secret not in once
    if "user@example.com" in fragments:
        assert "user@example.com" not in redact_text(text, pii=True)


def test_redaction_is_idempotent_when_dob_shortens_phone_candidate() -> None:
    """FR-O6: redacting a DOB must not expose a phone number on a second pass."""
    once = redact_text("5551234567 42 1985-06-15", pii=True)
    assert once == "[REDACTED_PHONE] [REDACTED_DOB]"
    assert redact_text(once, pii=True) == once
