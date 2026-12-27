"""PII and secret redaction for trace payloads (FR-O6, T2.4).

Secrets (API keys, bearer tokens, password-like key/value pairs and
credential-named fields) are always redacted. Personal data (email, phone,
date of birth, street address and card digits) is redacted when redact_pii is
true; benchmark runs may disable it because the data is synthetic and replay
needs exact arguments.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

SECRET_MARK: Final[str] = "[REDACTED_SECRET]"
PII_MARK: Final[str] = "[REDACTED_PII]"

SECRET_KEYS: Final[frozenset[str]] = frozenset(
    {
        "api_key",
        "apikey",
        "api_secret",
        "client_secret",
        "password",
        "passwd",
        "pwd",
        "token",
        "access_token",
        "refresh_token",
        "authorization",
        "auth",
        "bearer",
    }
)

PII_KEYS: Final[frozenset[str]] = frozenset(
    {
        "email",
        "phone",
        "phone_number",
        "mobile",
        "dob",
        "date_of_birth",
        "address",
        "street_address",
        "card",
        "card_number",
    }
)

_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic style keys (sk-..., sk-ant-..., sk-proj-...).
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}"),
    # AWS access key ids.
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![0-9A-Z])"),
    # Google API keys.
    re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{20,}"),
    # GitHub tokens.
    re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}"),
    # Authorization bearer tokens.
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    # key=value / key: "value" pairs for credential-like names.
    re.compile(
        r"(?i)([\"']?\b(?:api[_-]?key|apikey|api[_-]?secret|client[_-]?secret|secret"
        r"|access[_-]?token|refresh[_-]?token|token|password|passwd|pwd|authorization)\b[\"']?)"
        r"\s*[:=]\s*[\"']?[^\s\"',;]+[\"']?"
    ),
)

_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_CARD_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z\d-])(?:\d[ -]?){12,18}\d(?![A-Za-z\d-])"
)
_PHONE_RE: Final[re.Pattern[str]] = re.compile(r"(?<![\w+])(?:\+?\d[\d ().-]{8,}\d)(?!\w)")
_DOB_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b"),
    re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b"),
    re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|October"
        r"|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?"
        r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July"
        r"|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept"
        r"|Oct|Nov|Dec)\.?,?\s+\d{4}\b",
        re.IGNORECASE,
    ),
)
_ADDRESS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b\d{1,5}\s+(?:[A-Za-z0-9.'-]+\s+){0,4}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard"
    r"|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Place|Pl|Way|Terrace|Circle|Cir)\b\.?",
    re.IGNORECASE,
)


def _digits(value: str) -> int:
    return sum(1 for char in value if char.isdigit())


def _redact_secrets(text: str) -> str:
    result = text
    for pattern in _SECRET_VALUE_PATTERNS:
        if pattern.groups:
            result = pattern.sub(r"\1=" + SECRET_MARK, result)
        else:
            result = pattern.sub(SECRET_MARK, result)
    return result


def _redact_card(match: re.Match[str]) -> str:
    return "[REDACTED_CARD]" if 13 <= _digits(match.group(0)) <= 19 else match.group(0)


def _redact_phone(match: re.Match[str]) -> str:
    return "[REDACTED_PHONE]" if 10 <= _digits(match.group(0)) <= 15 else match.group(0)


def _redact_pii(text: str) -> str:
    result = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    result = _CARD_RE.sub(_redact_card, result)
    result = _PHONE_RE.sub(_redact_phone, result)
    for pattern in _DOB_RES:
        result = pattern.sub("[REDACTED_DOB]", result)
    return _ADDRESS_RE.sub("[REDACTED_ADDRESS]", result)


def redact_text(text: str, *, pii: bool) -> str:
    """Redact secrets from text; also redact PII when pii is true."""
    result = _redact_secrets(text)
    if pii:
        # One replacement can shorten a neighbouring candidate enough for a
        # later pattern to match (for example, a DOB beside a phone number).
        # Repeat to a fixed point so redaction is idempotent.
        for _ in range(10):
            redacted = _redact_pii(result)
            if redacted == result:
                break
            result = redacted
    return result


def redact_payload(value: Any, *, pii: bool) -> Any:
    """Recursively redact a JSON-like payload.

    Key-based redaction handles values that carry no recognizable pattern
    (for example a bare phone number under a phone key).
    """
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            lowered = key.strip().lower()
            if lowered in SECRET_KEYS:
                cleaned[key] = SECRET_MARK
            elif pii and lowered in PII_KEYS:
                cleaned[key] = PII_MARK
            else:
                cleaned[key] = redact_payload(item, pii=pii)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact_payload(item, pii=pii) for item in value]
    if isinstance(value, str):
        return redact_text(value, pii=pii)
    return value
