"""Errors raised by the agent core and its adapters."""

from __future__ import annotations


class CareAgentError(Exception):
    """Base class for every CareAgent error that is not a configuration error."""


class LLMUnavailable(CareAgentError):
    """The model provider could not answer after all retry attempts."""


class SchemaValidationError(CareAgentError):
    """A tool schema or model reply does not match the expected contract."""


class GuardEvaluationError(CareAgentError):
    """A guardrail raised while evaluating an action."""
