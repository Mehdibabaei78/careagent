"""Unit tests for the core data contracts in ``careagent.core.models``."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError

from careagent.core.models import (
    AgentState,
    Allow,
    ApprovalDecided,
    ApprovalDecision,
    ApprovalPending,
    ApprovalRequest,
    ApprovalShadowed,
    AssistantMessageItem,
    AwaitApproval,
    Block,
    CallTool,
    ConfirmationState,
    Counters,
    CustomerSaid,
    FactStoreData,
    Fail,
    FeedbackItem,
    GuardVerdict,
    HistoryItem,
    LLMReply,
    LLMRequest,
    NeedEvidence,
    Phase,
    RawToolCall,
    Respond,
    StepResult,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
    ToolReturned,
    ToolSpec,
    Usage,
    UserMessageItem,
    canonical_json,
)
from careagent.core.ports import (
    AllowAllGuard,
    AllowAllOutputGuard,
    NoApprovalPolicy,
    NullTrace,
    SystemClock,
)


def _json_scalar() -> st.SearchStrategy[Any]:
    return st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-10_000, 10_000),
        st.floats(allow_nan=False, allow_infinity=False, width=32),
        st.text(max_size=12),
    )


def _json_value() -> st.SearchStrategy[Any]:
    return st.recursive(
        _json_scalar(),
        lambda children: st.one_of(
            st.lists(children, max_size=3),
            st.dictionaries(st.text(min_size=1, max_size=6), children, max_size=3),
        ),
        max_leaves=8,
    )


def _raw_call() -> st.SearchStrategy[RawToolCall]:
    return st.builds(
        RawToolCall,
        call_id=st.text(max_size=8),
        name=st.sampled_from(["get_user", "update_user", "respond_to_user"]),
        arguments=st.text(max_size=12),
    )


def _history_item() -> st.SearchStrategy[HistoryItem]:
    return st.one_of(
        st.builds(UserMessageItem, text=st.text(max_size=20)),
        st.builds(
            AssistantMessageItem,
            content=st.one_of(st.none(), st.text(max_size=20)),
            thought=st.one_of(st.none(), st.text(max_size=20)),
            tool_calls=st.lists(_raw_call(), max_size=1),
        ),
        st.builds(
            ToolResultItem,
            call_id=st.text(max_size=8),
            tool=st.sampled_from(["get_user", "update_user", "respond_to_user"]),
            content=st.text(max_size=20),
            is_error=st.booleans(),
        ),
        st.builds(FeedbackItem, text=st.text(max_size=20)),
    )


def _usage() -> st.SearchStrategy[Usage]:
    return st.builds(
        Usage,
        llm_calls=st.integers(0, 100),
        input_tokens=st.integers(0, 100_000),
        output_tokens=st.integers(0, 100_000),
        cached_tokens=st.integers(0, 100_000),
        cost_usd=st.one_of(
            st.none(),
            st.floats(allow_nan=False, allow_infinity=False, min_value=0, max_value=1000),
        ),
        latency_ms=st.integers(0, 60_000),
    )


def _state() -> st.SearchStrategy[AgentState]:
    return st.builds(
        AgentState,
        schema_version=st.just(1),
        session_id=st.text(min_size=1, max_size=12),
        domain=st.sampled_from(["airline", "retail", "telecom", "mock"]),
        phase=st.sampled_from(list(Phase)),
        step=st.integers(0, 1000),
        history=st.lists(_history_item(), max_size=5),
        facts=st.builds(
            FactStoreData,
            facts=st.dictionaries(st.text(max_size=6), _json_value(), max_size=3),
        ),
        pending=st.one_of(
            st.none(),
            st.builds(
                ToolCallProposal,
                call_id=st.text(max_size=8),
                tool=st.sampled_from(["get_user", "update_user"]),
                arguments=st.dictionaries(
                    st.text(min_size=1, max_size=6), _json_value(), max_size=3
                ),
                thought=st.one_of(st.none(), st.text(max_size=20)),
            ),
        ),
        pending_approval_id=st.one_of(st.none(), st.text(max_size=8)),
        confirmation=st.builds(
            ConfirmationState,
            status=st.sampled_from(["none", "confirmed", "denied", "unclear"]),
            last_message=st.one_of(st.none(), st.text(max_size=20)),
        ),
        counters=st.builds(
            Counters,
            llm_calls=st.integers(0, 100),
            env_errors=st.integers(0, 20),
            blocks_by_action=st.dictionaries(st.text(max_size=8), st.integers(0, 5), max_size=2),
            fallbacks=st.integers(0, 2),
        ),
        usage=_usage(),
    )


@settings(max_examples=60, deadline=None)
@given(state=_state())
def test_agent_state_round_trips_through_json(state: AgentState) -> None:
    """FR-R11: AgentState round-trips through JSON without losing any field."""
    raw = state.to_json()
    restored = AgentState.from_json(raw)
    assert restored == state
    assert restored.to_json() == raw
    assert json.loads(raw) == json.loads(restored.to_json())


@settings(max_examples=30, deadline=None)
@given(first=_usage(), second=_usage())
def test_usage_plus_sums_fields_and_none_cost_is_contagious(first: Usage, second: Usage) -> None:
    """FR-R11: Usage.plus adds every field and keeps cost_usd unknown if either side is."""
    total = first.plus(second)
    assert total.llm_calls == first.llm_calls + second.llm_calls
    assert total.input_tokens == first.input_tokens + second.input_tokens
    assert total.output_tokens == first.output_tokens + second.output_tokens
    assert total.cached_tokens == first.cached_tokens + second.cached_tokens
    assert total.latency_ms == first.latency_ms + second.latency_ms
    if first.cost_usd is None or second.cost_usd is None:
        assert total.cost_usd is None
    else:
        assert total.cost_usd == pytest.approx(first.cost_usd + second.cost_usd)


def test_usage_plus_with_known_costs() -> None:
    """FR-R11: two known costs add up and unknown cost stays None."""
    total = Usage(llm_calls=1, cost_usd=0.5).plus(Usage(llm_calls=2, cost_usd=0.25))
    assert total.llm_calls == 3
    assert total.cost_usd == pytest.approx(0.75)
    assert Usage(cost_usd=None).plus(Usage(cost_usd=1.0)).cost_usd is None
    assert Usage(cost_usd=1.0).plus(Usage(cost_usd=None)).cost_usd is None


def test_canonical_json_sorts_keys_and_keeps_unicode() -> None:
    """FR-R11: canonical_json is stable and never escapes non-ASCII text."""
    value = {"b": 1, "a": {"z": "café ☕", "y": [3, 2]}}
    assert canonical_json(value) == '{"a":{"y":[3,2],"z":"café ☕"},"b":1}'
    assert canonical_json({"a": 1, "b": 2}) == canonical_json({"b": 2, "a": 1})


def test_approval_decision_from_outcome_copies_fields() -> None:
    """FR-R11: ApprovalDecision.from_outcome maps a decided outcome into a resume decision."""
    outcome = ApprovalDecided(
        approval_id="apr_1",
        status="edited",
        arguments={"user_id": "u2"},
        reason="changed the id",
    )
    decision = ApprovalDecision.from_outcome(outcome)
    assert decision.type == "edited"
    assert decision.approval_id == "apr_1"
    assert decision.arguments == {"user_id": "u2"}
    assert decision.reason == "changed the id"


def test_models_forbid_extra_fields_and_are_frozen() -> None:
    """FR-R11: data contracts reject unknown fields and cannot be mutated."""
    with pytest.raises(ValidationError):
        ToolSpec(name="t", description="d", parameters={}, kind=ToolKind.READ, extra=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        AgentState(
            session_id="s1",
            domain="mock",
            history=[],
            facts=FactStoreData(),
            confirmation=ConfirmationState(),
            counters=Counters(),
            usage=Usage(),
            surprise=1,  # type: ignore[call-arg]
        )
    spec = ToolSpec(name="t", description="d", parameters={}, kind=ToolKind.READ)
    with pytest.raises(ValidationError):
        spec.name = "other"  # type: ignore[misc]
    decision = ApprovalDecision(type="approved", approval_id="apr_1")
    with pytest.raises(ValidationError):
        decision.type = "rejected"  # type: ignore[misc]


def test_discriminated_unions_parse_by_type_field() -> None:
    """FR-R1: observations, results, verdicts and history items are discriminated unions."""
    observation_adapter = TypeAdapter(CustomerSaid | ToolReturned)
    assert isinstance(
        observation_adapter.validate_python({"type": "customer_said", "text": "hi"}),
        CustomerSaid,
    )
    assert isinstance(
        observation_adapter.validate_python(
            {"type": "tool_returned", "call_id": "c1", "content": "ok"}
        ),
        ToolReturned,
    )

    result_adapter = TypeAdapter(StepResult)
    assert isinstance(
        result_adapter.validate_python({"type": "respond", "message": "hi", "usage": {}}), Respond
    )
    assert isinstance(
        result_adapter.validate_python(
            {
                "type": "call_tool",
                "call_id": "c1",
                "tool": "t",
                "arguments": {},
                "origin": "model",
                "usage": {},
            }
        ),
        CallTool,
    )
    assert isinstance(
        result_adapter.validate_python({"type": "fail", "error_type": "x", "detail": "y"}),
        Fail,
    )
    assert isinstance(
        result_adapter.validate_python(
            {
                "type": "await_approval",
                "approval_id": "apr_1",
                "expires_at": datetime(2025, 1, 1, tzinfo=UTC).isoformat(),
            }
        ),
        AwaitApproval,
    )

    verdict_adapter = TypeAdapter(GuardVerdict)
    assert isinstance(verdict_adapter.validate_python({"type": "allow"}), Allow)
    assert isinstance(
        verdict_adapter.validate_python(
            {"type": "block", "rule_id": "R1", "reason": "no", "next": "stop"}
        ),
        Block,
    )
    assert isinstance(
        verdict_adapter.validate_python({"type": "need_evidence", "rule_id": "R1", "calls": []}),
        NeedEvidence,
    )

    history_adapter = TypeAdapter(HistoryItem)
    assert isinstance(
        history_adapter.validate_python({"type": "user", "text": "hi"}), UserMessageItem
    )
    assert isinstance(
        history_adapter.validate_python({"type": "feedback", "text": "note"}), FeedbackItem
    )
    assert isinstance(
        history_adapter.validate_python(
            {"type": "assistant", "tool_calls": [{"call_id": "c", "name": "n"}]}
        ),
        AssistantMessageItem,
    )

    outcome_adapter = TypeAdapter(ApprovalPending | ApprovalDecided | ApprovalShadowed)
    assert isinstance(
        outcome_adapter.validate_python({"type": "pending", "approval_id": "apr_1"}),
        ApprovalPending,
    )
    assert isinstance(
        outcome_adapter.validate_python(
            {"type": "decided", "approval_id": "apr_1", "status": "approved"}
        ),
        ApprovalDecided,
    )
    assert isinstance(
        outcome_adapter.validate_python(
            {"type": "shadowed", "approval_id": "apr_1", "would_require": True}
        ),
        ApprovalShadowed,
    )


def test_defaults_of_contract_models() -> None:
    """FR-R11: defaults of the contract models match Appendix C."""
    assert ToolReturned(call_id="c", content="x").is_error is False
    assert RawToolCall(call_id="c", name="n").arguments == "{}"
    assert AssistantMessageItem().content is None
    assert AssistantMessageItem().thought is None
    assert AssistantMessageItem().tool_calls == []
    assert ToolResultItem(call_id="c", tool="t", content="x").is_error is False
    assert FactStoreData().facts == {}
    assert ConfirmationState().status == "none"
    assert ConfirmationState().last_message is None
    assert Counters() == Counters(llm_calls=0, env_errors=0, blocks_by_action={}, fallbacks=0)
    assert Usage().cost_usd == 0.0
    proposal = ToolCallProposal(call_id="c", tool="t", arguments={})
    assert proposal.thought is None
    assert Respond(message="hi", usage=Usage()).end_session is False
    reply = LLMReply()
    assert reply.content is None
    assert reply.tool_calls == []
    assert reply.usage == Usage()
    assert reply.finish_reason is None
    assert reply.retries == 0
    request = LLMRequest(
        model="m", system_prompt="s", messages=[], tools=[], session_id="s1", step=1
    )
    assert request.tool_choice == "required"
    assert request.args == {}
    approval = ApprovalRequest(
        approval_id="apr_1",
        session_id="s1",
        step=1,
        tool="t",
        arguments={},
        action_hash="h",
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        expires_at=datetime(2025, 1, 1, 0, 15, tzinfo=UTC),
    )
    assert approval.amount_usd is None
    assert approval.risk_reason == ""
    assert approval.guard_results == []
    assert approval.facts_used == {}
    assert approval.thought is None
    assert approval.last_customer_message is None
    assert Phase.RUNNING.value == "running"


def test_port_stubs_are_pass_through() -> None:
    """FR-R1: the Phase 1 port defaults never block anything and record trace events."""
    state = AgentState(
        session_id="s1",
        domain="mock",
        history=[],
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )
    proposal = ToolCallProposal(call_id="c", tool="t", arguments={})
    assert AllowAllGuard().evaluate(proposal, state) == Allow()
    assert AllowAllOutputGuard().evaluate("hello", state) == Allow()
    assert NoApprovalPolicy().required(proposal, state) is False
    assert SystemClock().now().tzinfo is UTC
    trace = NullTrace()
    event = NullTrace()
    assert trace.events == []
    from careagent.core.models import TraceEvent

    trace.emit(TraceEvent(type="x"))
    assert event.events == []
    assert [e.type for e in trace.events] == ["x"]
    assert trace.events[0].payload == {}
    assert trace.events[0].span_id == "a1"
    assert trace.events[0].parent_span_id == "a0"
