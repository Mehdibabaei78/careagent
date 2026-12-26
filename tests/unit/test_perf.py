"""Performance and isolation checks for the core step machine.

Covers NFR-5 and NFR-6.
"""

from __future__ import annotations

import math
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from careagent.core.machine import ReActMachine
from careagent.core.models import (
    AgentState,
    ApprovalRequest,
    CallTool,
    ConfirmationState,
    Counters,
    CustomerSaid,
    FactStoreData,
    LLMReply,
    LLMRequest,
    RawToolCall,
    ToolKind,
    ToolSpec,
    Usage,
)
from careagent.core.ports import (
    AllowAllGuard,
    AllowAllOutputGuard,
    NoApprovalPolicy,
    NullTrace,
    SystemClock,
)
from careagent.core.prompts import PromptSet
from careagent.trace.reader import read_records
from careagent.trace.writer import TraceRecorder

UPDATE_SPEC = ToolSpec(
    name="update_user",
    description="Update a user profile.",
    parameters={
        "type": "object",
        "properties": {"user_id": {"type": "string"}, "name": {"type": "string"}},
        "required": ["user_id", "name"],
        "additionalProperties": False,
    },
    kind=ToolKind.WRITE,
)
PROMPTS = PromptSet(policy="P", tools=[UPDATE_SPEC])


class _NullApprovals:
    def request(self, req: ApprovalRequest) -> Any:
        raise RuntimeError(f"unexpected approval request {req.approval_id}")

    def consume(self, approval_id: str, action_hash_value: str) -> None:
        del approval_id, action_hash_value


class InstantLLM:
    """LLM port with zero model latency for measuring core overhead only."""

    def complete(self, request: LLMRequest) -> LLMReply:
        del request
        return LLMReply(
            tool_calls=[
                RawToolCall(
                    call_id="upd",
                    name="update_user",
                    arguments='{"thought": "Rename.", "user_id": "u1", "name": "Ada"}',
                )
            ]
        )


class RecordingTrace(NullTrace):
    """Thread-safe trace sink that records events for comparison."""

    def __init__(self) -> None:
        self.events: list[tuple[int, str, dict[str, Any]]] = []
        self._lock = threading.Lock()

    def emit(self, event: Any) -> None:
        with self._lock:
            self.events.append((event.step, event.type, dict(event.payload)))


def _state(session_id: str) -> AgentState:
    return AgentState(
        session_id=session_id,
        domain="mock",
        history=[],
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )


def _machine(trace: Any) -> ReActMachine:
    return ReActMachine(
        prompts=PROMPTS,
        llm=InstantLLM(),
        guard=AllowAllGuard(),
        output_guard=AllowAllOutputGuard(),
        approvals=_NullApprovals(),
        approval_policy=NoApprovalPolicy(),
        trace=trace,
        clock=SystemClock(),
        model="test-model",
    )


def _run_once(session_id: str, trace: Any | None = None) -> tuple[str, int]:
    sink = trace if trace is not None else NullTrace()
    machine = _machine(sink)
    state = _state(session_id)
    result = machine.step(state, CustomerSaid(text="Rename me to Ada"))
    assert isinstance(result, CallTool)
    return result.tool, len(state.history)


def test_core_step_overhead_p95_under_50ms() -> None:
    """NFR-5: core overhead without LLM time has p95 < 50 ms per step."""
    for _ in range(10):
        _run_once("warmup")
    timings: list[float] = []
    for index in range(200):
        start = time.perf_counter()
        _run_once(f"s{index}")
        timings.append(time.perf_counter() - start)
    timings.sort()
    p95 = timings[min(len(timings) - 1, math.ceil(0.95 * len(timings)) - 1)]
    assert p95 < 0.05, f"p95 step overhead {p95 * 1000:.2f} ms"


def test_parallel_sessions_match_sequential_results() -> None:
    """NFR-6: 8 parallel sessions give the same results as 8 sequential ones."""
    sequential_traces: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
    sequential_results: dict[str, tuple[str, int]] = {}
    for index in range(8):
        session_id = f"seq-{index}"
        trace = RecordingTrace()
        sequential_results[session_id] = _run_once(session_id, trace)
        sequential_traces[session_id] = trace.events

    parallel_results: dict[str, tuple[str, int]] = {}
    parallel_traces: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def worker(index: int) -> None:
        session_id = f"seq-{index}"
        trace = RecordingTrace()
        barrier.wait()
        result = _run_once(session_id, trace)
        with lock:
            parallel_results[session_id] = result
            parallel_traces[session_id] = trace.events

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert parallel_results == sequential_results
    assert parallel_traces == sequential_traces
    for events in parallel_traces.values():
        assert any(event[1] == "action.emitted" for event in events)


def test_parallel_sessions_share_trace_recorder_without_mixing() -> None:
    """NFR-6: one shared recorder keeps 8 parallel sessions separate and identical."""
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        shared_recorder = TraceRecorder(runs_dir=root, run_id="parallel", redact_pii=False)
        results: dict[str, tuple[str, int]] = {}
        lock = threading.Lock()
        barrier = threading.Barrier(8)

        def worker(index: int) -> None:
            session_id = f"s-{index}"
            writer = shared_recorder.for_session(session_id)
            machine = _machine(writer)
            state = _state(session_id)
            barrier.wait()
            result = machine.step(state, CustomerSaid(text="Rename me to Ada"))
            assert isinstance(result, CallTool)
            with lock:
                results[session_id] = (result.tool, len(state.history))

        threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        shared_recorder.close()
        assert len(results) == 8
        assert all(tool == "update_user" and count > 0 for tool, count in results.values())
        assert len(set(results.values())) == 1
        paths = sorted((root / "parallel" / "traces").glob("*.jsonl"))
        assert len(paths) == 8
        for path in paths:
            records = read_records(path)
            assert records
            assert {record.session_id for record in records} == {path.stem}
            assert any(record.type == "action.emitted" for record in records)
