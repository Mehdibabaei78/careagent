"""Read trace files and join tau-bench results to their traces (FR-O5, T2.3).

The reader is environment-agnostic: it never imports tau2. Results files are
plain JSON, and assistant messages carry raw_data.careagent = {session_id,
step}, which is the join key to the trace event at that step.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from careagent.trace.events import TraceRecord


def parse_record(data: Mapping[str, Any] | str) -> TraceRecord:
    """Validate one decoded trace line or JSON string into a TraceRecord."""
    if isinstance(data, str):
        data = json.loads(data)
    return TraceRecord.model_validate(data)


def iter_records(path: str | Path) -> Iterator[TraceRecord]:
    """Yield records from a trace file in order, failing on a corrupt line."""
    trace_path = Path(path)
    with trace_path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield parse_record(stripped)
            except Exception as exc:
                msg = f"{trace_path}: line {number} is not a valid trace record: {exc}"
                raise ValueError(msg) from exc


def read_records(path: str | Path) -> list[TraceRecord]:
    """Return all records of a trace file."""
    return list(iter_records(path))


def _trace_files(runs_dir: Path, run: str | None) -> list[Path]:
    if run is not None:
        return sorted((runs_dir / run / "traces").glob("*.jsonl"))
    return sorted(runs_dir.glob("*/traces/*.jsonl"))


@dataclass(frozen=True)
class SessionSummary:
    """One row of `careagent trace list`."""

    run_id: str
    session_id: str
    path: Path
    events: int
    steps: int
    last_ts: str
    prompt_version: str | None
    model: str | None


def summarize_session(path: str | Path) -> SessionSummary:
    """Read one trace file and summarize it."""
    records = read_records(path)
    started = next((r for r in records if r.type == "session.started"), None)
    prompt_version = None
    model = None
    if started is not None:
        raw_version = started.payload.get("prompt_version")
        if isinstance(raw_version, str):
            prompt_version = raw_version
        raw_model = started.payload.get("model")
        if isinstance(raw_model, str):
            model = raw_model
    if not records:
        raise ValueError(f"{path}: trace file is empty")
    last = records[-1]
    return SessionSummary(
        run_id=last.run_id,
        session_id=last.session_id,
        path=Path(path),
        events=len(records),
        steps=max(record.step for record in records),
        last_ts=last.ts,
        prompt_version=prompt_version,
        model=model,
    )


def list_sessions(runs_dir: str | Path = "runs", *, run: str | None = None) -> list[SessionSummary]:
    """Summarize every trace file under runs_dir, optionally for one run."""
    root = Path(runs_dir)
    summaries = [summarize_session(path) for path in _trace_files(root, run)]
    summaries.sort(key=lambda item: (item.run_id, item.session_id))
    return summaries


def find_session_file(session_id: str, runs_dir: str | Path = "runs") -> Path:
    """Find the trace file for a session id under runs_dir."""
    root = Path(runs_dir)
    for path in _trace_files(root, None):
        try:
            with path.open("r", encoding="utf-8") as handle:
                first = handle.readline().strip()
            if not first:
                continue
            record = parse_record(first)
        except Exception:
            continue
        if record.session_id == session_id:
            return path
    raise FileNotFoundError(f"no trace file found for session {session_id!r} under {root}")


def resolve_trace_target(target: str, runs_dir: str | Path = "runs") -> Path:
    """Resolve a CLI target: an existing file path or a session id."""
    candidate = Path(target)
    if candidate.is_file():
        return candidate
    return find_session_file(target, runs_dir)


@dataclass(frozen=True)
class StepUsage:
    """Aggregated model usage and cost for one step."""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float | None = 0.0


def usage_for_step(records: Sequence[TraceRecord], step: int) -> StepUsage:
    """Sum every llm.completed event of one step (FR-O3, FR-O4)."""
    llm_calls = 0
    input_tokens = 0
    output_tokens = 0
    cached_tokens = 0
    cost: float | None = 0.0
    for record in records:
        if record.type != "llm.completed" or record.step != step:
            continue
        llm_calls += 1
        payload = record.payload
        input_tokens += _as_int(payload.get("input_tokens"))
        output_tokens += _as_int(payload.get("output_tokens"))
        cached_tokens += _as_int(payload.get("cached_tokens"))
        raw_cost = payload.get("cost_usd")
        if raw_cost is None or not isinstance(raw_cost, (int, float)) or isinstance(raw_cost, bool):
            cost = None
        elif cost is not None:
            cost += float(raw_cost)
    return StepUsage(
        llm_calls=llm_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        cost_usd=cost,
    )


def _as_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def index_sessions(runs_dir: str | Path = "runs") -> dict[str, Path]:
    """Map each session id under runs_dir to its trace file."""
    root = Path(runs_dir)
    index: dict[str, Path] = {}
    for path in _trace_files(root, None):
        try:
            with path.open("r", encoding="utf-8") as handle:
                first = handle.readline().strip()
            if not first:
                continue
            record = parse_record(first)
        except Exception:
            continue
        index.setdefault(record.session_id, path)
    return index


@dataclass(frozen=True)
class ResultJoin:
    """One assistant message from results.json joined to its trace step."""

    simulation_index: int
    simulation_id: str | None
    task_id: str
    trial: int
    message_index: int
    session_id: str
    step: int
    trace_path: Path | None
    emitted_type: str | None
    emitted_tool: str | None
    trace_usage: StepUsage | None
    reported_usage: dict[str, int] | None
    reported_cost: float | None


def _load_results(results: str | Path | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(results, Mapping):
        return results
    path = Path(results)
    if path.is_dir():
        path = path / "results.json"
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{path}: results file must contain a JSON object")
    return loaded


def join_results(
    results: str | Path | Mapping[str, Any],
    *,
    runs_dir: str | Path = "runs",
) -> list[ResultJoin]:
    """Join raw_data.careagent of every assistant message to its trace step.

    Messages without raw_data.careagent are skipped (user and tool messages
    carry none). A missing trace file does not fail the join: the join entry
    keeps trace_path=None so callers can report unlinked messages.
    """
    data = _load_results(results)
    simulations = data.get("simulations")
    if not isinstance(simulations, list):
        return []
    index = index_sessions(runs_dir)
    joined: list[ResultJoin] = []
    for sim_index, simulation in enumerate(simulations):
        if not isinstance(simulation, Mapping):
            continue
        task_id = str(simulation.get("task_id", ""))
        raw_trial = simulation.get("trial")
        trial = raw_trial if isinstance(raw_trial, int) and not isinstance(raw_trial, bool) else 0
        raw_id = simulation.get("id")
        simulation_id = str(raw_id) if raw_id is not None else None
        messages = simulation.get("messages")
        if not isinstance(messages, list):
            continue
        for msg_index, message in enumerate(messages):
            if not isinstance(message, Mapping) or message.get("role") != "assistant":
                continue
            raw_data = message.get("raw_data")
            if not isinstance(raw_data, Mapping):
                continue
            marker = raw_data.get("careagent")
            if not isinstance(marker, Mapping):
                continue
            session_id = marker.get("session_id")
            step = marker.get("step")
            if not isinstance(session_id, str):
                continue
            if not isinstance(step, int) or isinstance(step, bool):
                continue
            trace_path = index.get(session_id)
            emitted_type: str | None = None
            emitted_tool: str | None = None
            trace_usage: StepUsage | None = None
            if trace_path is not None:
                try:
                    records = read_records(trace_path)
                except (OSError, ValueError):
                    records = []
                trace_usage = usage_for_step(records, step)
                for record in records:
                    if record.step != step:
                        continue
                    if record.type == "action.emitted":
                        emitted_type = record.type
                        tool = record.payload.get("tool")
                        emitted_tool = tool if isinstance(tool, str) else None
                    elif record.type == "message.emitted":
                        emitted_type = record.type
                        emitted_tool = "respond_to_user"
            reported_usage: dict[str, int] | None = None
            raw_usage = message.get("usage")
            if isinstance(raw_usage, Mapping):
                reported_usage = {str(key): _as_int(value) for key, value in raw_usage.items()}
            joined.append(
                ResultJoin(
                    simulation_index=sim_index,
                    simulation_id=simulation_id,
                    task_id=task_id,
                    trial=trial,
                    message_index=msg_index,
                    session_id=session_id,
                    step=step,
                    trace_path=trace_path,
                    emitted_type=emitted_type,
                    emitted_tool=emitted_tool,
                    trace_usage=trace_usage,
                    reported_usage=reported_usage,
                    reported_cost=_as_float(message.get("cost")),
                )
            )
    return joined
