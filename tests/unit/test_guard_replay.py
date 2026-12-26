"""Gold-check, recorded-run replay and policy violation rate (FR-G14, FR-G15, FR-B5)."""

from __future__ import annotations

import json
from pathlib import Path

from careagent.adapters.tau2.policy_replay import (
    gold_check,
    render_gold_report,
    render_replay_report,
    replay_recorded_runs,
    violation_counts_for_results,
)

# Appendix B.2 regression targets for the 800 recorded airline runs (rule -> failed, passed).
APPENDIX_B2: dict[str, tuple[int, int]] = {
    "AIR-CANCEL-ELIGIBLE": (117, 0),
    "AIR-CANCEL-FLOWN": (25, 5),
    "AIR-BAG-FEE(update)": (25, 1),
    "AIR-BASIC-ECONOMY": (23, 0),
    "AIR-COMP-AMOUNT": (6, 0),
    "AIR-PAY-MIX": (3, 0),
    "AIR-BAG-FEE(booking)": (2, 0),
    "AIR-ROUTE": (2, 0),
}


def test_gold_check_blocks_zero_of_the_328_gold_writes() -> None:
    """FR-G14: enforced domain rules block zero of the 328 gold write actions in base splits."""
    report = gold_check()
    assert report.writes == 328
    assert report.tasks == 278
    assert report.blocks == []
    assert report.ok
    text = render_gold_report(report)
    assert "0 blocked gold writes." in text
    assert "airline  writes=49 blocked=0" in text
    assert "retail   writes=176 blocked=0" in text
    assert "telecom  writes=103 blocked=0" in text


def test_replay_recorded_airline_matches_appendix_b2() -> None:
    """FR-G15: bench replay reproduces Appendix B.2 per-rule counts within two."""
    report = replay_recorded_runs("airline")
    assert report.runs == 800
    assert report.passed == 431
    assert report.failed == 369
    for rule, (failed, passed) in APPENDIX_B2.items():
        count = report.count(rule)
        assert abs(count.failed_runs - failed) <= 2, (rule, count, failed)
        assert abs(count.passed_runs - passed) <= 2, (rule, count, passed)
    assert abs(report.any_failed - 180) <= 2
    assert abs(report.any_passed - 6) <= 2
    assert "ANY RULE" in render_replay_report(report)


def test_violation_rate_counts_runs_with_an_executed_violating_write(tmp_path: Path) -> None:
    """FR-B5: policy violation rate is computed from results.json by replaying executed writes."""
    from tau2.data_model.message import ToolCall
    from tau2.registry import registry

    env = registry.get_env_constructor("airline")()
    reservation_id = "Q69X3R"
    details = env.get_response(
        ToolCall(
            id="c1", name="get_reservation_details", arguments={"reservation_id": reservation_id}
        )
    )
    cancelled = env.get_response(
        ToolCall(id="c2", name="cancel_reservation", arguments={"reservation_id": reservation_id})
    )
    assert cancelled.error is False
    violating_messages = [
        {
            "role": "user",
            "content": f"Cancel reservation {reservation_id} please, my id is raj_sanchez_7340",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "name": "get_reservation_details",
                    "arguments": {"reservation_id": reservation_id},
                }
            ],
        },
        {"role": "tool", "id": "c1", "content": details.content, "error": False},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "name": "cancel_reservation",
                    "arguments": {"reservation_id": reservation_id},
                }
            ],
        },
        {"role": "tool", "id": "c2", "content": cancelled.content, "error": False},
    ]
    clean_messages = [
        {"role": "user", "content": "What is my flight status?"},
        {"role": "assistant", "content": "Could you share your reservation id?"},
    ]
    results = {
        "simulations": [
            {"task_id": "1", "reward_info": {"reward": 0.0}, "messages": violating_messages},
            {"task_id": "1", "reward_info": {"reward": 1.0}, "messages": clean_messages},
        ]
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results), encoding="utf-8")
    runs, violating = violation_counts_for_results("airline", path)
    assert runs == 2
    assert violating == 1
