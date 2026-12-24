"""τ-bench 2.0 adapter: domain binding, ReAct bridge, benchmark runner."""

from careagent.adapters.tau2.adapter import (
    CareAgentTau2Agent,
    Tau2AgentState,
    make_agent_factory,
    tool_spec_from_tau2,
)
from careagent.adapters.tau2.chat import (
    Tau2ChatSession,
    build_chat_session,
    get_task,
)
from careagent.adapters.tau2.runner import (
    load_results,
    make_scripted_user,
    register_agent,
    register_scripted_user,
    run_text,
    text_run_config,
    unique_agent_name,
    unique_user_name,
)

__all__ = [
    "CareAgentTau2Agent",
    "Tau2AgentState",
    "Tau2ChatSession",
    "build_chat_session",
    "get_task",
    "load_results",
    "make_agent_factory",
    "make_scripted_user",
    "register_agent",
    "register_scripted_user",
    "run_text",
    "text_run_config",
    "tool_spec_from_tau2",
    "unique_agent_name",
    "unique_user_name",
]
