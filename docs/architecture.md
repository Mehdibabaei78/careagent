# Architecture

CareAgent keeps the agent loop in plain Python so every layer is visible,
testable and replacable. Dependencies point inward through small ports in
`core/ports.py`; `tau2` is imported only inside `adapters/tau2`, and
`core/guard/hitl/trace` never import `tau2`, `litellm`, `fastapi` or `typer`.

```mermaid
flowchart TD
    UI[CLI Typer] --> CHAT[chat loop / core.machine]
    WEB[Console FastAPI + Jinja2 + HTMX] --> CORE
    BENCH[bench run tau2 run_domain] --> ADAPTER[adapters.tau2.CareAgentTau2Agent]
    ADAPTER --> CORE

    subgraph CORE[core: ReAct step machine]
        M[machine.step / resume] --> H[history + prompts]
        M --> P[ports]
    end

    P --> LLM[LLMPort: LiteLLM / FakeLLM]
    P --> TOOL[ToolPort: tau2 env or test env]
    P --> GUARD[GuardPort: guard.engine]
    P --> APPROVAL[ApprovalPort: hitl.gateway]
    P --> TRACE[TracePort: trace.writer]
    P --> STATE[StateStorePort / HandoffPort]

    GUARD --> RULES[domain rules + grounding + limits + confirmation]
    GUARD --> FACTS[guard.facts FactStore]
    APPROVAL --> STORE[(hitl.store SQLite approvals + audit)]
    APPROVAL --> RISK[hitl.risk RiskPolicy + impact estimator]
    TRACE --> JSONL[(runs/run_id/traces/session.jsonl)]
    STATE --> STORE
    HANDOFF[hitl.handoff] --> FILES[(runs/handoffs)]
    JSONL --> READER[trace.reader / render / replay]
    READER --> WEB
    RESULTS[(bench results.json + stamps.json)] --> REPORT[bench.report]
    REPORT --> WEB
```

## Layer map

| Layer | Package | Role |
|---|---|---|
| Core | `careagent.core` | Frozen data models, ports, prompts, history, ReAct state machine, action hashing, argument validation |
| Tracing | `careagent.trace` | Append-only JSONL writer, redaction, reader, text renderer, replay, optional OTel |
| Guardrails | `careagent.guard` | Fact store from tool results, limits/schema/grounding/identity checks, domain rules (Appendix B), confirmation check, optional semantic check, output guard |
| Human-in-the-loop | `careagent.hitl` | Impact estimator, risk policy, SQLite approval store (sessions, approvals, append-only audit), gateway modes, handoff packets, text views |
| Adapters | `careagent.adapters` | τ-bench agent/env/tool translation, runner helpers, offline chat session, policy replay; LiteLLM client; scripted `FakeLLM` |
| Benchmark | `careagent.bench` | Variants, official/dev profiles, cost estimate, run budget, metrics (pass^k, bootstrap), Markdown/HTML reports |
| Console | `careagent.console` | FastAPI + Jinja2 pages (Chat, Approvals, Traces, Reports), CSRF, token, escaping, vendored HTMX |
| Wiring / CLI | `careagent.wiring`, `careagent.cli` | Build guard/output guard/risk policy from config; commands and exit codes 0/1/2 |

## One step

1. The machine records the observation (customer text or tool result) in history and
   builds the provider request from the prompt set and the configured `react.mode`.
2. The LLM port returns a reply. Usage and cost are summed per step; unknown cost is
   `null`, never `0`.
3. A proposed tool call is validated, then passed to the guard. The first non-Allow
   verdict wins. Rules that miss facts return a `NeedEvidence` verdict with read
   calls (each issued once per pending action and capped at 12).
4. If the approval policy says the action is high risk, the gateway pauses the
   session and stores an approval request (with amount, risk reason and facts used).
   `queue` mode saves the paused state; `prompt` asks inline; `shadow` records that
   approval would be needed and continues; `deny` rejects automatically.
5. The approval is consumed at emission, tied to the exact action hash. Rejected
   argument hashes stay blocked for the session.
6. The tool call or message is emitted and traced; the next observation follows.
7. Limits (`internal_iterations`, `llm_calls_per_session`, `minutes_per_session`,
   `usd_per_session`, `env_errors_before_transfer`) stop or transfer the session
   with a `limit.reached` event. Transfers create a handoff packet.

## Isolation and failure handling

- No mutable module-level state: every recorder, writer, store, machine and console
  app owns its state, so parallel sessions match sequential ones (NFR-6).
- Trace writes never crash a session: errors increment a counter and warn once.
- Approval transitions run in `BEGIN IMMEDIATE` transactions; racing reviewers
  produce exactly one decision; audit UPDATE/DELETE are blocked by triggers.
- Console binds to `127.0.0.1` by default; remote needs `--allow-remote` plus
  `CAREAGENT_CONSOLE_TOKEN`; state-changing requests require CSRF; Jinja2
  autoescape protects traces with untrusted customer text.
