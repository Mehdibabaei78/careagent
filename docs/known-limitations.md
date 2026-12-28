# Known limitations

These are the limits of the current code and the work that still needs a live
model or explicit user approval.

## Live benchmark run is pending (live smoke tests done)

- A bounded live smoke package ran on 2026-12-28 under explicit approval with
  a $1 cap (estimated spend about $0.034): `careagent llm check` passed all
  three probes against `cf.gpt-oss-120b`, and live console chats ran in all
  four domains. Known live weaknesses found: airline transferred to a human
  instead of plainly refusing an ineligible cancellation; telecom initially
  leaked serialized thought JSON and `<|...|>` channel tokens to the customer
  (both now blocked by the output guard, FR-G9); a duplicated console
  submission produced a provider invalid-JSON history error, and console
  sessions have no submit locking yet. All automated tests still use
  `FakeLLM` and offline τ-bench environments.
- Definition of done item 3 in `SPEC_AND_PLAN.md` is not yet evidenced: with a
  live model on the `test` split and at least 3 trials, `full` must have a policy
  violation rate no higher than `baseline`, and its `pass^1` must not be
  significantly lower (the 95% interval of the paired difference includes or
  exceeds 0). Run `careagent bench run --domain ... --variant ... --split test
  --trials 3 --yes` with a configured `llm.model` and publish the real numbers.
- The failure analysis of at least 20 failed runs (Gate 5) depends on real
  benchmark results and is therefore pending with them.

## Custom model providers

- Any OpenAI-compatible endpoint that serves `POST <base_url>/chat/completions`
  is supported. Model fallback is done by CareAgent on the client side; the
  provider's own routing, if any, is used as configured on the provider. A provider that only offers the OpenAI Responses API (and no
  chat completions endpoint) is not supported yet.
- `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` configure the agent's model
  client. `LLM_MODEL` accepts a comma-separated list, and
  `LLM_FALLBACK_MODELS` adds fallback models. The client tries each model in
  order and gives each one the normal retry limit, so a fallback chain can
  make more than four provider calls. A separate request model (for example a
  benchmark judge override) uses only that model. In a benchmark run,
  τ-bench's user simulator and NL-assertion judge still use their own provider
  environment variables (for example `OPENAI_API_KEY`) and do not use this
  fallback chain, so point those at the same provider when needed; this path
  has not been tested against a live endpoint.

## Cost estimate and run cap

- The estimate uses the Appendix F per-domain token means. Simulator and judge
  costs come on top of the agent estimate, and the run-level cap
  (`limits.usd_per_run`, enforced by `BudgetedLLM`) covers agent calls only.
- Provider prompt caching changes the real price, so the estimate prints a range
  from no caching to full caching.

## HITL expiry and storage

- Expiry is checked when the store is accessed (`decide`, `expire_overdue`, CLI
  and console pages). There is no background timer thread, so an approval page
  left open shows expiry when it is next refreshed or polled.
- Approval state and audit live in local SQLite (`runs/approvals.sqlite3`) and
  handoff packets in `runs/handoffs`; there is no remote database or multi-host
  coordination.
- Edited arguments are re-checked by the guard; a refused edit leaves the request
  pending.

## Console

- The console is a local single-process server. Chat sessions are kept in memory,
  so a server restart drops active chats (approvals, traces and reports persist
  under `runs/`).
- Authentication is a single shared token (`CAREAGENT_CONSOLE_TOKEN`) required
  only for `--allow-remote`; there are no user accounts or roles.
- The console uses normal forms and small inline scripts plus vendored HTMX; it
  has no live streaming of trace events (refresh or filter to reload).

## Guardrails and replay

- `guard.semantic_check` is optional and off by default; it needs an LLM call.
- Confirmation judging uses deterministic patterns first and an LLM judge only
  when needed; airline and retail enforce it, telecom only monitors `refuel_data`.
- PII redaction is regex-based (`trace.redact_pii`, default on). Benchmark runs
  set `redact_pii=false` because τ-bench data is synthetic.
- `trace replay` refuses redacted traces because it replays recorded arguments
  and observations.
- Guardrails block only machine-checkable rules from Appendix B; a passing
  benchmark score still does not prove safe behaviour, which is why reports show
  the policy violation rate separately from reward.

## Platforms

- Python 3.12 only; τ-bench declares 3.13 support but fails there. The CLI
  restarts itself with `PYTHONUTF8=1` when UTF-8 mode is off.
- CI runs on Windows and Linux; local development here was on Windows.
