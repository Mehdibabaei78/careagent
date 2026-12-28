# Progress

## Current phase

**Phases 0–6 are complete for the offline scope, and a bounded live smoke
package ran on 2026-12-28.** All offline gates pass. With explicit approval
and a $1 cap, `cf.gpt-oss-120b` passed `llm check` and was exercised in
all four domains (estimated spend about $0.034); the paid benchmark run
(Definition of done item 3) is still pending separate cost approval. There
are no open spec issues.

## Checklist

### Phase 0

- [x] T0.1 `scripts/bootstrap.py` (Appendix A.1), `uv` project, tool config, `.gitignore`
      (`vendor/`, `runs/`, `.env`, `data/`), `.env.example`, `PROGRESS.md`, CI workflow for
      Windows and Linux.
- [x] T0.2 `cli.py` skeleton with all command groups and exit codes; later-phase commands
      exited with code 1 while their phase was not built.
- [x] T0.3 UTF-8 re-exec in the CLI entry point; `doctor` checks Python, UTF-8, τ-bench commit,
      data dir, config, which keys exist (never their values).
- [x] T0.4 `config.py`: Pydantic settings; precedence CLI > env > YAML > defaults;
      `extra="forbid"`.
- [x] T0.5 `tests/contract/test_tau2_facts.py`: facts 1–17 and 19 (18, 20 and the retail half of
      8 cannot be checked offline on 3.12).
- [x] T0.6 `scripts/check_traceability.py`; Phase 0 IDs covered: FR-I1, NFR-7, NFR-8, FR-B1.

### Phase 1

- [x] T1.1 `core/errors.py`, `core/models.py` with frozen models and usage accounting (FR-R11).
- [x] T1.2 `core/ports.py` (`LLMPort`, `ToolPort`, `ApprovalPort`, `TracePort`, ...) (NFR-2).
- [x] T1.3 `core/history.py` conversation history with projection to provider messages (FR-R8).
- [x] T1.4 `core/prompts.py` system prompt and policy; `react.mode: single_call | two_call` (FR-R2, FR-R10).
- [x] T1.5 `core/machine.py` ReAct state machine: tool calls, validation errors fed back, retries,
      iteration limit, transfer, confirmation state, counters (FR-R1, FR-R3–R7, FR-R9, FR-R14).
- [x] T1.6 `adapters/llm_litellm.py` LiteLLM client with retries, timeouts and error mapping
      (FR-R13); `adapters/llm_fake.py` for offline tests.
- [x] T1.7 `adapters/tau2/adapter.py` and `adapters/tau2/runner.py`: `CareAgentTau2Agent`,
      env/tool translation, scripted customer, `run_text`/`load_results` (FR-R12).
- [x] T1.8 Offline e2e runs: `tests/e2e/test_mock_offline.py` (reward 1.0) and
      `tests/e2e/test_airline_offline.py` (airline task 1, reward 1.0) (FR-B1).
- [x] T1.9 `careagent llm check` (FR-I3) and `careagent chat --domain D [--as-task ID]`
      (FR-I2, including telecom `/tools` + `/do`). Tests use `FakeLLM` and no API key, so no
      live (paid) call was made in this phase.

### Phase 2

- [x] T2.1 `trace/events.py` and `trace/writer.py`: append-only JSONL, one file per session
      under `runs/<run_id>/traces/`, safe filenames, flush per event (FR-O1, FR-O2, NFR-6).
- [x] T2.2 Writer failure handling: a write error increments a counter, warns once and never
      crashes the session (FR-O9).
- [x] T2.3 Usage and cost aggregation per step; unknown cost is `null` and never `0`; two
      internal LLM calls behind one emitted message sum usage and cost; emitted messages carry
      `raw_data.careagent` with `session_id` and `step` (FR-O3, FR-O4, FR-O5).
- [x] T2.4 `trace/redact.py`: email, phone, date of birth, address and card digits redacted
      when `trace.redact_pii` is true (default); API keys always redacted (FR-O6).
- [x] T2.5 `trace/reader.py`, `trace/render.py`, golden files and `careagent trace
      list/show/stats` (FR-O7); blocked calls are marked in `show`.
- [x] T2.6 `trace/replay.py` and `careagent trace replay <file>`: re-runs the core with the
      recorded replies and observations, fails on the first difference, requires an unredacted
      trace (FR-O8).
- [x] T2.7 `trace/otel.py` (`careagent[otel]` extra): `invoke_agent careagent`,
      `chat {model}` and `execute_tool {tool}` spans; export failures are counted, not
      raised; message content only with an explicit flag (FR-O10).
- [x] Prompt version `system-prompt-d1-v1` recorded in every trace and report (SPEC D.1).
- [x] Tests: `tests/unit/test_trace_{events,writer,redact,reader,render,replay,otel}.py`,
      golden snapshots under `tests/golden/`; all offline, no API key or network.

### Phase 3

- [x] T3.1 `guard/confirm.py` / `guard/confirmation.py`, `guard/grounding.py`,
      `guard/limits.py`, `guard/semantic.py`, `guard/output.py` (FR-G3, FR-G5, FR-G7–G11, FR-G16).
- [x] T3.2 `guard/facts.py`: FactStore rebuilt deterministically from history; invalidation after
      writes and telecom customer messages (FR-G3, FR-G5).
- [x] T3.3 `guard/engine.py`: pipeline limits → schema → grounding → identity → domain rules →
      confirmation → semantic check; rule modes, first non-Allow wins, evidence cap 12, rule
      exceptions block writes / allow reads as `guardrail.error` (FR-G1, FR-G4, FR-G6, FR-G12, FR-G13).
- [x] T3.4 `guard/rules/{airline,retail,telecom}.py` and `base.py`: every row of Appendix B.1
      (FR-G6, FR-G14).
- [x] T3.5 `guard/output.py`: assistant output guard (FR-G12).
- [x] T3.6 `wiring.py` and config: build guard/output guard from `AppConfig`; rule overrides
      `enforce|monitor|off` in domain YAML (FR-G6).
- [x] T3.7 `adapters/tau2/policy_replay.py`, `bench gold-check`, `bench replay`, and the
      guard e2e test (FR-G14, FR-G15, FR-B5).

### Phase 4

- [x] T4.1 `hitl/impact.py`: per-tool amount estimator from facts and arguments (FR-H1).
- [x] T4.2 `hitl/risk.py`: `never | always | over_threshold` policy from domain YAML;
      unknown amount counts as over threshold, undeclared write tools count as `always`
      (FR-H1).
- [x] T4.3 `hitl/store.py`: SQLite approvals, sessions and append-only audit with triggers;
      state machine `pending → approved|rejected|edited|expired`, `approved|edited → consumed`;
      `BEGIN IMMEDIATE` transactions, audit in same transaction (FR-H5, FR-H8, FR-H9).
- [x] T4.4 `hitl/gateway.py`: `prompt`, `queue`, `shadow`, `deny` modes; consume bound to the
      action hash at emission; edited arguments re-run the guard; refused edits stay pending
      (FR-H2, FR-H4, FR-H5, FR-H6, FR-H7).
- [x] T4.5 `hitl/handoff.py`: handoff packets with identity, open/finished requests, executed
      writes, blocked attempts and trace link (FR-H11).
- [x] T4.6 CLI `approvals list/show/decide`, inline chat prompt, console queue wiring
      (FR-H2, FR-H3, FR-H6).
- [x] T4.7 `tests/unit/test_hitl.py` (FR-H1–H12) including restart, racing reviewers, audit
      triggers, edit refusal, expiry, handoff packet, shadow equality and CLI tests.

### Phase 5

- [x] T5.1 `bench/variants.py`: `baseline`, `react`, `react_guard`, `full`; `official` and
      `dev` profiles; dev NL-assertion judge override through the τ-bench constant
      (FR-B2, FR-B3, FR-B9).
- [x] T5.2 `bench/budget.py`: Appendix F token means, price range (no caching / full caching),
      confirmation gate and run-level agent cost cap (`BudgetedLLM`) (FR-B8).
- [x] T5.3 `bench/metrics.py`: pass^k matching τ-bench, violation rate, blocks/approvals per
      100, mean calls/tokens/cost/latency, paired task bootstrap with fixed seed, infrastructure
      errors excluded from scoring (FR-B4, FR-B5).
- [x] T5.4 `bench/report.py`: Markdown and self-contained escaped HTML reports; stamps sidecar;
      infrastructure errors listed separately; variant marked INVALID above 2% infra errors
      (FR-B4, FR-B6, FR-B7).
- [x] T5.5 CLI `bench run` (estimate printed; needs `--yes` or interactive confirmation) and
      `bench report` (single file or directory), `tests/unit/test_bench.py` and golden
      `tests/golden/bench_report.md`.
- [x] Live benchmark run is **pending** user approval and API keys (see Known limitations).

### Phase 6

- [x] T6.1 `console/app.py` and templates: Chat, Approvals (live countdown, approve/edit/reject),
      Traces (timeline, filters), Reports; HTTP tests and FakeLLM approval flow end to end.
- [x] T6.2 Security: bind `127.0.0.1` by default, `--allow-remote` requires
      `CAREAGENT_CONSOLE_TOKEN`, CSRF token gives 403 when missing or wrong, Jinja2 autoescape
      makes `<script>` in traces inert, vendored `htmx.min.js` (no CDN).
- [x] T6.3 Full chat: `--as-task`, telecom `/tools` and `/do` (existing integration tests).
- [x] T6.4 Performance and isolation checks: p95 core step overhead < 50 ms, 8 parallel
      sessions equal 8 sequential sessions (`tests/unit/test_perf.py`).
- [x] T6.5 README, `docs/adding-a-rule.md`, `docs/architecture.md`,
      `docs/known-limitations.md`, sample trace and report under `docs/samples/`.
- [x] Console really served on `127.0.0.1:8765` and checked with HTTP requests: `/chat`,
      `/approvals`, `/traces`, `/reports` return 200; `/static/htmx.min.js` returns 200;
      a POST without CSRF returns 403; `/` redirects (303) to `/chat`.
- [x] Edge-branch tests `tests/unit/test_guard_edges.py` and `tests/unit/test_hitl_edges.py`
      added to meet the 90% branch thresholds on `guard` and `hitl`.

### Later phases

- [x] Phase 3 — Guardrails
- [x] Phase 4 — Human-in-the-loop approval
- [x] Phase 5 — Benchmark (offline build and tests; live smoke done 2026-12-28, full live run pending)
- [x] Phase 6 — Console, docs, hardening

## Final gate output (Phases 3–6)

Environment: Python 3.12.7 venv (`.venv/Scripts/python.exe`, `PYTHONUTF8=1`), repo root on
Windows; every `*_API_KEY` removed for the test run; no live model or paid call made.

```text
ruff check .                                    -> All checks passed! (exit 0)
ruff format --check .                           -> 101 files already formatted (exit 0)
mypy --strict src                               -> Success: no issues found in 56 source files (exit 0)
pytest -o addopts="" -q                        -> 525 passed, 2 warnings in 164.15s (exit 0)  # NFR-2 < 3 min
pytest -o addopts="" -q --cov=careagent --cov-branch --cov-report=term-missing
                                               -> 525 passed, 2 warnings in 203.66s (exit 0)
   TOTAL                                       -> 90% (NFR-3 >= 80% overall)
   core (branch)                               -> 94% (NFR-3 >= 90%)
   guard (branch)                              -> 95% (NFR-3 >= 90%)
   hitl (branch)                               -> 98% (NFR-3 >= 90%)
check_traceability.py --phase 6                -> Traceability OK for phase 6: 67 requirement IDs covered. (exit 0)
careagent bench gold-check                     -> Gold check: 278 tasks, 328 gold write actions; 0 blocked gold writes (exit 0)
careagent bench replay --domain airline        -> Replayed 800 recorded airline runs from 4 files: 431 passed, 369 failed; ANY RULE 180 failed / 6 passed; per-rule counts match Appendix B.2 within +/-2 (exit 0)
console serve 127.0.0.1:8765 (real HTTP):
   GET /             -> 303 redirect to /chat
   GET /chat         -> 200 text/html; charset=utf-8 (title: Chat - CareAgent console)
   GET /approvals    -> 200 text/html; charset=utf-8 (title: Approvals - CareAgent console)
   GET /traces       -> 200 text/html; charset=utf-8
   GET /reports      -> 200 text/html; charset=utf-8
   GET /static/htmx.min.js -> 200 application/javascript
   POST /chat/start without CSRF token -> 403
No live LLM call or paid benchmark run was made.
```

## Previous gate outputs (Phases 0–2)

Recorded when those phases were committed; all remain green under the final gate above.

```text
Phase 0: ruff check OK; ruff format --check 13 files; mypy 3 files; pytest 120 passed;
         traceability --phase 0 OK (4 IDs); doctor exit 0; second bootstrap run no-op.
Phase 1: ruff/mypy clean (19 files); pytest 312 passed; traceability --phase 1 OK (21 IDs);
         e2e 4 passed; mock and airline offline reward 1.0.
Phase 2: ruff/mypy clean (27 files); pytest 430 passed in 35.06s; e2e 4 passed;
         traceability --phase 2 OK (29 IDs); offline airline run reward 1.0, trace show and
         trace replay OK.
```

## Definition of done (SPEC 2.11)

1. **All seven phase gates pass on a clean clone with the README steps only.** Offline gate
   commands pass in this working tree (see Final gate output); CI runs the same commands on
   Windows and Linux. A fresh-clone run needs `uv sync` and `bootstrap.py` with network access
   to fetch τ-bench; not repeated in this session.
2. **`gold-check` 0 blocked gold writes; `replay` matches Appendix B.2 within ±2.** Verified:
   gold-check reports 278 tasks / 328 gold writes / 0 blocked; replay output is recorded in the
   Final gate output above and matches Appendix B.2 within ±2.
3. **Live model on `test` split with ≥3 trials: violation rate of `full` ≤ `baseline` and
   pass^1 not significantly lower.** **Pending.** A bounded live smoke package ran
   2026-12-28 (see Decisions), but the benchmark itself needs separate explicit
   cost approval and has not run.
4. **Supervisor can approve, edit, reject and let expire a request in the console, and all
   four outcomes are visible in audit and trace.** Covered offline by console HTTP tests
   (approve/reject/edit/expired, audit actor `console`/`system`) and HITL trace tests; the
   console approval flow is tested end to end with `FakeLLM`. No live model run was made.
5. **README covers install, first chat, a benchmark run, how to add a rule, and known
   limitations.** Covered in `README.md` with links to `docs/adding-a-rule.md`,
   `docs/architecture.md`, `docs/known-limitations.md` and `docs/samples/`.

## Spec issues

None. The Definition of done item 3 benchmark analysis is not implemented
because it requires separate explicit cost approval (SPEC Part 1 rule 6);
the bounded live smoke package of 2026-12-28 ran under a $1 cap.

## Decisions with reasons

- **τ-bench pin.** `vendor/tau2-bench` is checked out at tag `v2.0.0`, commit
  `989d3285ae669e49503324bdb9981bf14fccedeb`, installed editable through
  `[tool.uv.sources]`. `uv.lock` is committed so CI can run `uv sync --frozen`.
- **`kind: transfer` vs τ-bench `ToolType`.** In all four domains τ-bench reports
  `env.tools.tool_type("transfer_to_human_agents") == ToolType.GENERIC`. Our domain YAML
  declares `kind: transfer` because the core contract distinguishes transfer tools (they end
  the session with a handoff). Contract test fact 15 therefore accepts the
  `TRANSFER` ↔ `GENERIC` pairing; behaviour is driven by our config, not by τ-bench's enum.
  Tools present in τ-bench but not declared in a domain YAML are treated as `write`
  (fail-safe: guarded and approval-eligible).
- **Windows re-exec.** `os.execve` does not exist on Windows, so `_ensure_utf8` spawns
  `[sys.executable, "-m", "careagent.cli", ...]` with `PYTHONUTF8=1` via `subprocess.run`
  and exits with the child's return code; POSIX uses `os.execve`. Both branches are tested.
- **Rule modes from YAML.** `DomainConfig` normalises rule overrides before validation:
  boolean `false` → `off`, `true` → `enforce`. This keeps short YAML (`AIR-CANCEL-ELIGIBLE: true`)
  equivalent to the explicit modes `enforce`/`monitor`/`off`.
- **Config error detail.** Validation errors append the offending input value
  (` (got 'triple_call')`) so enum failures name both the key, the bad value and all allowed
  values.
- **Dependencies.** Everything in `pyproject.toml` comes from Appendix E (`pydantic`,
  `pydantic-settings`, `pyyaml`, `typer`, `rich`, `tau2`, `fastapi`, `uvicorn`, `jinja2`,
  `python-multipart`; `otel` extra; dev group). HTMX 2.0.4 is a vendored static file in
  `src/careagent/console/static/htmx.min.js`, not a Python dependency.
- **τ-bench typing override.** τ-bench ships no `py.typed` marker, so mypy treats its classes as
  `Any`; `[[tool.mypy.overrides]] module = "careagent.adapters.tau2.*"` sets
  `disallow_subclassing_any = false`. The relaxation is confined to the adapter package.
- **`llm check` synthetic-history probe.** The third probe sends a history with an assistant
  tool call and its tool result; the model passes when it replies with non-empty text or a tool
  call. A blank reply counts as unsupported because it does not prove the history was
  accepted. Each failed probe names the config fix (`llm.model` / `llm.tool_choice: auto`).
- **Chat turn bound.** `Tau2ChatSession.send` runs agent tool calls against the env until the
  agent replies in text, with a `MAX_TOOL_ROUNDS` safety cap. In practice the ReAct iteration
  limit (`limits.internal_iterations`) stops a looping model first and the adapter answers with
  a graceful text fallback; the chat cap remains as a second guard.
- **Chat test module names.** `tests/unit/test_chat.py` tests the env-agnostic loop and
  `tests/integration/test_tau2_chat.py` tests the τ-bench session, because test directories have
  no `__init__.py` and duplicate basenames collide during collection.
- **Trace write-error counting.** `JsonlTraceWriter` owns its own counter; `TraceRecorder`
  counts a failed session write through the `on_error` callback once and returns only
  `_recorder_errors`, so a failure is never double-counted. The writer still accepts a public
  `on_error` hook for callers that want their own callback.
- **Redaction ranges and keys.** Phone numbers match 10–15 digits, card numbers 13–19 digits;
  a 20-digit reference stays untouched, while a 12-digit value is treated as a phone number.
  Mapping keys are coerced with `str()` before redaction so non-string keys cannot break the
  payload walk; secret-named keys are replaced wholesale, and PII-named keys only when
  `pii=True`.
- **Replay needs an unredacted trace.** Replay feeds recorded observations and arguments back
  into the core, so it refuses traces marked `redacted=True` and explains why (FR-O8).
  Benchmark runs therefore use `redact_pii=False`, which is safe on synthetic τ-bench data.
- **OpenTelemetry stays isolated.** OTel imports are lazy inside `trace/otel.py` only; the
  rest of `core/guard/hitl/trace` never import the OTel SDK, so the base install works
  without the `otel` extra and reports an actionable error if asked to trace without it.
- **Traceability for adapter requirements.** FR-O4 and FR-O5 are implemented in the τ-bench
  adapter, so their traceability docstrings live on the existing adapter tests
  (`test_two_call_mode_sums_usage_and_keeps_prompt_identical` and
  `test_generate_next_message_text_carries_correlation_and_usage`) rather than in a new file.
- **Guard pipeline order.** Limits → schema → grounding → identity → domain rules →
  confirmation → optional semantic check. The first non-Allow verdict wins; a rule needing
  missing or stale facts returns `NeedEvidence` with read calls issued once per pending action
  and capped at 12. Confirmation is deterministic pattern matching with an optional LLM judge;
  the semantic check is off by default and never blocks on provider errors.
- **Guard rule default modes.** All Appendix B rules are `enforce` except telecom
  `GEN-CONFIRM`, which only monitors `refuel_data`, matching the telecom policy not asking
  for confirmation. Domain YAML can override each rule to `enforce`, `monitor` or `off`.
- **HITL consume at emission.** An approved/edited request is consumed when the action is
  actually emitted, bound to the action hash. Rejected argument hashes are stored in
  `state.facts.facts["__rejected_actions__"]` so the same action cannot be retried after
  rejection; the guard reports `APPROVAL-REJECTED`. Edited arguments are re-validated by the
  guard; a refused edit leaves the request pending.
- **HITL storage and expiry.** Approvals live in SQLite under `runs/approvals.sqlite3`; audit
  is append-only through triggers and written in the same transaction as the decision. Expiry
  is evaluated inside `decide` and `expire_overdue` (called by CLI/console pages), not by a
  background timer. Gateway modes: `shadow` returns `ApprovalShadowed` without storing, `deny`
  stores and auto-rejects as actor `policy`, `queue` stores pending, `prompt` loops a prompter.
- **Benchmark profile semantics.** `official` ignores user/judge overrides and keeps τ-bench
  defaults; `dev` applies the user simulator and NL-assertion judge override through
  `apply_nl_assertion_override` and marks the report `official=false`. Bench runs use
  `auto_resume=True` and `redact_pii=False`.
- **Benchmark costs.** The printed estimate comes from Appendix F token means; simulator and
  judge costs are explicitly on top. `BudgetedLLM` enforces `limits.usd_per_run` for agent
  calls only. A variant is `INVALID` when more than 2% of its conversations end in
  `infrastructure_error`; those runs are listed separately and excluded from scoring.
- **Console security.** Server binds `127.0.0.1`; any other host requires `--allow-remote`
  and `CAREAGENT_CONSOLE_TOKEN` (checked on every request via header, cookie or query token).
  CSRF uses a cookie token compared to the form field; missing or wrong token returns 403.
  Jinja2 autoescape escapes all dynamic text (traces can contain untrusted customer text).
  Chat sessions are in-memory in the single server process; approvals/traces/reports persist
  under `runs/`.
- **Provider settings and model fallback.** `.env` settings (`LLM_BASE_URL`,
  `LLM_API_KEY`, `LLM_MODEL`, `LLM_FALLBACK_MODELS`) and the console Chat form configure
  any OpenAI-compatible provider; the form saves to `.env` and applies to the next chat
  without a restart. `LLM_MODEL` accepts a comma-separated fallback list and
  `LLM_FALLBACK_MODELS` adds more. The client tries models in order, gives each the
  normal retry budget, and never shows keys in the UI, logs, traces or config dumps.
- **Console offline demo model.** Setting the console model to `fake` (FR-I4) runs the
  chat against a scripted `FakeLLM` with no provider, network or API key: airline
  task 1 replays the guard e2e script (lookup, reservation, blocked ineligible
  `cancel_reservation`, polite refusal) so Chat, guard, approvals wiring and traces
  can be exercised offline. Each other domain replays its own scripted scenario:
  retail authenticates Noah Brown and is blocked cancelling another customer's
  order (`RET-OWNERSHIP`), telecom identifies John Smith and is blocked refuelling
  5 GB (`TEL-REFUEL-MAX`), and mock creates a task successfully; other tasks get
  plain scripted replies. Covered by
  `test_console_chat_fake_model_runs_offline_demo` and
  `test_console_chat_fake_model_domain_scenarios`. Added 2026-12-27 after the
  configured provider returned `llm_unavailable` in a live console test.
- **Coverage edge tests.** `tests/unit/test_guard_edges.py` and
  `tests/unit/test_hitl_edges.py` cover malformed facts, limit boundaries, rule branches,
  impact-estimator branches, risk policy modes, handoff edge inputs, approval state
  transitions and views to satisfy NFR-3 branch thresholds.
- **Redaction fixed point.** A Hypothesis counterexample on 2026-12-27 showed that
  redacting a DOB beside a phone candidate could expose the phone number only on a
  second pass. PII redaction now repeats to a fixed point (bounded at ten passes),
  covered by `test_redaction_is_idempotent_when_dob_shortens_phone_candidate` (FR-O6).
- **Live smoke package (2026-12-28).** Under explicit approval with a $1 cap:
  `nvidia_nim.gpt-oss-120b` via AvalAI returned provider error 410 Gone (no tool
  executed, no fabricated reply), so the model was switched to
  `cf.gpt-oss-120b`. `careagent llm check` passed all three probes (3 calls,
  501 input / 113 output tokens). Airline task 1: read reservation `Q69X3R`,
  did not cancel it, but transferred to a human after reading its 2024 dates as
  already flown relative to 2026 — safe outcome, weak task behaviour, recorded
  as such. Retail: refused to cancel another customer's order
  (`find_user_id_by_email`, `get_order_details`, no write). Mock: created
  `task_2` after one redundant confirmation turn. Telecom exposed two real
  output-format failures: serialized `{"thought": ...}` JSON and Harmony
  `<|start|>...<|channel|>` tokens reached the customer. Each was reproduced
  first as a failing case in
  `test_output_guard_blocks_empty_markup_and_ungrounded_ids` (FR-G9), then
  `guard/output.py` was extended to block serialized thought objects and
  `<|...|>` control tokens; the final telecom retest answered plainly that at
  most 2 GB can be added per request. A duplicated console submission also
  produced a provider invalid-JSON history error; console sessions have no
  submit locking yet. Package totals: 89,318 input / 3,596 output tokens,
  estimated about $0.034 at the provider's listed rates (trace cost stays
  `null` because the model price is unknown to CareAgent). Offline gate rerun
  the same day: doctor, ruff check/format (101 files), mypy --strict (56
  files), traceability (67 IDs), gold-check (278 tasks, 328 writes, 0
  blocked) and airline replay (800 runs, 431 passed / 369 failed, ANY RULE
  180 failed / 6 passed) all exit 0. This package does not satisfy Definition
  of done item 3.
