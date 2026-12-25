# Progress

## Current phase

**Phase 2 — Observability: complete.** Next: Phase 3 — Guardrails.

## Checklist

### Phase 0

- [x] T0.1 `scripts/bootstrap.py` (Appendix A.1), `uv` project, tool config, `.gitignore`
      (`vendor/`, `runs/`, `.env`, `data/`), `.env.example`, `PROGRESS.md`, CI workflow for
      Windows and Linux.
- [x] T0.2 `cli.py` skeleton with all command groups and exit codes; later-phase commands exit
      with code 1 and name their phase.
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

### Later phases

- [x] Phase 2 — Observability
- [ ] Phase 3 — Guardrails
- [ ] Phase 4 — Human-in-the-loop approval
- [ ] Phase 5 — Benchmark
- [ ] Phase 6 — Console, docs, hardening

## Last gate output (Phase 0)

Environment: Python 3.12 (uv), `uv run` from the repo root, Windows.

```text
uv run ruff check .                                  -> All checks passed! (exit 0)
uv run ruff format --check .                         -> 13 files already formatted (exit 0)
uv run mypy --strict src                             -> Success: no issues found in 3 source files (exit 0)
uv run pytest -q                                     -> 120 passed (exit 0)
uv run python scripts/check_traceability.py --phase 0 -> Traceability OK for phase 0: 4 requirement IDs covered. (exit 0)
uv run careagent doctor                              -> exit 0
  OK   python                      3.12
  OK   utf8                        enabled
  OK   tau2_commit                 989d3285ae66
  OK   tau2_data                   vendor\tau2-bench\data\tau2
  OK   config                      default.yaml and 4 domain files
  WARN api_keys.OPENAI_API_KEY     not set
  WARN api_keys.ANTHROPIC_API_KEY  not set
uv run --no-project --python 3.12 scripts/bootstrap.py (second run) -> no-op, exit 0
```

The scripted offline mock run through `run_domain` with every `*_API_KEY` removed is covered by
`tests/e2e/test_mock_offline.py` (reward `1.0`).

## Last gate output (Phase 1)

Environment: Python 3.12 (uv), `uv run` from the repo root, Windows; every `*_API_KEY` removed.

```text
uv run ruff check .                                  -> All checks passed! (exit 0)
uv run ruff format --check .                         -> 41 files already formatted (exit 0)
uv run mypy --strict src                             -> Success: no issues found in 19 source files (exit 0)
uv run pytest -q                                     -> 312 passed (exit 0)
uv run python scripts/check_traceability.py --phase 1 -> Traceability OK for phase 1: 21 requirement IDs covered. (exit 0)
uv run pytest -q tests/e2e                           -> 4 passed (exit 0)
```

Gate 1's two offline e2e runs pass: mock `create_task_1` and airline task `1` both reach reward
`1.0` with every `*_API_KEY` removed. No live LLM or benchmark call was made in this phase.

## Last gate output (Phase 2)

Environment: Python 3.12 (uv), `uv run` from the repo root, Windows; every `*_API_KEY`
removed; `uv sync --frozen --extra otel` installed for the OTel tests.

```text
uv run ruff check .                                   -> All checks passed! (exit 0)
uv run ruff format --check .                          -> 56 files already formatted (exit 0)
uv run mypy --strict src                              -> Success: no issues found in 27 source files (exit 0)
uv run pytest -o addopts="" -q                        -> 430 passed, 1 warning in 35.06s (exit 0)
uv run pytest -o addopts="" -q tests/e2e              -> 4 passed, 1 warning in 10.44s (exit 0)
uv run python scripts/check_traceability.py --phase 2 -> Traceability OK for phase 2: 29 requirement IDs covered. (exit 0)
```

Gate 2 (offline airline e2e with `TraceRecorder(runs_dir="runs", redact_pii=False)`, no API
keys):

```text
run 20261225T203339Z-d09b19a9, session 55846ed4b7114810a5112d15508e95e7
reward 1.0, termination USER_STOP, 19 trace events
trace file: runs/20261225T203339Z-d09b19a9/traces/55846ed4b7114810a5112d15508e95e7.jsonl
uv run careagent trace show 55846ed4b7114810a5112d15508e95e7 -> readable timeline, exit 0
uv run careagent trace replay runs/20261225T203339Z-d09b19a9/traces/55846ed4b7114810a5112d15508e95e7.jsonl
  -> replay OK: session 55846ed4b7114810a5112d15508e95e7, 3 steps, 3 emitted actions matched (exit 0)
```

No live LLM or benchmark call was made in this phase.

## Spec issues

None.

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
  `python-multipart`; `otel` extra; dev group). No dependencies outside Appendix E.
- **τ-bench typing override.** τ-bench ships no `py.typed` marker, so mypy treats its classes as
  `Any`; `[[tool.mypy.overrides]] module = "careagent.adapters.tau2.*"` sets
  `disallow_subclassing_any = false`. The relaxation is confined to the adapter package.
- **`llm check` synthetic-history probe.** The third probe sends a history with an assistant
  tool call and its tool result; the model passes when it replies with non-empty text or a
  tool call. A blank reply counts as unsupported because it does not prove the history was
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
  rest of `core/guard/hitl/trace` never imports the OTel SDK, so the base install works
  without the `otel` extra and reports an actionable error if asked to trace without it.
- **Traceability for adapter requirements.** FR-O4 and FR-O5 are implemented in the τ-bench
  adapter, so their traceability docstrings live on the existing adapter tests
  (`test_two_call_mode_sums_usage_and_keeps_prompt_identical` and
  `test_generate_next_message_text_carries_correlation_and_usage`) rather than in a new file.

