# CareAgent

CareAgent is an autonomous multi-step customer-service agent for the τ-bench 2.0
domains (`mock`, `airline`, `retail`, `telecom`). It has four visible layers:

1. A plain-Python ReAct step machine (`careagent.core`).
2. Observability: one JSONL trace per session, replayable (`careagent.trace`).
3. Guardrails that judge every proposed tool call before emission (`careagent.guard`).
4. Human-in-the-loop approval for risky writes (`careagent.hitl`).

A local web console (`careagent.console`) shows Chat, Approvals, Traces and Reports.
Everything runs offline with a scripted or fake model; live model use requires
API keys and is never started automatically.

## Set up

Requires Python 3.12, `uv` and `git`.

```text
uv run --no-project --python 3.12 scripts/bootstrap.py
uv sync
uv run careagent doctor
```

`bootstrap.py` clones τ-bench 2.0 (tag `v2.0.0`, pinned commit) into
`vendor/tau2-bench`. Add `--with-replay-data` to fetch the recorded airline
runs used by `careagent bench replay`.

`careagent doctor` prints one line per check (Python version, UTF-8 mode,
τ-bench commit, data directory, configuration, which API keys exist — never
their values).

## Use any OpenAI-compatible provider

Copy `.env.example` to `.env` and set the provider's base URL, API key and
model name:

```text
LLM_BASE_URL=https://api.example.com/v1
LLM_API_KEY=sk-your-key
LLM_MODEL=provider-model-name
```

The base URL must include `/v1` when the provider expects it. You can also
fill the **Provider settings** form on the console Chat page: it saves these
three values to `.env` and applies them to the next chat you start, without
manual editing or a restart. The CLI loads `.env` at startup; real environment
variables win over `.env` values. These
names also work: `CAREAGENT_LLM__BASE_URL`, `CAREAGENT_LLM__API_KEY`,
`CAREAGENT_LLM__MODEL`, and the fallback names `OPENAI_BASE_URL` and
`OPENAI_API_KEY`. You can also set `llm.base_url`, `llm.api_key` and
`llm.model` in `config/default.yaml`, but keys belong in `.env` and are never
written to logs, traces, reports or config hashes. Restart the CLI or console
after a change.

To fall back across several models, list them in order. The agent tries the
first model and, if it fails, moves to the next one; each model keeps the
normal retry limit (`llm.max_attempts`, four by default):

```text
LLM_MODEL=local-fast,local-strong
LLM_FALLBACK_MODELS=local-small
```

A comma-separated `LLM_MODEL` also works on its own, and the console form
accepts the same comma-separated list. `LLM_FALLBACK_MODELS` or
`llm.fallback_models` adds fallbacks after the primary model.

The provider must expose an OpenAI-compatible chat completions endpoint
(`POST <base_url>/chat/completions`). Native LiteLLM providers still work with
their own environment variables, for example `ANTHROPIC_API_KEY` and a
provider-prefixed model name such as `anthropic/claude-sonnet-4-5`.

Check the connection without spending much:

```text
careagent doctor
careagent llm check
```

## First chat

Chat needs a configured model (see the previous section):

```text
careagent chat --domain airline --as-task 1
```

`--as-task` loads that task's initial state and shows the scenario as a cue card.
Type customer messages at the `>` prompt. Commands:

- `/tools` lists the customer's device tools (telecom and mock).
- `/do NAME key=value` runs one customer tool.
- `/help` shows the command list and `/quit` leaves the chat.

With a live model, `careagent llm check --model <name>` verifies tool calling and
`tool_choice` with a few cents of calls and prints the setting that fixes any gap.

## Console

```text
careagent serve --host 127.0.0.1 --port 8765
```

On Windows you can also double-click `scripts/start-console.cmd`.
Open `http://127.0.0.1:8765/`. The console has four server-rendered pages:

- **Chat**: start a chat by domain and optional task id, send messages, run `/tools` and `/do`.
- **Approvals**: pending requests with a live countdown and approve, reject and edit actions.
- **Traces**: session list with run, session and event-type filters, plus an escaped event timeline.
- **Reports**: benchmark runs with validity status and the self-contained HTML report.

Security: the server binds to `127.0.0.1` only. Any other host needs
`--allow-remote` and `CAREAGENT_CONSOLE_TOKEN` set; requests then need
`X-Console-Token`, a `token` query parameter or the token cookie. Every
state-changing request needs a CSRF token (a missing or wrong token gives 403).
All dynamic text is HTML-escaped. HTMX is vendored locally in
`src/careagent/console/static/htmx.min.js`; there is no CDN and no Node build.

## Benchmark run

Benchmarks call live models, so they cost money and need `--yes` or interactive
confirmation after the printed estimate:

```text
careagent bench run --domain airline --variant full --split train --trials 1
careagent bench run --domain airline --variant full --split train --trials 1 --yes
careagent bench report --results runs/<run-id>/results.json
```

- Domains: `airline`, `retail`, `telecom`, `mock`. Splits: `train` for development,
  `test` for final numbers once per release, `base` optional.
- Variants: `baseline` (τ-bench `llm_agent`), `react`, `react_guard`, `full`.
- Profiles: `dev` (default; may override the user simulator and NL-assertion judge)
  and `official` (ignores overrides and keeps τ-bench defaults).
- `bench run` prints tasks × trials, estimated tokens, a cost range (no caching /
  full caching) and the run-level cap, and says that simulator and judge costs come
  on top. `--yes` confirms; without it the run is cancelled unless you confirm at
  the prompt. The run-level cap (`limits.usd_per_run`) stops further agent calls.
- Reports mark a variant `INVALID` when more than 2% of conversations end in
  `infrastructure_error`, list those runs separately and stamp the τ-bench commit,
  git commit, config hash, all models, seed, trials, split, guard/HITL modes and
  the official/dev profile flag.
- `careagent bench gold-check` reports 0 blocked gold writes. `careagent bench
  replay --domain airline` recomputes policy violations from the recorded airline
  runs and checks the Appendix B.2 counts within ±2.

**Live smoke tests were run on 2026-12-28; live benchmark results are still
pending.** With explicit approval and a $1 cap, `cf.gpt-oss-120b` passed
`careagent llm check` (tool calling, required `tool_choice`, synthetic tool
history) and was exercised in all four domains: airline read reservation
`Q69X3R` and did not cancel it but transferred to a human instead of plainly
refusing; retail refused to cancel another customer's order; telecom refused a
5 GB refuel above the 2 GB limit after output-guard fixes for serialized
thought JSON and `<|...|>` channel tokens; mock created a task. Estimated
spend for the package was about $0.034. These smoke tests do not replace the
benchmark: run the commands above with a configured live model and `>= 3`
trials on the `test` split to get the real numbers (Definition of done item 3
in `SPEC_AND_PLAN.md`).

## Approvals CLI

```text
careagent approvals list [--all]
careagent approvals show <approval-id>
careagent approvals decide <approval-id> --decision approve|reject|edit [--reason TEXT] [--arguments JSON]
```

Approvals are stored in SQLite (`runs/approvals.sqlite3`). The audit table is
append-only via triggers, each decision writes its audit row in the same
transaction, an edited request runs the guard again, and a request expires after
`hitl.timeout_seconds`.

## Configuration

Configuration lives in `config/default.yaml` and `config/domains/<domain>.yaml`.
Precedence: CLI overrides > environment (`CAREAGENT_` prefix, `__` between
sections) > YAML > defaults. Unknown keys are errors. Provider settings can
come from `.env` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), the process
environment, or YAML (`llm.base_url`, `llm.api_key`, `llm.model`). Keep keys
in `.env` or the environment; `.env` is git-ignored, and keys are never logged
or traced.

## Add a rule

See [`docs/adding-a-rule.md`](docs/adding-a-rule.md). Short version: write the
rule test first, add the check and `RuleSpec` in the domain's
`src/careagent/guard/rules/<domain>.py`, register it in the domain list, use
`rules: {RULE-ID: monitor}` in the domain YAML to change its mode, then run
`gold-check`, `replay` and the full gate.

## Architecture, limitations and samples

- [`docs/architecture.md`](docs/architecture.md): layer diagram and step flow.
- [`docs/known-limitations.md`](docs/known-limitations.md): what is not done or
  needs a live run.
- [`docs/samples/sample_trace.jsonl`](docs/samples/sample_trace.jsonl): an
  unredacted offline trace from a fake-model airline run.
- [`docs/samples/sample_report.md`](docs/samples/sample_report.md) and
  [`docs/samples/sample_report.html`](docs/samples/sample_report.html): sample
  report output from the benchmark fixture.

## Tests

```text
ruff check .
ruff format --check .
mypy --strict src
pytest -q
python scripts/check_traceability.py --phase 6
pytest -o addopts="" --cov=careagent --cov-branch --cov-report=term-missing
```

The offline suite needs no API key and no network. Coverage thresholds are ≥ 90%
branch coverage on `core`, `guard` and `hitl`, and ≥ 80% overall.

## Status

Phases 0–6 of `SPEC_AND_PLAN.md` are implemented. See `PROGRESS.md` for the
current state, gate outputs, decisions and the checklist for the Definition of
done. Live model and benchmark runs are documented as pending because they need
API keys and explicit approval.
