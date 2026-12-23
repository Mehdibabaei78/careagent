# CareAgent

CareAgent is an autonomous multi-step customer-service agent for the τ-bench 2.0
domains (`mock`, `airline`, `retail`, `telecom`). It has four visible layers:

1. A plain-Python ReAct step machine (`careagent.core`).
2. Observability: one JSONL trace per session, replayable (`careagent.trace`).
3. Guardrails that judge every proposed tool call before emission (`careagent.guard`).
4. Human-in-the-loop approval for risky writes (`careagent.hitl`).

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

## Commands

```text
careagent doctor
careagent llm check
careagent chat --domain D [--as-task ID]
careagent bench {run,gold-check,replay,report}
careagent trace {list,show,stats,replay}
careagent approvals {list,show,decide}
careagent serve
```

Configuration lives in `config/default.yaml` and `config/domains/<domain>.yaml`.
Precedence: CLI overrides > environment (`CAREAGENT_` prefix, `__` between
sections) > YAML > defaults. Unknown keys are errors.

## Tests

```text
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src
uv run pytest -q
uv run python scripts/check_traceability.py --phase 0
```

The offline suite needs no API key and no network.

## Status

Phases 0–6 of `SPEC_AND_PLAN.md` are built in order; see `PROGRESS.md` for the
current state, gate outputs and decisions.
