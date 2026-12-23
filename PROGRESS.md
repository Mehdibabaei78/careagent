# Progress

## Current phase

**Phase 0 — Foundation: complete.** Next: Phase 1 — ReAct loop.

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

### Later phases

- [ ] Phase 1 — ReAct loop
- [ ] Phase 2 — Observability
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
