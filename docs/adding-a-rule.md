# Adding a guardrail rule

Guardrail rules are deterministic checks that run on a proposed tool call before
emission. They live in `src/careagent/guard/rules/<domain>.py` for airline,
retail and telecom. Common pipeline rules (limits, schema, grounding, identity,
confirmation) live in `guard/engine.py` and `guard/rules/base.py`.

## 1. Write the failing test first

Add tests to `tests/unit/test_guard_rules.py` (or a new test file) and name the
requirement IDs in the docstring. Cover at least:

- one `Allow` case,
- one `Block` case with `rule_id`, `reason` and `next`,
- one `NeedEvidence` case when the rule needs facts that are missing or stale,
- boundaries (for example exactly 24 h, exactly 2 GB).

Use the existing helpers in that file for building a `RuleContext`, a `FactStore`
and a `GuardEngine(domain=..., rules=[...])`. Run the focused tests:

```text
pytest -o addopts="" tests/unit/test_guard_rules.py -q
```

## 2. Add the check and register the rule

In `src/careagent/guard/rules/<domain>.py` write a `check_*` function that takes a
`RuleContext` and returns a `GuardVerdict`:

```python
from careagent.core.models import GuardVerdict
from careagent.guard.rules.base import RuleContext, allow, block, ev, need


def check_example_limit(ctx: RuleContext) -> GuardVerdict:
    reservation_id = ctx.arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return allow()
    res = ctx.facts.reservation(reservation_id)
    if res is None:
        return need(ev("get_reservation_details", reservation_id=reservation_id))
    if res.get("status") == "cancelled":
        return block(
            reason="the reservation is already cancelled",
            next_step="Explain that no cancellation is needed.",
        )
    return allow()
```

Register it in the domain's rule list with a stable ID, the affected tools and a
default mode:

```python
RuleSpec(
    "AIR-EXAMPLE-LIMIT",
    ("cancel_reservation",),
    "domain",
    "enforce",
    check_example_limit,
)
```

- `tools=None` means every write tool; otherwise list only the tools the rule
  applies to.
- `category` is `"identity"`, `"domain"` or `"confirmation"`.
- `default_mode` is `"enforce"` (block), `"monitor"` (trace only) or `"off"`.
- Rules run in list order; the first non-Allow verdict wins.
- If the rule raises, the engine blocks writes, allows reads and traces
  `guardrail.error`.
- Add the evidence tool as a read tool in `config/domains/<domain>.yaml` if it is
  new, and teach `guard/facts.py` how to store its result (facts are cached and
  invalidated per user when a write touches that user).

## 3. Configure the mode per domain

Override the default without code changes in `config/domains/<domain>.yaml`:

```yaml
rules:
  AIR-EXAMPLE-LIMIT: monitor
```

Allowed values are `enforce`, `monitor`, `off` (boolean `true`/`false` are
normalised). Unknown rule IDs and unknown YAML keys are errors at start-up.

## 4. Check gold writes and recorded runs

A new rule must never block a gold (reference) write, and replay counts must
stay consistent with Appendix B.2:

```text
careagent bench gold-check --domain airline
careagent bench replay --domain airline
```

`gold-check` reports 0 blocked gold writes; `replay` matches the per-rule counts
within ±2. If a rule blocks a gold write, tighten its conditions or switch its
default mode to `monitor` and record the decision in `PROGRESS.md`.

## 5. Run the full gate

```text
ruff check .
ruff format --check .
mypy --strict src
pytest -o addopts="" -q --cov=careagent --cov-branch --cov-report=term-missing
python scripts/check_traceability.py --phase 6
```

Every requirement ID in `SPEC_AND_PLAN.md` must appear in at least one test
docstring; `check_traceability.py` enforces this. Keep branch coverage on
`core`, `guard` and `hitl` at or above 90% and overall at or above 80%.
