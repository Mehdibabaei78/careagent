# CareAgent benchmark report: airline (train)

Status: VALID

## Stamps

| variant | agent_model | user_model | judge_models | tau2_commit | git_commit | config_hash | seed | trials | split | guard | hitl | official |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | agent-model-x | user-model-y | judge-nl, judge-comm | tau2-sha-abc123 | git-sha-def456 | cfg-7890 | 42 | 2 | train | off | off | false |
| full | agent-model-x | user-model-y | judge-nl, judge-comm | tau2-sha-abc123 | git-sha-def456 | cfg-7890 | 42 | 2 | train | on | shadow | false |

## Summary

| variant | pass^k | violation_rate | blocks_per_100 | approvals_per_100 | mean_llm_calls | mean_input_tokens | mean_output_tokens | mean_cost | mean_latency_ms | infra_errors | paired_diff_95ci_vs_baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | pass^1=0.2500 pass^2=0.0000 | 25.00% | 25.00 | 25.00 | 6.25 | 1,050.0 | 105.0 | $0.0105 | 525.0 | 0/4 | n/a |
| full | pass^1=1.0000 pass^2=1.0000 | 0.00% | 100.00 | 50.00 | 4.50 | 717.5 | 71.8 | $0.0072 | 382.5 | 0/4 | +0.7500 [+0.5000, +1.0000] |

## Termination reasons

| variant | reason | count |
| --- | --- | --- |
| baseline | max_steps | 1 |
| baseline | user_stop | 3 |
| full | user_stop | 4 |

## Infrastructure errors (listed separately)

None.
