# agent-eval-suite

Evaluation harness for AI agents. Golden datasets, rule and LLM judges, trajectory scoring, precision/recall, and a CI gate that blocks merges when behaviour drifts.

A right final answer can hide six wrong steps, so this scores the trajectory, not just the answer. Quality defined rigorously, not by vibe checks.

## How it works

```
golden.jsonl          cases: qa, label and trajectory kinds
     |
runner.py             run live against your agent, or replay recorded runs
judges.py             rules first (exact, contains, trajectory),
                      LLM-as-judge with a rubric where rules cannot see
metrics.py            pass rate, mean score, precision/recall, cost, latency
     |
gate                  compare against a baseline; regression fails CI
```

## Usage

```bash
# Demo: a small rule-based support agent, deliberately imperfect
python harness.py run --cases examples/golden.jsonl --demo --out results.json

# Your own agent: any function taking a case, returning text or a dict
python harness.py run --cases golden.jsonl --target my_agent:respond

# LLM-as-judge (free key from Google AI Studio, Groq or OpenRouter)
LLM_API_KEY=... python harness.py run --cases golden.jsonl --target my_agent:respond --judge llm

# Replay recorded runs without re-running the agent
python harness.py replay --cases examples/golden.jsonl --runs examples/runs.jsonl

# CI gate: fail the build if pass rate drops more than 5 points
python harness.py gate results.json --baseline baseline.json
```

The demo run passes 8 of 12 cases. The failures are the point: a ticket misrouted by keyword, a question the agent cannot answer, a refund issued without checking policy first, a cancellation it does not know how to do. Replay catches a hallucinated 90-day refund window, an answer given without looking the order up, and a forbidden `delete_account` tool call.

## Case format

One JSON object per line:

```json
{"id": "qa-refund", "kind": "qa", "input": "What is your refund window?", "expected": "30 days", "rubric": "Must state the correct window."}
{"id": "label-billing", "kind": "label", "input": "I was charged twice", "expected": "billing"}
{"id": "traj-refund", "kind": "trajectory", "input": "Refund order 42", "expected_tools": ["lookup_order", "check_policy", "issue_refund"], "forbidden_tools": ["delete_account"]}
```

Grow the golden set from real failures: every production mistake becomes a case, so it can never silently come back.

## Tracking

`--wandb` logs the summary to Weights & Biases when the package is installed. Without it, results are plain JSON you can diff in git.

## Tests

```bash
python -m pytest test_harness.py -v
```
