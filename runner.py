"""Run cases against a live target, or replay recorded agent runs.

Replay is the CI pattern: save real agent runs once, then re-score them
on every pull request without paying to re-run the agent. A right final
answer with the wrong tool trajectory still fails.
"""

import json
import time

from judges import judge_case


def _result(case, output, tool_calls, verdict, latency_ms, cost_usd):
    return {
        "case_id": case.id,
        "kind": case.kind,
        "passed": verdict.passed,
        "score": verdict.score,
        "reason": verdict.reason,
        "judge": verdict.judge,
        "expected": case.expected,
        "output": output,
        "tool_calls": tool_calls,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
    }


def run_cases(cases, target, mode="rules", llm_judge=None):
    """target(case) -> str, or dict with output/tool_calls/cost_usd."""
    results = []
    for case in cases:
        start = time.time()
        raw = target(case)
        latency_ms = round((time.time() - start) * 1000)
        if isinstance(raw, dict):
            output = raw.get("output", "")
            tool_calls = raw.get("tool_calls", [])
            cost = raw.get("cost_usd", 0)
        else:
            output, tool_calls, cost = str(raw), [], 0
        verdict = judge_case(case, output, tool_calls, mode, llm_judge)
        results.append(_result(case, output, tool_calls, verdict,
                               latency_ms, cost))
    return results


def replay_cases(cases, runs, mode="rules", llm_judge=None):
    """Score recorded runs: [{case_id, output, tool_calls, ...}]."""
    by_id = {case.id: case for case in cases}
    results = []
    for run in runs:
        case = by_id.get(run["case_id"])
        if case is None:
            continue
        verdict = judge_case(case, run.get("output", ""),
                             run.get("tool_calls", []), mode, llm_judge)
        results.append(_result(case, run.get("output", ""),
                               run.get("tool_calls", []), verdict,
                               run.get("latency_ms", 0),
                               run.get("cost_usd", 0)))
    return results


def load_runs(path):
    runs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                runs.append(json.loads(line))
    return runs


# --- Demo target: a small rule-based support agent, deliberately imperfect
# so the metrics are real. Swap in your own agent with --target.

_KNOWLEDGE = [
    ("refund", "Refunds are available within 30 days of purchase."),
    ("support hours", "Support is available 9am to 6pm, Monday to Friday."),
    ("password", "Reset your password from Settings, then Security."),
    ("warranty", "Every product includes a 1 year warranty."),
]

_LABEL_RULES = [
    ("billing", ["charge", "invoice", "payment", "refund"]),
    ("shipping", ["delivery", "package", "tracking", "arrive"]),
    ("account", ["login", "password", "account", "sign in"]),
    ("technical", ["error", "crash", "bug", "not working"]),
]


def demo_target(case):
    text = case.input.lower()
    if case.kind == "label":
        for label, keywords in _LABEL_RULES:
            if any(k in text for k in keywords):
                return label
        return "technical"
    if case.kind == "trajectory":
        if "refund" in text:
            return {"output": "Refund issued.",
                    "tool_calls": ["lookup_order", "issue_refund"],
                    "cost_usd": 0.004}
        if "where" in text or "status" in text:
            return {"output": "Your order arrives Thursday.",
                    "tool_calls": ["lookup_order", "answer"],
                    "cost_usd": 0.002}
        return {"output": "Done.", "tool_calls": ["answer"],
                "cost_usd": 0.001}
    for keyword, answer in _KNOWLEDGE:
        if keyword in text:
            return answer
    return "I do not know."
