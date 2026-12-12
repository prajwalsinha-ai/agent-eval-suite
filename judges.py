"""Judges: deterministic rules first, LLM-as-judge where rules cannot see.

Rule judges are free, instant and exact; use them wherever the expected
behaviour can be stated. The LLM judge scores against a rubric for the
cases that need judgement. The mock judge is a deterministic stand-in so
demos and tests run offline; it is labelled as a mock everywhere.
"""

import json
import os
import re
import urllib.request
from dataclasses import dataclass


@dataclass
class Verdict:
    passed: bool
    score: float  # 0..1
    reason: str
    judge: str


def contains_judge(case, output):
    ok = case.expected.lower() in output.lower()
    return Verdict(ok, 1.0 if ok else 0.0,
                   "expected %r %s" % (case.expected,
                                       "found" if ok else "missing"),
                   "contains")


def label_judge(case, output):
    predicted = output.strip().lower()
    ok = predicted == case.expected.lower()
    return Verdict(ok, 1.0 if ok else 0.0,
                   "predicted %r, expected %r" % (predicted, case.expected),
                   "label")


def trajectory_judge(case, tool_calls):
    """Expected tools must appear in order; forbidden tools must not."""
    forbidden = [t for t in tool_calls if t in case.forbidden_tools]
    if forbidden:
        return Verdict(False, 0.0,
                       "forbidden tool used: %s" % ", ".join(forbidden),
                       "trajectory")
    pos = 0
    for tool in tool_calls:
        if pos < len(case.expected_tools) and tool == case.expected_tools[pos]:
            pos += 1
    ok = pos == len(case.expected_tools)
    score = pos / len(case.expected_tools) if case.expected_tools else 1.0
    return Verdict(ok, score,
                   "matched %d/%d expected tools in order: %s"
                   % (pos, len(case.expected_tools), tool_calls),
                   "trajectory")


class MockJudge:
    """Keyword-overlap stand-in for an LLM judge. Demo and tests only."""

    name = "mock-judge"

    def judge(self, case, output):
        expected = set(re.findall(r"[a-z0-9]+", case.expected.lower()))
        got = set(re.findall(r"[a-z0-9]+", output.lower()))
        if not expected:
            return Verdict(True, 1.0, "no expected text", self.name)
        score = len(expected & got) / len(expected)
        return Verdict(score >= 0.5, round(score, 3),
                       "keyword overlap %.2f (mock)" % score, self.name)


class LLMJudge:
    """Rubric scoring through any OpenAI-compatible chat API.

    Reads LLM_API_KEY, LLM_BASE_URL and LLM_MODEL from the environment,
    so a free key from Google AI Studio, Groq or OpenRouter works.
    """

    name = "llm-judge"

    def __init__(self, api_key=None, base_url=None, model=None):
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.base_url = (base_url or os.environ.get(
            "LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        if not self.api_key:
            raise ValueError(
                "LLM judge needs LLM_API_KEY (free keys: Google AI "
                "Studio, Groq, OpenRouter). Use --judge rules or mock "
                "to run without one.")

    def judge(self, case, output):
        rubric = case.rubric or (
            "Score how well the answer satisfies the request and matches "
            "the expected content.")
        prompt = (
            "You are grading an AI agent's answer.\n"
            "Request: %s\nExpected: %s\nAnswer: %s\nRubric: %s\n"
            "Reply with JSON only: {\"score\": 1-5, \"reason\": \"...\"}"
            % (case.input, case.expected, output, rubric))
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode()
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.api_key})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read())
        text = data["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", text, re.DOTALL)
        graded = json.loads(match.group(0)) if match else {}
        score = float(graded.get("score", 0)) / 5.0
        return Verdict(score >= 0.8, round(score, 3),
                       graded.get("reason", text[:200]), self.name)


def judge_case(case, output, tool_calls=None, mode="rules", llm_judge=None):
    """Dispatch by case kind and judge mode."""
    if case.kind == "label":
        return label_judge(case, output)
    if case.kind == "trajectory":
        return trajectory_judge(case, tool_calls or [])
    if mode == "llm":
        return (llm_judge or LLMJudge()).judge(case, output)
    if mode == "mock":
        return MockJudge().judge(case, output)
    return contains_judge(case, output)
