"""Golden dataset cases.

One JSON object per line. Three kinds:
- qa:         expected answer text; judged by containment or an LLM judge
- label:      expected class label; judged exactly, feeds precision/recall
- trajectory: expected tool sequence; judged on the agent's tool calls,
              because a right final answer can hide six wrong steps
"""

import json
from dataclasses import dataclass, field


@dataclass
class Case:
    id: str
    input: str
    kind: str = "qa"
    expected: str = ""
    expected_tools: list = field(default_factory=list)
    forbidden_tools: list = field(default_factory=list)
    rubric: str = ""
    tags: list = field(default_factory=list)


def load_cases(path):
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            data = json.loads(line)
            cases.append(Case(
                id=data["id"],
                input=data["input"],
                kind=data.get("kind", "qa"),
                expected=data.get("expected", ""),
                expected_tools=data.get("expected_tools", []),
                forbidden_tools=data.get("forbidden_tools", []),
                rubric=data.get("rubric", ""),
                tags=data.get("tags", []),
            ))
    return cases
