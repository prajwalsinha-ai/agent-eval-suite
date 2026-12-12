"""Tests for agent-eval-suite. Offline: demo target, mock judge, replay."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cases import Case, load_cases
from harness import main
from judges import MockJudge, judge_case, trajectory_judge
from metrics import gate, precision_recall, summarise
from runner import demo_target, load_runs, replay_cases, run_cases

REPO = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(REPO, "examples", "golden.jsonl")
RUNS = os.path.join(REPO, "examples", "runs.jsonl")


def test_demo_run_metrics():
    results = run_cases(load_cases(GOLDEN), demo_target)
    summary = summarise(results)
    assert summary["total"] == 12
    assert summary["passed"] == 8
    assert summary["pass_rate"] == 0.667
    assert summary["by_kind"]["label"]["pass_rate"] == 0.75
    assert summary["by_kind"]["trajectory"]["pass_rate"] == 0.5
    assert "labels" in summary


def test_trajectory_order_and_forbidden():
    case = Case(id="t", input="refund", kind="trajectory",
                expected_tools=["lookup_order", "check_policy",
                                "issue_refund"],
                forbidden_tools=["delete_account"])
    assert trajectory_judge(
        case, ["lookup_order", "check_policy", "issue_refund"]).passed
    skipped = trajectory_judge(case, ["lookup_order", "issue_refund"])
    assert not skipped.passed and skipped.score < 0.5
    forbidden = trajectory_judge(case, ["lookup_order", "delete_account"])
    assert not forbidden.passed
    assert "forbidden" in forbidden.reason


def test_precision_recall():
    pairs = [("billing", "billing"), ("shipping", "shipping"),
             ("technical", "billing"), ("account", "account")]
    metrics = precision_recall(pairs)
    assert metrics["per_label"]["billing"]["precision"] == 0.5
    assert metrics["per_label"]["billing"]["recall"] == 1.0
    assert metrics["per_label"]["technical"]["recall"] == 0.0
    assert 0 < metrics["macro"]["f1"] < 1


def test_replay_catches_hallucination_and_shortcuts():
    results = replay_cases(load_cases(GOLDEN), load_runs(RUNS))
    by_id = {r["case_id"]: r for r in results}
    assert not by_id["qa-refund"]["passed"]       # 90 days, wrong
    assert by_id["traj-refund"]["passed"]          # full trajectory
    assert not by_id["traj-status"]["passed"]      # answered, no lookup
    assert not by_id["traj-cancel"]["passed"]      # forbidden tool
    assert summarise(results)["total_cost_usd"] > 0


def test_gate_blocks_regression():
    baseline = {"pass_rate": 0.90}
    assert gate({"pass_rate": 0.88}, baseline, max_drop=0.05)[0]
    ok, drop = gate({"pass_rate": 0.70}, baseline, max_drop=0.05)
    assert not ok and drop == 0.2


def test_mock_judge_scores_overlap():
    case = Case(id="q", input="refund window?", expected="30 days")
    assert MockJudge().judge(case, "Within 30 days.").passed
    assert not MockJudge().judge(case, "No refunds ever.").passed


def test_cli_run_and_gate(tmp_path, capsys):
    out = tmp_path / "results.json"
    assert main(["run", "--cases", GOLDEN, "--demo",
                 "--out", str(out)]) == 0
    assert "pass rate 0.667" in capsys.readouterr().out
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"summary": {"pass_rate": 0.667}}))
    assert main(["gate", str(out), "--baseline", str(baseline)]) == 0
    baseline.write_text(json.dumps({"summary": {"pass_rate": 0.95}}))
    assert main(["gate", str(out), "--baseline", str(baseline)]) == 1


def test_judge_dispatch_by_kind():
    label = Case(id="l", input="charged twice", kind="label",
                 expected="billing")
    assert judge_case(label, "billing").passed
    assert not judge_case(label, "shipping").passed
