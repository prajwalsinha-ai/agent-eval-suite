"""Command line for agent-eval-suite.

Usage:
  python harness.py run --cases examples/golden.jsonl --demo
  python harness.py run --cases golden.jsonl --target my_agent:respond
  python harness.py replay --cases examples/golden.jsonl --runs examples/runs.jsonl
  python harness.py gate results.json --baseline baseline.json
  python harness.py report results.json

Exit codes: 0 pass, 1 gate regression, 2 error. Wire `gate` into CI so a
pull request that makes the agent worse cannot merge.
"""

import argparse
import importlib
import json
import sys

from cases import load_cases
from judges import LLMJudge
from metrics import gate, summarise
from runner import demo_target, load_runs, replay_cases, run_cases


def _load_target(spec):
    module_name, _, func_name = spec.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, func_name or "respond")


def _emit(results, out_path, wandb_flag=False):
    summary = summarise(results)
    payload = {"summary": summary, "results": results}
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print("%s %s (%s) %s" % (mark, r["case_id"], r["judge"], r["reason"]))
    print("pass rate %.3f (%d/%d), mean score %.3f, cost $%.4f"
          % (summary["pass_rate"], summary["passed"], summary["total"],
             summary["mean_score"], summary["total_cost_usd"]))
    if "labels" in summary:
        macro = summary["labels"]["macro"]
        print("labels macro precision %.3f recall %.3f f1 %.3f"
              % (macro["precision"], macro["recall"], macro["f1"]))
    if wandb_flag:
        _log_wandb(summary)
    return 0


def _log_wandb(summary):
    try:
        import wandb
    except ImportError:
        print("wandb not installed; skipping tracking "
              "(pip install wandb to enable)")
        return
    run = wandb.init(project="agent-eval-suite")
    run.log({k: v for k, v in summary.items()
             if isinstance(v, (int, float))})
    run.finish()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="agent-eval-suite: evaluate AI agents rigorously")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run")
    run.add_argument("--cases", required=True)
    run.add_argument("--demo", action="store_true")
    run.add_argument("--target", help="module:function to evaluate")
    run.add_argument("--judge", choices=["rules", "mock", "llm"],
                     default="rules")
    run.add_argument("--out")
    run.add_argument("--wandb", action="store_true")

    replay = sub.add_parser("replay")
    replay.add_argument("--cases", required=True)
    replay.add_argument("--runs", required=True)
    replay.add_argument("--judge", choices=["rules", "mock", "llm"],
                        default="rules")
    replay.add_argument("--out")
    replay.add_argument("--wandb", action="store_true")

    gate_cmd = sub.add_parser("gate")
    gate_cmd.add_argument("results")
    gate_cmd.add_argument("--baseline", required=True)
    gate_cmd.add_argument("--max-drop", type=float, default=0.05)

    report = sub.add_parser("report")
    report.add_argument("results")

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            if not args.demo and not args.target:
                parser.error("run needs --demo or --target module:function")
            target = demo_target if args.demo else _load_target(args.target)
            judge = LLMJudge() if args.judge == "llm" else None
            results = run_cases(load_cases(args.cases), target,
                                args.judge, judge)
            return _emit(results, args.out, args.wandb)
        if args.command == "replay":
            judge = LLMJudge() if args.judge == "llm" else None
            results = replay_cases(load_cases(args.cases),
                                   load_runs(args.runs), args.judge, judge)
            return _emit(results, args.out, args.wandb)
        if args.command == "gate":
            with open(args.results, encoding="utf-8") as f:
                summary = json.load(f)["summary"]
            with open(args.baseline, encoding="utf-8") as f:
                baseline = json.load(f)["summary"]
            ok, drop = gate(summary, baseline, args.max_drop)
            print("pass rate %.3f vs baseline %.3f (drop %.3f, "
                  "allowed %.3f): %s"
                  % (summary["pass_rate"], baseline["pass_rate"], drop,
                     args.max_drop, "OK" if ok else "REGRESSION"))
            return 0 if ok else 1
        if args.command == "report":
            with open(args.results, encoding="utf-8") as f:
                payload = json.load(f)
            print(json.dumps(payload["summary"], indent=2))
            return 0
    except (OSError, ValueError, KeyError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
