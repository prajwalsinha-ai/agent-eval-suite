"""Metrics: pass rate, mean score, precision/recall, drift vs baseline.

Quality defined rigorously, not by vibe checks: every number here comes
from judged cases, and the gate compares a run against a saved baseline
so a pull request that makes the agent worse fails CI.
"""

from collections import defaultdict


def precision_recall(pairs):
    """pairs: [(expected_label, predicted_label)] -> per-label and macro."""
    labels = sorted({e for e, _ in pairs} | {p for _, p in pairs})
    per_label = {}
    for label in labels:
        tp = sum(1 for e, p in pairs if e == label and p == label)
        fp = sum(1 for e, p in pairs if e != label and p == label)
        fn = sum(1 for e, p in pairs if e == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_label[label] = {"precision": round(precision, 3),
                            "recall": round(recall, 3),
                            "f1": round(f1, 3), "support": tp + fn}
    macro = {key: round(sum(v[key] for v in per_label.values())
                        / len(per_label), 3)
             for key in ("precision", "recall", "f1")} if per_label else {}
    return {"per_label": per_label, "macro": macro}


def summarise(results):
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    summary = {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "mean_score": round(sum(r["score"] for r in results) / total, 3)
        if total else 0.0,
        "total_cost_usd": round(sum(r.get("cost_usd", 0)
                                    for r in results), 4),
        "mean_latency_ms": round(sum(r.get("latency_ms", 0)
                                     for r in results) / total)
        if total else 0,
    }
    by_kind = defaultdict(list)
    for r in results:
        by_kind[r["kind"]].append(r)
    summary["by_kind"] = {
        kind: {"total": len(rs),
               "pass_rate": round(sum(1 for r in rs if r["passed"])
                                  / len(rs), 3)}
        for kind, rs in sorted(by_kind.items())}
    label_pairs = [(r["expected"].lower(), r["output"].strip().lower())
                   for r in results if r["kind"] == "label"]
    if label_pairs:
        summary["labels"] = precision_recall(label_pairs)
    return summary


def gate(summary, baseline, max_drop=0.05):
    """True when the run is within max_drop of the baseline pass rate."""
    drop = baseline["pass_rate"] - summary["pass_rate"]
    return drop <= max_drop, round(drop, 3)
