#!/usr/bin/env python3
"""P3 strategy ablation table.

Reads a p3_strategies run and produces two paper-grade tables:
  1. Bug-recall matrix: strategy (rows) × buggy kernel (columns).
  2. Time-to-first-failure (s) per (strategy, buggy kernel) — efficiency story.

A correct kernel's row in the recall table indicates *false-positive surface*
(should be near 0 across strategies).

Usage: python3 analysis/p3_strategy_table.py <run_id> [--data-dir ../data]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _stats import cluster_bootstrap, interval_text, wilson  # noqa: E402


def _load(run_dir: Path) -> tuple[list, dict]:
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines() if line.strip()]
    summary = json.loads((run_dir / "summary.json").read_text())
    return rows, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    ap.add_argument("--ci", action="store_true", help="show 95% confidence intervals")
    args = ap.parse_args()

    rows, summary = _load(Path(args.data_dir) / args.run_id)
    strategies = summary["strategies"]
    kernels = summary["kernels"]
    buggy = [k for k in kernels if "buggy" in k]
    correct = [k for k in kernels if "buggy" not in k]

    # Recall = fail / total per (strategy, kernel).
    pair: dict = defaultdict(lambda: {"total": 0, "fail": 0, "ttff": None})
    for r in rows:
        k = (r["strategy"], r["kernel"])
        pair[k]["total"] += 1
        if not r.get("passed"):
            pair[k]["fail"] += 1
        ttff = r.get("ttff_s")
        if ttff is not None:
            cur = pair[k]["ttff"]
            pair[k]["ttff"] = ttff if cur is None else min(cur, ttff)

    def cell(s, k):
        v = pair[(s, k)]
        if v["total"] == 0:
            return "—"
        pct = v["fail"] / v["total"] * 100.0
        value = f"{v['fail']}/{v['total']} ({pct:.0f}%)"
        return value + f"; {interval_text(wilson(v['fail'], v['total']))}" if args.ci else value

    def ttff_cell(s, k):
        v = pair[(s, k)]
        if v["ttff"] is None or v["total"] == 0:
            return "—"
        return f"{v['ttff']:.2f}"

    print(f"# P3 strategy ablation (run {args.run_id})\n")
    print(f"_Run: {summary['total_rows']} rows; {len(strategies)} strategies × "
          f"{len(kernels)} kernels._\n")

    # --- Table 1: bug recall on buggy kernels ---
    print("## Bug recall — strategy vs LLM-style buggy kernel\n")
    header = "| strategy | " + " | ".join(buggy) + " | overall |"
    sep = "|---|" + "|".join("---:" for _ in buggy) + "|---:|"
    print(header)
    print(sep)
    for s in strategies:
        row_fail = sum(pair[(s, k)]["fail"] for k in buggy)
        row_total = sum(pair[(s, k)]["total"] for k in buggy)
        overall = f"{row_fail}/{row_total} ({row_fail/row_total*100:.0f}%)" if row_total else "—"
        if args.ci:
            overall += "; " + interval_text(cluster_bootstrap(
                (pair[(s, k)]["fail"], pair[(s, k)]["total"]) for k in buggy))
        print(f"| {s} | " + " | ".join(cell(s, k) for k in buggy) + f" | {overall} |")

    # --- Table 2: time-to-first-failure on buggy kernels ---
    print("\n## Time-to-first-failure (s) — lower = faster bug detection\n")
    header = "| strategy | " + " | ".join(buggy) + " |"
    sep = "|---|" + "|".join("---:" for _ in buggy) + "|"
    print(header)
    print(sep)
    for s in strategies:
        print(f"| {s} | " + " | ".join(ttff_cell(s, k) for k in buggy) + " |")

    # --- Table 3: false-positive surface on correct kernels ---
    print("\n## False positives on correct kernels (should be 0/total across the board)\n")
    header = "| strategy | " + " | ".join(correct) + (" | overall (95% CI) |" if args.ci else " |")
    sep = "|---|" + "|".join("---:" for _ in correct) + ("|---:|" if args.ci else "|")
    print(header)
    print(sep)
    for s in strategies:
        overall = ""
        if args.ci:
            failed = sum(pair[(s, k)]["fail"] for k in correct)
            total = sum(pair[(s, k)]["total"] for k in correct)
            overall = f" | {failed}/{total}; " + interval_text(cluster_bootstrap(
                (pair[(s, k)]["fail"], pair[(s, k)]["total"]) for k in correct))
        print(f"| {s} | " + " | ".join(cell(s, k) for k in correct) + overall + " |")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
