"""The committed receipts under results/ are complete and agree with each other.

These tests read files only; they do not re-run anything. The `reproduce-cpu`
CI job re-runs the CPU receipts from scratch and compares verdicts
(scripts/check_receipts.py).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CORPUS_OPS = sorted(p.parent.name for p in (ROOT / "gpuemu_corpus" / "data").glob("*/meta.json"))
BUGGY = {op for op in CORPUS_OPS if "buggy" in op}


def _rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def test_corpus_shape():
    assert len(CORPUS_OPS) == 26
    assert len(BUGGY) == 10


def test_paper_cross_gpu_receipt_matches_headline():
    """P1 Fig. 2: on each of 5 GPU classes, 10/10 bugs fail and 16/16 controls pass."""
    rows = _rows(RESULTS / "paper" / "p1_cross_gpu_verdicts.csv")
    assert len(rows) == 26 * 5
    assert {r["op"] for r in rows} == set(CORPUS_OPS)
    for gpu in {r["gpu"] for r in rows}:
        sub = [r for r in rows if r["gpu"] == gpu]
        assert len(sub) == 26
        for r in sub:
            assert r["role"] == ("buggy" if r["op"] in BUGGY else "control")
            assert r["benchmark_verdict"] == "pass"
            expected = "fail" if r["op"] in BUGGY else "pass"
            assert r["gpuemu_verdict"] == expected, (gpu, r["op"])
            assert (int(r["gpuemu_fail_rate_pct"]) > 0) == (expected == "fail")
    assert len({r["gpu"] for r in rows}) == 5


def test_paper_tables_are_consistent():
    p3 = _rows(RESULTS / "paper" / "p3_strategies_table2.csv")
    for r in p3:
        assert round(100 * int(r["bug_cases_failed"]) / int(r["bug_cases"])) == int(r["bug_recall_pct"])
        assert round(100 * int(r["control_cases_failed"]) / int(r["control_cases"])) == int(
            r["control_fp_pct"])
    p2 = {r["metric"]: r for r in _rows(RESULTS / "paper" / "p2_calibration_table1.csv")}
    for col in ("current_atol", "calibrated_p95x1.5"):
        recall = 100 * float(p2["buggy_cases_flagged"][col]) / float(p2["buggy_cases"][col])
        assert round(recall, 1) == float(p2["buggy_recall_pct"][col])



def test_paper_p4_tables_are_consistent():
    """P4: Table 2 (RTX 3060) matches Table 4's RTX 3060 column; static deltas
    split structural from semantic bugs; only the 7 Table 2 pairs are within 5%."""
    t2 = {r["pair"]: r for r in _rows(RESULTS / "paper" / "p4_paired_diffs_table2.csv")}
    t3 = {r["pair"]: r for r in _rows(RESULTS / "paper" / "p4_static_deltas_table3.csv")}
    t4 = {r["pair"]: r for r in _rows(RESULTS / "paper" / "p4_cross_gpu_perf_table4.csv")}
    assert set(t2) <= set(t3) == set(t4)
    for pair, r in t2.items():
        assert float(r["delta_perf_pct"]) == float(t4[pair]["rtx_3060_pct"]), pair
        assert (r["delta_regs"], r["delta_instrs"]) == (t3[pair]["delta_regs"], t3[pair]["delta_instrs"])
        assert abs(float(r["delta_perf_pct"])) <= 5.0, pair
    for r in t3.values():
        static_zero = r["delta_regs"] == "0" and r["delta_instrs"] == "0"
        assert static_zero == (r["bug_class"] == "semantic"), r["pair"]
    p3 = _rows(RESULTS / "paper" / "p3_shape_dependent_table3.csv")
    assert {r["op"] for r in p3} <= BUGGY

@pytest.mark.parametrize("run", ["cpu-local", "cpu-ptx"])
def test_cpu_receipt_is_complete(run):
    d = RESULTS / run
    meta = json.loads((d / "run.json").read_text())
    summary = json.loads((d / "summary.json").read_text())
    records = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines() if line]
    for key in ("gpuemu_corpus_commit", "command", "hardware", "seed", "iterations_per_op"):
        assert key in meta
    # summary.json is the roll-up of results.jsonl
    failed = Counter(r["kernel"] for r in records if not r["passed"])
    total = Counter(r["kernel"] for r in records)
    for k in summary["kernels"]:
        assert k["total"] == total[k["kernel"]] == meta["iterations_per_op"]
        assert k["failed"] == failed[k["kernel"]]
        assert k["gpuemu_verdict"] == ("fail" if k["failed"] else "pass")
    # every buggy op that ran is flagged; no control that ran is flagged
    for k in summary["kernels"]:
        assert (k["failed"] > 0) == (k["kernel"] in BUGGY), k["kernel"]
    ran = {k["kernel"] for k in summary["kernels"]}
    assert ran.isdisjoint(summary.get("not_run", {}))
    assert ran | set(summary.get("not_run", {})) <= set(CORPUS_OPS)


def test_cpu_ptx_receipt_covers_every_op():
    summary = json.loads((RESULTS / "cpu-ptx" / "summary.json").read_text())
    ran = {k["kernel"] for k in summary["kernels"]}
    assert ran | set(summary["not_run"]) == set(CORPUS_OPS)
