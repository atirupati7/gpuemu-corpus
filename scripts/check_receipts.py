#!/usr/bin/env python3
"""Compare a fresh CPU run with a committed receipt under results/.

Usage: python3 scripts/check_receipts.py <fresh-run-dir> <results/cpu-...>

Exits 1 if any op's verdict, failed-case count or case count differs, or if
the set of ops that could not run (`not_run`) differs. Error magnitudes are
not compared: they can move in the last bits across numpy/BLAS builds, and
the verdicts are the claim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def per_op(run_dir: Path) -> tuple[dict, set]:
    summary = json.loads((run_dir / "summary.json").read_text())
    ops = {k["kernel"]: (k["gpuemu_verdict"], k["failed"], k["total"])
           for k in summary["kernels"]}
    return ops, set(summary.get("not_run", {}))


def main() -> int:
    fresh, committed = Path(sys.argv[1]), Path(sys.argv[2])
    (a, a_skip), (b, b_skip) = per_op(fresh), per_op(committed)
    bad = []
    for op in sorted(set(a) | set(b)):
        if a.get(op) != b.get(op):
            bad.append(f"{op}: fresh {a.get(op)} vs committed {b.get(op)}")
    if a_skip != b_skip:
        bad.append(f"not_run differs: fresh {sorted(a_skip)} vs committed {sorted(b_skip)}")
    for line in bad:
        print("MISMATCH", line)
    print(f"{committed}: {len(b)} ops compared, {len(bad)} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
