#!/usr/bin/env python3
"""Refresh the vendored corpus from the maintainers' research checkout.

The maintainers develop the corpus in a separate (not public) research
checkout whose ``corpus/`` directory has the same layout as
``gpuemu_corpus/data/``. This script copies it into the package. Users of this
repository never need it: the data is committed.

Usage:
    python3 scripts/vendor_corpus.py --source /path/to/research-checkout
    GPUEMU_CORPUS_SOURCE=/path/to/research-checkout python3 scripts/vendor_corpus.py

``--paper-repo`` is accepted as an older spelling of ``--source``. The vendor
step is a script rather than a build hook, so the research checkout is never
a dependency of ``pip install``.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def vendor(paper_repo: Path, out: Path) -> int:
    src = paper_repo / "corpus"
    if not src.is_dir():
        print(f"ERROR: {src} does not exist", flush=True)
        return 1
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(
        src,
        out,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            ".pytest_cache",
            "gpuemu.toml",  # regenerated from meta.json at runtime
            "build_toml.py",  # only used in the research checkout
            "_artifacts",  # large PTX samples; not part of the user-facing corpus
        ),
    )
    # Count what we just vendored.
    metas = sorted(out.glob("*/meta.json"))
    print(f"vendored {len(metas)} ops into {out}", flush=True)
    for m in metas:
        print(f"  - {m.parent.name}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        "--paper-repo",
        dest="source",
        default=os.environ.get("GPUEMU_CORPUS_SOURCE"),
        help="Research checkout containing corpus/ (default: $GPUEMU_CORPUS_SOURCE)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Override the vendor destination (default: gpuemu_corpus/data)",
    )
    args = ap.parse_args()
    if not args.source:
        ap.error("give --source or set GPUEMU_CORPUS_SOURCE")
    out = (
        Path(args.out)
        if args.out is not None
        else Path(__file__).resolve().parents[1] / "gpuemu_corpus" / "data"
    )
    return vendor(Path(args.source), out)


if __name__ == "__main__":
    raise SystemExit(main())
