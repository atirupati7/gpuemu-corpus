"""CPU-only integrity, config generation, and local-oracle tests for gpuemu-corpus."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

from gpuemu_corpus import corpus_dir, list_ops, meta, write_gpuemu_toml

REQUIRED_META_KEYS = (
    "name",
    "source",
    "benchmark_verdict",
    "input_names",
    "reference",
    "kernel",
    "dtypes",
    "tolerances",
    "op_schema",
)

ROOT = Path(__file__).resolve().parents[1]


def test_list_ops_and_meta_integrity():
    ops = list_ops()
    assert len(ops) == 26
    assert len(set(ops)) == 26

    cdir = corpus_dir()
    for name in ops:
        m = meta(name)
        for key in REQUIRED_META_KEYS:
            assert key in m, f"{name} missing key {key!r}"
        assert m["name"] == name
        assert (cdir / m["reference"]).is_file(), f"{name} missing reference {m['reference']}"
        assert (cdir / m["kernel"]).is_file(), f"{name} missing kernel {m['kernel']}"


def test_meta_unknown_op_raises_keyerror():
    with pytest.raises(KeyError):
        meta("nope")


def test_write_gpuemu_toml_parses_with_absolute_references(tmp_path):
    toml_path = write_gpuemu_toml(tmp_path / "gpuemu.toml")
    assert toml_path.is_file()

    parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    entries = parsed.get("ops", [])
    ops = list_ops()
    assert len(entries) == len(ops)
    assert {entry["name"] for entry in entries} == set(ops)

    for entry in entries:
        ref_path = Path(entry["reference"])
        assert ref_path.is_absolute()
        assert ref_path.is_file()


def test_local_oracle_p1_cpu_ops(tmp_path):
    out_dir = tmp_path / "p1-cpu"
    driver = ROOT / "drivers" / "p1_llm_kernels.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(driver),
            "--run-id",
            "test-p1-cpu",
            "--oracle",
            "local",
            "--corpus",
            str(corpus_dir()),
            "--kernels",
            "softmax,softmax_llm_buggy,layernorm,matmul",
            "--iters",
            "2",
            "--seed",
            "0",
            "--out",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.json"
    assert results_path.is_file()
    assert summary_path.is_file()

    rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) > 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    verdicts = {k["kernel"]: k["gpuemu_verdict"] for k in summary["kernels"]}
    assert verdicts == {
        "softmax": "pass",
        "layernorm": "pass",
        "matmul": "pass",
        "softmax_llm_buggy": "fail",
    }
