import importlib.util
import json
from pathlib import Path
import sys

import pytest


spec = importlib.util.spec_from_file_location(
    "p2_calibrate", Path(__file__).resolve().parents[1] / "analysis" / "p2_calibrate.py"
)
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)


@pytest.fixture
def runs(tmp_path):
    row = {
        "kernel": "softmax_triton",
        "dtype": "fp32",
        "passed": True,
        "error_stats": {"max_abs": 0.001},
    }
    for name in ("run-a", "my-p1"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "results.jsonl").write_text(json.dumps(row) + "\n")
    return tmp_path


def test_load_runs_includes_arbitrary_directory_names(runs):
    rows = p2._load_runs(runs)
    assert sorted(row["run_id"] for row in rows) == ["my-p1", "run-a"]
    assert all(row["max_abs"] == 0.001 for row in rows)


def test_report_run_count_matches_discovered_directories(runs, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["p2_calibrate.py", "--data-dir", str(runs), "--corpus", str(runs / "empty-corpus")],
    )
    assert p2.main() == 0
    assert "Sourced from 2 rows across 2 runs" in capsys.readouterr().out
