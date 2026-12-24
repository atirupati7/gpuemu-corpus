"""Receipt comparison CLI separates invalid invocations from measurement changes."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_receipts.py"
RECEIPT = ROOT / "results" / "cpu-local"


def run_checker(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("args", [[], [RECEIPT], [RECEIPT, RECEIPT, RECEIPT]])
def test_bad_arguments(args):
    result = run_checker(*args)
    assert result.returncode == 2
    assert "usage:" in result.stderr and "Traceback" not in result.stderr


def test_help():
    result = run_checker("--help")
    assert result.returncode == 0
    assert "fresh" in result.stdout and "committed" in result.stdout


@pytest.mark.parametrize("missing_fresh", [True, False])
def test_missing_summary(tmp_path, missing_fresh):
    args = (tmp_path, RECEIPT) if missing_fresh else (RECEIPT, tmp_path)
    result = run_checker(*args)
    assert result.returncode == 2
    assert f"check_receipts: no summary.json in {tmp_path}" in result.stderr
    assert "Traceback" not in result.stderr and "MISMATCH" not in result.stdout


def test_identical_receipts(tmp_path):
    fresh = tmp_path / "fresh"
    shutil.copytree(RECEIPT, fresh)
    result = run_checker(fresh, RECEIPT)
    assert result.returncode == 0
    assert "0 mismatches" in result.stdout and not result.stderr


def test_changed_failed_count(tmp_path):
    fresh = tmp_path / "fresh"
    shutil.copytree(RECEIPT, fresh)
    summary_path = fresh / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["kernels"][0]["failed"] += 1
    summary_path.write_text(json.dumps(summary))
    result = run_checker(fresh, RECEIPT)
    assert result.returncode == 1
    assert "MISMATCH" in result.stdout and "1 mismatches" in result.stdout
    assert not result.stderr
