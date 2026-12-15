"""Tests for gpuemu client import resolution in drivers/_p1lib.py."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drivers"))
import _p1lib as lib  # noqa: E402


def test_import_client_prefers_gpuemu(monkeypatch):
    class ModernClient:
        pass

    mod = types.ModuleType("gpuemu")
    mod.Client = ModernClient
    monkeypatch.setitem(sys.modules, "gpuemu", mod)
    assert lib.import_client() is ModernClient


def test_import_client_falls_back_to_gpuemu_py(monkeypatch):
    class LegacyClient:
        pass

    pkg = types.ModuleType("gpuemu_py")
    sub = types.ModuleType("gpuemu_py.client")
    sub.Client = LegacyClient
    monkeypatch.setitem(sys.modules, "gpuemu", None)
    monkeypatch.setitem(sys.modules, "gpuemu_py", pkg)
    monkeypatch.setitem(sys.modules, "gpuemu_py.client", sub)
    assert lib.import_client() is LegacyClient


def test_import_client_missing_names_both_packages(monkeypatch):
    monkeypatch.setitem(sys.modules, "gpuemu", None)
    monkeypatch.setitem(sys.modules, "gpuemu_py", None)
    monkeypatch.setitem(sys.modules, "gpuemu_py.client", None)
    with pytest.raises(ImportError) as exc_info:
        lib.import_client()
    msg = str(exc_info.value)
    assert "gpuemu" in msg
    assert "gpuemu_py.client" in msg


def test_oracle_auto_falls_back_to_local_without_client(tmp_path):
    out_dir = tmp_path / "auto-out"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "drivers" / "p1_llm_kernels.py"),
            "--run-id",
            "auto-fallback",
            "--oracle",
            "auto",
            "--corpus",
            str(ROOT / "gpuemu_corpus" / "data"),
            "--kernels",
            "softmax",
            "--iters",
            "1",
            "--out",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["oracle"] == "local"
