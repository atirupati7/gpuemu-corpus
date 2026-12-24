"""Unknown --kernels names must fail loudly instead of being silently dropped (#17)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVERS = ROOT / "drivers"
CORPUS = ROOT / "gpuemu_corpus" / "data"
sys.path.insert(0, str(DRIVERS))
import _p1lib as lib  # noqa: E402


def _load_driver(name):
    spec = importlib.util.spec_from_file_location(name, DRIVERS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_corpus_rejects_unknown_name_with_suggestion():
    with pytest.raises(lib.UnknownKernelError, match=r"gelu_trtion \(did you mean gelu_triton\?\)"):
        lib.load_corpus(CORPUS, ["softmax_triton", "gelu_trtion"])


def test_load_corpus_accepts_valid_names():
    ops = lib.load_corpus(CORPUS, ["softmax_triton", "gelu_triton"])
    assert [op.name for op in ops] == ["gelu_triton", "softmax_triton"]


@pytest.mark.parametrize("driver", ["p1_llm_kernels", "p3_strategies", "p4_artifacts"])
def test_driver_exits_2_on_unknown_kernel(driver, monkeypatch, tmp_path, capsys):
    mod = _load_driver(driver)
    monkeypatch.setattr(sys, "argv", [driver, "--run-id", "test", "--out", str(tmp_path),
                                      "--kernels", "softmax_triton,gelu_trtion"])
    assert mod.main() == 2
    assert "unknown kernel(s): gelu_trtion" in capsys.readouterr().err
