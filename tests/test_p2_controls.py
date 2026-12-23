import importlib.util
import json
from pathlib import Path
import sys

import pytest

import gpuemu_corpus

spec = importlib.util.spec_from_file_location(
    "p2_controls", Path(__file__).resolve().parents[1] / "analysis" / "p2_calibrate.py"
)
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)


def test_every_bundled_buggy_op_has_a_real_control():
    mapping = p2._buggy_to_correct(gpuemu_corpus.corpus_dir())
    names = set(gpuemu_corpus.list_ops())
    assert set(mapping) == {name for name in names if "buggy" in name}
    assert len(mapping) == 10
    assert all(control in names and "buggy" not in control for control in mapping.values())
    assert mapping["softmax_llm_buggy"] == "softmax_triton"


def test_missing_control_is_rejected(tmp_path):
    folder = tmp_path / "orphan_buggy"
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps({"name": "orphan_buggy"}))
    with pytest.raises(ValueError, match="orphan_buggy.*orphan"):
        p2._buggy_to_correct(tmp_path)


@pytest.mark.parametrize("control", ["matmul_triton", "attention_triton", "flash_attention_triton"])
def test_buggy_variants_calibrate_from_their_controls(tmp_path, monkeypatch, capsys, control):
    corpus = tmp_path / "corpus"
    rows = []
    for name, max_abs in ((control, 0.001), (control + "_buggy", 0.5)):
        folder = corpus / name
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps({"name": name, "tolerances": {"fp32": 0.01}}))
        rows.append(
            {"kernel": name, "dtype": "fp32", "passed": True, "error_stats": {"max_abs": max_abs}}
        )
    run = tmp_path / "data" / "run-test"
    run.mkdir(parents=True)
    (run / "results.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    monkeypatch.setattr(
        sys, "argv", ["p2_calibrate.py", "--data-dir", str(run.parent), "--corpus", str(corpus)]
    )
    assert p2.main() == 0
    output = capsys.readouterr().out
    recall = output.split("## Bug recall", 1)[1].split("## False positives", 1)[0]
    assert control + "_buggy" in recall
    assert "1.50e-03" in recall
    assert "flagging **1 / 1** buggy cases" in output
