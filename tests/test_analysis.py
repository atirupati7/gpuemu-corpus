"""Synthetic CPU-only regression coverage for analysis tables and their CIs."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_analysis(name):
    # Analysis scripts are standalone files, not part of the installed package.
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stats = load_analysis("_stats")
p1 = load_analysis("p1_table")
summary = load_analysis("summarize")
cluster_bootstrap, wilson = stats.cluster_bootstrap, stats.wilson
build_table, load, render = p1.build_table, p1.load, p1.render
load_results, summarize = summary.load_results, summary.summarize


@pytest.mark.parametrize("successes,total,expected", [
    (7, 30, (0.117923881444894, 0.4092832615812217)),
    (0, 90, (0.0, 0.0409356255643268)),
    (30, 30, (0.8864866068260312, 1.0)),
])
def test_wilson_known_values(successes, total, expected):
    assert wilson(successes, total) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("counts", [(-1, 3), (4, 3), (0, -1), (1.5, 3)])
def test_invalid_counts(counts):
    with pytest.raises(ValueError):
        wilson(*counts)
    with pytest.raises(ValueError):
        cluster_bootstrap([counts])


def test_bootstrap_clusters_and_edges():
    assert wilson(0, 0) is None
    assert cluster_bootstrap([]) is None
    assert cluster_bootstrap([(0, 0), (7, 30)]) is None
    assert cluster_bootstrap([(0, 90), (0, 30)]) == (0.0, 0.0)
    assert cluster_bootstrap([(30, 30), (90, 90)]) == (1.0, 1.0)
    # Two ops with completely dependent cases yield the full [0, 1], regardless of the
    # thousands of cases within each op. A case bootstrap would be much narrower.
    assert cluster_bootstrap([(0, 1000), (1000, 1000)]) == (0.0, 1.0)
    with pytest.raises(ValueError):
        cluster_bootstrap([], resamples=0)


def test_bootstrap_is_pooled_and_reproducible():
    clusters = [(0, 1), (5, 10), (90, 100), (30, 40)]
    seed, resamples = 42, 997
    rng = np.random.default_rng(seed)
    counts = np.array(clusters)
    draws = counts[rng.integers(4, size=(resamples, 4))].sum(axis=1)
    expected = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
    global_state = np.random.get_state()
    interval = cluster_bootstrap(clusters, seed=seed, resamples=resamples)
    after = np.random.get_state()
    assert global_state[0] == after[0]
    np.testing.assert_array_equal(global_state[1], after[1])
    assert global_state[2:] == after[2:]
    assert interval == pytest.approx(expected)
    assert interval == cluster_bootstrap(clusters, seed=seed, resamples=resamples)


def write_run(tmp_path, rows, summary=None):
    run = tmp_path / "example"
    run.mkdir()
    (run / "results.jsonl").write_text("\n" + "\n\n".join(map(json.dumps, rows)) + "\n")
    if summary is not None:
        (run / "summary.json").write_text(json.dumps(summary))
    return run


def cli(script, tmp_path, *args, ci=False):
    command = [sys.executable, str(ROOT / "analysis" / script), *args,
               "--data-dir", str(tmp_path)]
    if ci:
        command.append("--ci")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result


def test_p1_and_summarize(tmp_path):
    rows = [
        {"kernel": "z", "passed": False, "source": "test", "benchmark_verdict": "pass",
         "failure_kind": "tolerance"},
        {"kernel": "a", "passed": True},
        {"kernel": "z", "passed": False},
    ]
    run = write_run(tmp_path, rows)
    kernels = build_table(load(run / "results.jsonl"))
    expected = (
        "| kernel | source | bench | gpuemu | fail/total | failure kinds | illusion |\n"
        "|---|---|---|---|---|---|---|\n"
        "| a | ? | ? | pass | 0/1 | - |  |\n"
        "| z | test | pass | fail | 2/2 | tolerance:1, unknown:1 | YES |\n\n"
        "**Correctness illusions (benchmark=pass, gpuemu=fail): 1/2 kernels.**"
    )
    assert render(kernels) == expected
    assert cli("p1_table.py", tmp_path, "example").stdout == expected + "\n"
    ci = cli("p1_table.py", tmp_path, "example", ci=True)
    assert ci.returncode == 0
    assert "| illusion | fail rate (95% CI) |" in ci.stdout
    table_lines = [line for line in ci.stdout.splitlines() if line.startswith("|")]
    assert {line.count("|") for line in table_lines} == {9}
    assert "100.0% (95% CI [34.2%, 100.0%])" in ci.stdout
    assert "0/0 kernels" in render({})
    result = summarize(load_results(run / "results.jsonl"))
    assert result == {
        "total": 3, "passed": 1, "failed": 2,
        "by_kernel": {"z": {"total": 2, "failed": 2}, "a": {"total": 1, "passed": 1}},
        "failure_kinds": {"tolerance": 1, "unknown": 1},
    }
    assert json.loads(cli("summarize.py", tmp_path, "example").stdout) == result
    assert summarize([])["total"] == 0
    missing = cli("p1_table.py", tmp_path, "missing", ci=True)
    assert missing.returncode != 0 and "no results at" in missing.stderr


def test_p3_ci_and_missing_pairs(tmp_path):
    rows = [
        {"strategy": "s", "kernel": "a_buggy", "passed": False, "ttff_s": 0.8},
        {"strategy": "s", "kernel": "a_buggy", "passed": True, "ttff_s": 0.5},
        {"strategy": "s", "kernel": "b_buggy", "passed": False},
        {"strategy": "s", "kernel": "control", "passed": True},
    ]
    write_run(tmp_path, rows, {"total_rows": 4, "strategies": ["s", "empty"],
                               "kernels": ["a_buggy", "b_buggy", "control", "absent"]})
    default = cli("p3_strategy_table.py", tmp_path, "example")
    assert default.returncode == 0
    assert "| s | 1/2 (50%) | 1/1 (100%) | 2/3 (67%) |" in default.stdout
    assert "| s | 0.50 | — |" in default.stdout
    assert "95% CI" not in default.stdout
    result = cli("p3_strategy_table.py", tmp_path, "example", ci=True)
    assert result.returncode == 0
    assert "2/3 (67%); 95% CI [50.0%, 100.0%]" in result.stdout
    assert "0/1; 95% CI unavailable" in result.stdout  # only one observed control
    assert "—; 95% CI unavailable" in result.stdout  # empty strategy
    assert result.stdout == cli("p3_strategy_table.py", tmp_path, "example", ci=True).stdout


def test_p2_ci_clusters_all_dtypes_and_runs(tmp_path):
    corpus = tmp_path / "corpus"
    for name in ("a", "a_buggy", "b", "b_buggy"):
        op = corpus / name
        op.mkdir(parents=True)
        (op / "meta.json").write_text(json.dumps({
            "name": name, "tolerances": {"float32": 1.0, "float16": 1.0, "float64": 1.0}}))
    rows = []
    for dtype in ("float32", "float16", "float64"):
        for name, error in (("a", 0.5), ("b", 0.25), ("a_buggy", 2), ("b_buggy", 0)):
            rows.append({"kernel": name, "dtype": dtype, "passed": error <= 1,
                         "error_stats": {"max_abs": error}})
    # Excluded records must not silently enter CI denominators.
    rows += [{"kernel": "a_buggy", "failure_kind": "exception",
              "error_stats": {"max_abs": 100}}, {"kernel": "a_buggy"}]
    write_run(tmp_path, rows)
    second = tmp_path / "another-run"
    second.mkdir()
    (second / "results.jsonl").write_text(json.dumps(rows[2]) + "\n")
    args = ("--corpus", str(corpus))
    default = cli("p2_calibrate.py", tmp_path, *args)
    assert default.returncode == 0
    assert "95% CI" not in default.stdout
    assert "flagging **4 / 7**" in default.stdout
    result = cli("p2_calibrate.py", tmp_path, *args, ci=True)
    assert result.returncode == 0
    assert "Bug recall, current: 4/7; 95% CI [0.0%, 100.0%]" in result.stdout
    assert "Control FP, current: 0/6; 95% CI [0.0%, 0.0%]" in result.stdout
    assert "1/1 (100%); 95% CI [20.7%, 100.0%]" in result.stdout
    assert "0/1; 95% CI [0.0%, 79.3%]" in result.stdout
    assert result.stdout == cli("p2_calibrate.py", tmp_path, *args, ci=True).stdout


def test_p2_no_data(tmp_path):
    result = cli("p2_calibrate.py", tmp_path, ci=True)
    assert result.returncode == 2
    assert "no rows with error_stats" in result.stdout
