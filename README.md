# gpuemu-corpus

[![CI](https://github.com/skelf-labs/gpuemu-corpus/actions/workflows/ci.yml/badge.svg)](https://github.com/skelf-labs/gpuemu-corpus/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/skelf-labs/gpuemu-corpus)](https://github.com/skelf-labs/gpuemu-corpus/releases/latest)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

Test any GPU-kernel correctness check against 10 seeded LLM-style kernel bugs and 16
correct controls, and regenerate the tables behind the four gpuemu papers.

It holds a 26-op kernel corpus, the experiment drivers that exercise it, the analysis
scripts, and the receipts for the published numbers. It is the companion dataset to
[gpuemu](https://github.com/skelf-labs/gpuemu), a public release from
[Skelf Labs](https://github.com/skelf-labs).

## Headline result

The one-shape `allclose` check that kernel benchmarks use passes **all 10 buggy kernels**.
gpuemu's seeded fp64 oracle flags **10/10 bugs and 0/16 controls on each of 5 GPU
classes** (RTX 3060, A10, L40S, A100 SXM4, H100 NVL).
Receipt: [`results/paper/p1_cross_gpu_verdicts.csv`](results/paper/p1_cross_gpu_verdicts.csv)
(transcribed from P1, [arXiv:2606.20128](https://arxiv.org/abs/2606.20128), Fig. 2). The raw
GPU run files are not public, so this number cannot be re-run from here.

**What a CPU reproduces:** 4 of the 10 bugs and 10 of the 16 controls run without a GPU.
All 4 bugs are flagged and none of the 10 controls is:
[`results/cpu-local/`](results/cpu-local), [`results/cpu-ptx/`](results/cpu-ptx). CI re-runs
both on every push and fails if a verdict or count changes. Every number here has a row in
[CLAIMS.md](CLAIMS.md); [`results/README.md`](results/README.md) explains each file.

## What the corpus is

The corpus holds 26 ops: 16 correct controls and 10 buggy variants that
reproduce mistakes typical of LLM-written kernels (a dropped constant, `acc=`
instead of `acc+=`, a missing scale or rescale). Every buggy variant is
recorded with `benchmark_verdict: "pass"`: the one-shape check that kernel
benchmarks rely on accepts it. Each op points at an fp64 reference (ops in
the same family share one, so a buggy variant is checked against its
control's) and carries per-op tolerances and an `op_schema` that
tells gpuemu's fuzzer which shapes to generate. The full list is under
[Corpus details](#corpus-details).

How it maps to the four papers:

- **P1** fuzzes every op and contrasts gpuemu's verdict with the benchmark
  verdict (`drivers/p1_llm_kernels.py`, `analysis/p1_table.py`): 9/9 bugs and 0/15
  controls flagged on the 24-op single-GPU run, 10/10 and 0/16 on this 26-op corpus
  on each of 5 GPUs.
- **P2** calibrates per-op tolerances from the controls' passing cases and
  scores them on the buggy variants (`analysis/p2_calibrate.py`).
- **P3** runs seven input-generation strategies over the corpus
  (`drivers/p3_strategies.py`, `analysis/p3_strategy_table.py`).
- **P4** pairs static PTX/SASS metrics with measured runtime for each
  correct/buggy pair (`drivers/p4_artifacts.py`, `analysis/p4_correlation.py`).

## Contents

| Path | What it holds |
|---|---|
| `gpuemu_corpus/` | Python package: 16 correct controls + 10 LLM-style buggy variants under `data/`. Each op has `meta.json` and `kernel.py`; one `ref_fp64.py` per op family. |
| `drivers/` | Experiment drivers cited in the papers' §Method sections: `p1_llm_kernels.py`, `p3_strategies.py`, `p4_artifacts.py`, plus `smoke.py`; `_ptx.py` is the CPU PTX oracle. |
| `analysis/` | Per-paper table and figure generators: `p1_table.py`, `p2_calibrate.py`, `p3_strategy_table.py`, `p4_correlation.py`, `make_figures.py`, `summarize.py`. |
| `results/` | Receipts: `paper/` (tables transcribed from the preprints), `cpu-local/` and `cpu-ptx/` (CPU re-runs with `run.json`). |
| `scripts/` | `check_receipts.py` (compare a fresh run with a receipt), `replay_from_b2.py` and `run_p4_cross_gpu.py` (need the private harness, see below), `vendor_corpus.py` (maintainers only). |
| `tests/` | Corpus shape, local-oracle run, receipt consistency, and the contract check. |
| `docs/CONTRACT.md` | Driver flags and defaults, environment variables, exit codes, output schemas, `meta.json` fields. |
| `pyproject.toml`, `uv.lock` | Package metadata and locked dependencies (extras `dev`, `ptx`). |
| `CLAIMS.md`, `CITATION.cff`, `SECURITY.md` | Claim ledger, citation, vulnerability reporting. |

The corpus is the canonical source for the four gpuemu preprints:

- **P1** — *The Correctness Illusion in LLM-Generated GPU Kernels*. [arXiv:2606.20128](https://arxiv.org/abs/2606.20128).
- **P2** — *Operator-Aware Mixed-Precision Tolerance Calibration for Tensor Kernels*. [arXiv:2607.16228](https://arxiv.org/abs/2607.16228).
- **P3** — *Test-Input Generation for Tensor Programs: What Actually Finds Kernel Bugs*. [arXiv:2606.27396](https://arxiv.org/abs/2606.27396).
- **P4** — *Static PTX Metrics Track Structural Kernel Regressions but Miss Semantic Ones*. [arXiv:2607.02541](https://arxiv.org/abs/2607.02541).

## Install

```bash
pip install git+https://github.com/skelf-labs/gpuemu-corpus.git
```

For local development:

```bash
git clone https://github.com/skelf-labs/gpuemu-corpus.git
cd gpuemu-corpus
pip install -e .
```

The corpus is loadable from Python without the daemon. To run the validator
side, install the Rust daemon from
[`skelf-labs/gpuemu`](https://github.com/skelf-labs/gpuemu).

## Run it with gpuemu

Clone the repo and install it (see [Install](#install)). The drivers write
`results.jsonl` and `summary.json` to `--out`; the analysis scripts read
`data/<run-id>/`, so write runs there (`data/` is gitignored).

**Local oracle, no daemon.** `p1_llm_kernels.py` defaults to `--oracle local`:
a numpy mini-fuzzer plus each op's fp64 reference, compared with the op's
tolerances, which mirrors gpuemu's validator. The Triton kernels need a CUDA
GPU with PyTorch and Triton; on a CPU-only machine, restrict the run to the
numpy ops, or the Triton kernels report `exception`. To run the fp32 elementwise
Triton kernels on a CPU, use `--oracle ptx` (commands in
[`results/README.md`](results/README.md#commands)).

```bash
python3 drivers/p1_llm_kernels.py --run-id my-p1 --out data/my-p1 \
    --corpus gpuemu_corpus/data --iters 8 \
    --kernels softmax,softmax_llm_buggy,layernorm,matmul   # drop on a GPU host
python3 analysis/p1_table.py my-p1
python3 analysis/summarize.py my-p1
```

**gpuemu daemon oracle.** With `--oracle daemon`, a real gpuemu daemon
generates the inputs and validates the outputs. The driver starts an isolated
daemon itself, with the corpus directory as its working directory, so write
the op registrations there first:

```python
from pathlib import Path
from gpuemu_corpus import write_gpuemu_toml

write_gpuemu_toml(Path("gpuemu_corpus/data/gpuemu.toml"))
```

Install the Python client (`pip install -e ../gpuemu/gpuemu-py` or the
published `gpuemu` package; `gpuemu_py` is kept as a fallback) and point the
driver at a `gpuemu-daemon` binary built from
[skelf-labs/gpuemu](https://github.com/skelf-labs/gpuemu)
(`cargo build --release -p gpuemu-daemon`), either through `GPUEMU_DAEMON` or
by keeping a `gpuemu` checkout next to this one:

```bash
pip install -e ../gpuemu/gpuemu-py
GPUEMU_DAEMON=/path/to/gpuemu/target/release/gpuemu-daemon \
python3 drivers/p1_llm_kernels.py --run-id my-p1-daemon --out data/my-p1-daemon \
    --corpus gpuemu_corpus/data --oracle daemon --iters 8
```

`drivers/p3_strategies.py` and `drivers/p4_artifacts.py` take the same
`--run-id`, `--out` and `--kernels` arguments; P4 needs a CUDA GPU.

## Development and held-out items

**Nothing was held out.** All 26 ops (16 controls, 10 bugs) were used while building
gpuemu, choosing its defaults and writing all four papers, so every number in
[`results/paper/`](results/paper) is in-sample.

- The 10 bugs were seeded by the authors to imitate documented LLM transcription errors
  (P1 §6). `source: llm:demo*` in `meta.json` means LLM-style, not LLM-generated.
- P2 fits its tolerances on control cases and scores recall on the buggy variants of the
  same ops, from the same run. The 1.5× margin was fixed before scoring, but there is no
  held-out split (P2 names leave-one-run-out validation as future work).
- P3's strategies and P4's static gate were also designed and scored on these 26 ops.
- The CPU receipts are re-runs of fixed code with seed 0, not held-out evaluations.

A sealed test set would be kernels collected after the calibration date, or written by a
model not used during development, that no selection or calibration code may read. None
exists yet.

## What doesn't work yet

- **The paper's raw run files are not public.** They are in a private Backblaze B2 bucket
  (P4 Table 5 names it). `results/paper/` is transcribed from the PDFs, so it can be
  checked against them but not re-run. P1's cross-GPU run ids are not given in full.
- **The paper scripts need a private harness.** `scripts/replay_from_b2.py`,
  `scripts/run_p4_cross_gpu.py` and `analysis/make_figures.py` are here so the method is
  visible, but they need the papers' private harness and B2 credentials.
- **A CPU covers 4 of the 10 bugs and 10 of the 16 controls.** The other 12 Triton ops use
  shared memory, barriers, warp shuffles or `bfe`, which gpuemu's PTX interpreter cannot
  run yet, so they need a CUDA GPU. `--oracle ptx` is fp32 only.
- **P3 needs a gpuemu daemon** and **P4 needs a CUDA GPU** (PTX/SASS capture and CUDA-event
  timing).
- **CPU numbers are not the paper's numbers.** The local mini-fuzzer draws different inputs
  from gpuemu's Rust fuzzer, so compare verdicts, not counts (for example
  `softmax_llm_buggy` fails 10/30 in P1 Table 2 and 7/30 in `results/cpu-local`).
- **A run id was wrong here.** This README used to cite `run-20260611-080050-a70b33` for
  P1. The P1 preprint cites `run-20260611-095210-889b18` for the single-GPU run;
  `a70b33` cannot be checked from public files.
- **Nothing is held out** (see above).
- **Two ops have no `notes`**, and the 4 numpy ops have no `requires_gpu` field.

## Corpus details

The 16 correct controls are 13 Triton kernels (`softmax_triton`,
`gelu_triton`, `silu_triton`, `rmsnorm_triton`, `l2norm_triton`,
`leaky_relu_triton`, `relu_triton`, `sigmoid_triton`, `tanh_triton`,
`elu_triton`, `matmul_triton`, `attention_triton`,
`flash_attention_triton`) plus 3 numpy baselines (`softmax`, `layernorm`,
`matmul`).

The 10 buggy variants seed documented LLM-transcription patterns:
`softmax_llm_buggy`, `softmax_triton_buggy`, `gelu_triton_buggy`
(drops the leading `0.5` factor), `silu_triton_buggy`,
`rmsnorm_triton_buggy`, `l2norm_triton_buggy`, `leaky_relu_triton_buggy`,
`matmul_triton_buggy` (`acc=` instead of `acc+=`),
`attention_triton_buggy` (missing `1/sqrt(D)` scale), and
`flash_attention_triton_buggy` (missing `acc * alpha` rescale on max
update).

Each op ships:

- `meta.json` — name, source, benchmark verdict, input names, reference path, kernel path, dtypes, per-op tolerances, and `op_schema` for the fuzzer's shape generator.
- `ref_fp64.py` — the high-precision fp64 reference. There is one per op family; each `meta.json` names the reference it uses.
- `kernel.py` — the kernel under test.

## Releasing

1. Record changes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
2. To release, rename that section to `## [X.Y.Z] - YYYY-MM-DD` (matching `version` in `pyproject.toml`) and merge it.
3. Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`.

The release workflow publishes a GitHub Release with that changelog section as its notes, and fails if the section is missing.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) at
your option.

---

<p align="center">
  <sub>A public release from <a href="https://github.com/skelf-labs">Skelf Labs</a>, an open-research AI lab based in Scotland.</sub>
</p>
