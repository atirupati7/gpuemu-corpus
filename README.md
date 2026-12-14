# gpuemu-corpus

A 26-op kernel-correctness corpus, the experiment drivers that exercise it,
and the analysis scripts that produce every table and figure in the gpuemu
research program. It is the companion dataset to
[gpuemu](https://github.com/skelf-labs/gpuemu), a public release from
[Skelf Labs](https://github.com/skelf-labs).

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
  verdict (`drivers/p1_llm_kernels.py`, `analysis/p1_table.py`). The gpuemu
  README reports 9/9 bugs caught on a 24-op single-GPU corpus and 10/10 on
  this 26-op cross-GPU corpus, with no false positives on controls.
- **P2** calibrates per-op tolerances from the controls' passing cases and
  scores them on the buggy variants (`analysis/p2_calibrate.py`).
- **P3** runs seven input-generation strategies over the corpus
  (`drivers/p3_strategies.py`, `analysis/p3_strategy_table.py`).
- **P4** pairs static PTX/SASS metrics with measured runtime for each
  correct/buggy pair (`drivers/p4_artifacts.py`, `analysis/p4_correlation.py`).

## Contents

| Directory | What it holds |
|---|---|
| `gpuemu_corpus/` | Python package: 16 correct controls + 10 LLM-style buggy variants. Each op has `meta.json` and `kernel.py`; one `ref_fp64.py` per op family. |
| `drivers/` | Experiment drivers cited in the papers' §Method sections: `p1_llm_kernels.py`, `p3_strategies.py`, `p4_artifacts.py`. |
| `analysis/` | Per-paper table and figure generators: `p1_table.py`, `p2_calibrate.py`, `p3_strategy_table.py`, `p4_correlation.py`, `make_figures.py`. |
| `scripts/` | `replay_from_b2.py` (fetch a stored run and re-run analysis), `run_p4_cross_gpu.py` (orchestrate the five-GPU sweep), `vendor_corpus.py` (build the package from a checkout). |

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
numpy ops, or the Triton kernels report `exception`.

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

Then point the driver at a `gpuemu-daemon` binary built from
[skelf-labs/gpuemu](https://github.com/skelf-labs/gpuemu)
(`cargo build --release -p gpuemu-daemon`), either through `GPUEMU_DAEMON` or
by keeping a `gpuemu` checkout next to this one:

```bash
GPUEMU_DAEMON=/path/to/gpuemu/target/release/gpuemu-daemon \
python3 drivers/p1_llm_kernels.py --run-id my-p1-daemon --out data/my-p1-daemon \
    --corpus gpuemu_corpus/data --oracle daemon --iters 8
```

The daemon path imports the Python client as `gpuemu_py`, the module name
used for the paper runs. The current gpuemu Python package installs as
`gpuemu`, so this path does not yet work with it out of the box.

`drivers/p3_strategies.py` and `drivers/p4_artifacts.py` take the same
`--run-id`, `--out` and `--kernels` arguments; P4 needs a CUDA GPU.

## About the paper runs

The run records cited in the papers (run ids such as
`run-20260611-080050-a70b33` for P1) live in a private Backblaze B2 bucket.
The papers' raw run artefacts are not yet public. `scripts/replay_from_b2.py`,
`scripts/run_p4_cross_gpu.py` and `analysis/make_figures.py` are included so
the method is visible, but they need the papers' private harness
(`gpuemu_lab`) and B2 credentials, so they do not run from this repository on
its own. `scripts/vendor_corpus.py` is the maintainers' tool for refreshing
the vendored data from the research source.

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

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) at
your option.

---

<p align="center">
  <sub>A public release from <a href="https://github.com/skelf-labs">Skelf Labs</a>, an open-research AI lab based in Scotland.</sub>
</p>
