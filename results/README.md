# Receipts

Two kinds of evidence live here, and they are kept apart on purpose.

| Directory | Where the numbers come from | Hardware | Can you re-run it here? |
|---|---|---|---|
| [`paper/`](paper) | Transcribed from the arXiv preprints (v2, 21 July 2026). The raw run files behind them are in a private Backblaze B2 bucket and are **not public**. | GPUs: RTX 3060, A10, L40S, A100 SXM4, H100 NVL (vast.ai) | No. Needs the GPUs and the private run store. |
| [`cpu-local/`](cpu-local) | Run on 2026-12-17 from this repository. | CPU only | Yes, in seconds (command below). |
| [`cpu-ptx/`](cpu-ptx) | Run on 2026-12-17 from this repository and gpuemu's PTX interpreter. | CPU only | Yes, in about a minute (command below). CI repeats it on every push (`reproduce-cpu` job). |

## `paper/`: the published GPU results

| File | Source in the paper | What it shows |
|---|---|---|
| `p1_cross_gpu_verdicts.csv` | P1 ([arXiv:2606.20128v2](https://arxiv.org/abs/2606.20128)) Fig. 2, cell labels | Per-op fail rate (%) on each of the 5 GPU classes, for all 26 ops. On every GPU the 10 buggy ops fail and the 16 controls pass. The benchmark verdict for every op is `pass` (from each op's `meta.json`). |
| `p1_single_gpu_table2.csv` | P1 Table 2 | Failed/total cases for a 12-op subset of the 24-op single-GPU run (RTX 3060, 30 iterations per op and dtype). The paper gives no counts for the matmul and attention bugs, only the condition (K>1, D≥8). |
| `p3_strategies_table2.csv` | P3 ([arXiv:2606.27396v2](https://arxiv.org/abs/2606.27396)) Table 2 | Bug recall and control false positives for 7 input-generation strategies (RTX 3060, 8 iterations per op). |
| `p3_shape_dependent_table3.csv` | P3 Table 3 | Recall on the 4 shape-dependent bugs under 4 strategies (8 iterations per cell). `regular` catches 0% of both softmax tail-mask bugs; `boundary` catches 100% and 62%. |
| `p2_calibration_table1.csv` | P2 ([arXiv:2607.16228v2](https://arxiv.org/abs/2607.16228)) Table 1 | Recall and control false positives, current vs calibrated (p95 × 1.5) tolerances, on the seven paired buggy ops (RTX 3060). |
| `p4_paired_diffs_table2.csv` | P4 Table 2 | Static and measured deltas (buggy minus correct) for 7 Triton pairs on RTX 3060, run `run-20260611-142511-884321`. All 7 are within ±5% Δperf. |
| `p4_static_deltas_table3.csv` | P4 Table 3 | Δregs and Δinstrs for 9 Triton pairs; identical on all 5 GPU classes. The 2 semantic bugs have 0/0 (byte-identical PTX). |
| `p4_cross_gpu_perf_table4.csv` | P4 Table 4 | Δperf% per pair on each GPU class. Not portable: attention is −17.7% on RTX 3060 and A100 SXM4 swings from −50% to +122%. |
| `run_ids.csv` | P1 §4, Fig. 1; P3 §4; P4 ([arXiv:2607.02541v2](https://arxiv.org/abs/2607.02541)) Table 5 | The B2 run ids the papers cite. P1's cross-GPU run ids are not given in full. |

Transcription: the values were extracted with `pdftotext -layout` from these
files and checked against the rendered figure. Fig. 2 cell labels are rounded
percentages; the paper does not give the iteration count for the cross-GPU
sweep, so only percentages are recorded.

| Preprint PDF (arXiv v2) | SHA256 |
|---|---|
| 2606.20128v2 (P1) | `139a0b5d55006646dd1fa29e3fe27ba19ea70b070234ed91a14ba0c9a4786d3b` |
| 2607.16228v2 (P2) | `bba7dd0a1169894cd59100131c94eec84399906d365e5820164f5597cb0f1903` |
| 2606.27396v2 (P3) | `881c8ae4df3498c768ef1956f4a1fe34992a9c1b3f0b4a799409ff2e7623acb0` |
| 2607.02541v2 (P4) | `fea35dcee21f9e43001be41519295c9ffc7cd8e56ac4a0f9c11cdf13e57103da` |

Raw run artefacts (`results.jsonl`, `summary.json` and input snapshots per
run) are in the B2 bucket named in P4 Table 5, under the run ids in
`run_ids.csv`. They are not public, so their SHA256 sums cannot be listed
here yet. Publishing them is tracked under "What doesn't work yet" in the
[README](../README.md#what-doesnt-work-yet).

## `cpu-local/` and `cpu-ptx/`: what you can reproduce without a GPU

Each directory has the driver's `results.jsonl` (one row per case),
`summary.json` (per-op roll-up; `not_run` lists ops the oracle could not run,
with the reason), `p1_table.md` (the rendered table) and `run.json` (commit,
command, seed, versions, hardware).

- **cpu-local**: the four numpy ops (3 controls, 1 bug), fp32 and fp16,
  30 cases each, through the local oracle (numpy mini-fuzzer + the op's fp64
  reference + the op's tolerance). Result: `softmax_llm_buggy` fails 7/30;
  the 3 controls fail 0/90.
- **cpu-ptx**: every op is attempted. The 10 fp32 elementwise Triton ops (7
  controls, 3 bugs) are compiled to `sm_86` PTX by Triton 3.9.0 and run on
  gpuemu's CPU PTX interpreter, 30 cases each. Result: the 3 bugs fail
  29/30, 29/30 and 30/30; the 7 controls fail 0/210. The other 16 ops get no
  verdict (shared memory, warp shuffles, `bfe`, or not a Triton kernel).

Together: **4 of the 10 seeded bugs and 10 of the 16 controls run on a
CPU; all 4 bugs are flagged and none of the 10 controls is.** The other 6
bugs and 6 controls need a GPU (or a larger interpreter) and are covered
only by `paper/`.

These are not re-runs of the paper's experiment. The local mini-fuzzer draws
different inputs from gpuemu's Rust fuzzer, the PTX run is fp32 only, and the
PTX is interpreted, not executed on a GPU. Compare verdicts, not counts: for
example P1 Table 2 has `softmax_llm_buggy` at 10/30 on an RTX 3060, and
`cpu-local` has it at 7/30.

### Commands

```bash
uv sync --locked --extra ptx --python 3.12

# cpu-local
python drivers/p1_llm_kernels.py --run-id cpu-local --out results/cpu-local \
    --corpus gpuemu_corpus/data --oracle local --iters 30 --seed 0 \
    --kernels softmax,softmax_llm_buggy,layernorm,matmul

# cpu-ptx: build the interpreter's runner in a gpuemu checkout first
#   (cd ../gpuemu && cargo build --release --locked -p gpuemu-ptx --example ptx_run)
GPUEMU_PTX_RUN=../gpuemu/target/release/examples/ptx_run TRITON_DEFAULT_FP_FUSION=1 \
python drivers/p1_llm_kernels.py --run-id cpu-ptx --out results/cpu-ptx \
    --corpus gpuemu_corpus/data --oracle ptx --iters 30 --seed 0 --dtypes float32

# compare a fresh run with the committed receipt (verdicts and counts)
python scripts/check_receipts.py <fresh-out-dir> results/cpu-ptx
```
