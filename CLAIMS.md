# Claims ledger

Every number in this repository's README, `results/README.md` and `docs/`, with where it
comes from. **Paper** rows are GPU measurements transcribed from the arXiv v2 preprints
into `results/paper/` (PDF SHA256 sums in [`results/README.md`](results/README.md)); the
raw run files are private, so they can be checked against the PDFs but not re-run.
**CPU** rows are re-runnable from this repository; CI re-runs them on every push
(`reproduce-cpu` job) and fails on any change in verdicts or counts.

Last checked: 2026-12-17.

## Corpus

| Claim | Evidence | Command | Commit |
|---|---|---|---|
| 26 ops: 16 controls, 10 buggy variants | `gpuemu_corpus/data/*/meta.json` | `pytest tests/test_receipts.py::test_corpus_shape` | every commit (CI) |
| Controls: 13 Triton + 3 numpy; 22 ops are Triton (`requires_gpu: true`), 4 numpy | same files | `python -c` over `meta.json` (`source`, `requires_gpu`) | `196b573` |
| `benchmark_verdict` is `pass` for all 26 ops | same files | `pytest tests/test_receipts.py` | every commit (CI) |
| 24 of 26 ops have `notes` | same files | as above | `196b573` |

## Headline (P1, arXiv:2606.20128v2)

| Claim | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|
| One-shape benchmark check passes all 10 bugs; gpuemu flags 10/10 bugs and 0/16 controls on each of 5 GPUs | [`results/paper/p1_cross_gpu_verdicts.csv`](results/paper/p1_cross_gpu_verdicts.csv) (Fig. 2 cell labels; 130 rows), checked by `tests/test_receipts.py` | P1 cross-GPU run of `drivers/p1_llm_kernels.py`; run ids not given in full | receipt `5c12a82` | Paper: RTX 3060, A10, L40S, A100 SXM4, H100 NVL |
| Single-GPU run: 9/9 bugs, 0/15 controls flagged, 24 ops; `softmax_llm_buggy` 10/30 | [`results/paper/p1_single_gpu_table2.csv`](results/paper/p1_single_gpu_table2.csv) (Table 2, 12-op subset); P1 §4 | run `run-20260611-095210-889b18`, 30 iterations per op and dtype | receipt `5c12a82` | Paper: RTX 3060 |

## CPU re-runs

| Claim | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|
| 4 of 10 bugs and 10 of 16 controls run on a CPU; 4/4 bugs flagged, 0/10 controls flagged | [`results/cpu-local/summary.json`](results/cpu-local/summary.json), [`results/cpu-ptx/summary.json`](results/cpu-ptx/summary.json) (`not_run` lists the other 16 with reasons) | commands in [`results/README.md`](results/README.md#commands); seed 0, 30 iterations | `279b447` (gpuemu `a1b1cce`), in each `run.json` | i9-12950HX, Ubuntu 26.04.1, Python 3.12.14, numpy 2.5.5, Triton 3.9.0; CI `ubuntu-latest` matches |
| `softmax_llm_buggy` 7/30 failed; 3 numpy controls 0/90 | `results/cpu-local/summary.json` | `--oracle local` | as above | as above |
| gelu, leaky_relu, silu bugs 29/30, 29/30, 30/30; 7 Triton controls 0/210 | `results/cpu-ptx/summary.json` | `--oracle ptx --dtypes float32` | as above | as above, 6 cores |
| A default-path run (no `--corpus`) reproduces `cpu-local` with 0 mismatches | `scripts/check_receipts.py` output | `python drivers/p1_llm_kernels.py ... --kernels softmax,softmax_llm_buggy,layernorm,matmul` then `check_receipts.py` | `e8e5a22` | i9-12950HX |

## P2, P3, P4

| Claim | Evidence | Run | Hardware |
|---|---|---|---|
| P2: recall 73.2% → 82.4% (1,805 → 2,034 of 2,467); control FP 0 → 20 of 1,882 (+1.1 pp) | [`results/paper/p2_calibration_table1.csv`](results/paper/p2_calibration_table1.csv) (Table 1) | P1 single-GPU cases re-scored | RTX 3060 |
| P3: bug recall / control FP for 7 strategies (adversarial 99%/94%, boundary 78%/0%, regular 64%/0%, ...) | [`results/paper/p3_strategies_table2.csv`](results/paper/p3_strategies_table2.csv) (Table 2) | `run-20260611-101922-4dcac1`, 8 iterations | RTX 3060 |
| P3: `regular` catches 0% of both softmax tail-mask bugs; `boundary` 100% and 62% | [`results/paper/p3_shape_dependent_table3.csv`](results/paper/p3_shape_dependent_table3.csv) (Table 3) | as above | RTX 3060 |
| P4: static Δregs/Δinstrs identical on 5 GPUs; semantic bugs 0/0 (byte-identical PTX) | [`results/paper/p4_static_deltas_table3.csv`](results/paper/p4_static_deltas_table3.csv) (Table 3) | runs in P4 Table 5 ([`run_ids.csv`](results/paper/run_ids.csv)) | 5 GPUs |
| P4: 7 pairs within ±5% Δperf on RTX 3060 | [`results/paper/p4_paired_diffs_table2.csv`](results/paper/p4_paired_diffs_table2.csv) (Table 2) | `run-20260611-142511-884321` | RTX 3060 |
| P4: Δperf not portable (attention −17.7% on RTX 3060; A100 SXM4 from −50% to +122%) | [`results/paper/p4_cross_gpu_perf_table4.csv`](results/paper/p4_cross_gpu_perf_table4.csv) (Table 4) | Table 5 runs | 5 GPUs |

The P2, P3 and P4 receipts were added in `5c12a82` and `1122872`. `tests/test_receipts.py`
checks that the percentages match their counts and that P4's tables agree with each other.

## Superseded

`run-20260611-080050-a70b33`, cited for P1 in an earlier version of the README, does not
appear in the P1 preprint, which cites `run-20260611-095210-889b18`. It is kept here only so
the correction is traceable.
