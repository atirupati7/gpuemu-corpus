# Contract: drivers, outputs and the corpus format

What the scripts in this repository accept and write. `tests/test_contract.py` fails if a
driver flag, a `meta.json` field or an environment variable read by the code is missing
from this page.

## Drivers

Every driver writes `results.jsonl` and `summary.json` into `--out` (created if needed).

| Flag | `p1_llm_kernels.py` | `p3_strategies.py` | `p4_artifacts.py` | `smoke.py` | Meaning |
|---|---|---|---|---|---|
| `--run-id` | required | required | required | required | Written into every row. |
| `--out` | required | required | required | required | Output directory. |
| `--paper` | `p1` | `p3` | `p4` | `p1` | Label written into every row. |
| `--iters` | 100 | 10 per (strategy, op) | 50 timing iterations | 100 | Cases per op (and dtype). |
| `--kernels` | all ops | all ops | all ops | `smoke_op` | Comma-separated op names. |
| `--seed` | 0 | 0 | 0 | 0 | Master seed; case seeds are derived from it. |
| `--corpus` | `gpuemu_corpus/data` | `gpuemu_corpus/data` | `gpuemu_corpus/data` | n/a | Corpus directory (falls back to `corpus/` in a research checkout). |
| `--oracle` | `local` | n/a | n/a | n/a | `local`, `ptx`, `daemon` or `auto` (below). |
| `--dtypes` | each op's `dtypes` | n/a | n/a | n/a | Comma list overriding every op's dtypes. |
| `--strategies` | n/a | all 7 | n/a | n/a | `default,boundary,regular,single_dtype_f32,single_dtype_f16,nan_injected,adversarial`. |
| `--dtype` | n/a | n/a | `float32` | n/a | Dtype for the PTX capture and timing. |

Oracles for `p1_llm_kernels.py`:

- `local`: a numpy mini-fuzzer, each op's fp64 reference and the op's tolerances. Runs
  anywhere; Triton kernels need a CUDA GPU.
- `ptx`: as `local`, but Triton kernels are compiled to `sm_86` PTX on the CPU and run on
  gpuemu's PTX interpreter (`ptx_run`). Needs the `ptx` extra (Triton 3.9.0). Ops the
  interpreter cannot run go to `not_run` with the reason and get no verdict.
- `daemon`: a real gpuemu daemon generates the inputs and validates the outputs (needs the
  `gpuemu` Python client and a `gpuemu-daemon` binary). `p3_strategies.py` always uses it.
- `auto`: `daemon` if the client imports, else `local`.

`p4_artifacts.py` needs a CUDA GPU (it captures PTX/SASS and times kernels with CUDA events).

Exit codes: 0 on success; 2 when a `--kernels` name matches no corpus op, or no corpus op matches (and for bad arguments, from
argparse). A kernel that fails validation is a result, not an error.

## Environment variables

| Variable | Read by | Meaning |
|---|---|---|
| `GPUEMU_DAEMON` | `drivers/_p1lib.py` | Path to `gpuemu-daemon`. Default: `../gpuemu/target/{release,debug}/gpuemu-daemon`, then the working directory. |
| `GPUEMU_PTX_RUN` | `drivers/_ptx.py` | Path to gpuemu's `ptx_run` example binary. Default: `../gpuemu/target/{release,debug}/examples/ptx_run`. |
| `TRITON_CACHE_DIR` | `drivers/_capture.py`, `drivers/p4_artifacts.py` | Triton's cache directory (default `~/.triton/cache`). |
| `GPUEMU_CORPUS_SOURCE` | `scripts/vendor_corpus.py` | Maintainers only: research checkout to vendor the corpus from. |
| `HOME` | `drivers/_p1lib.py` | Replaced by a temporary directory for the daemon the driver starts, so runs are isolated. |

`TRITON_DEFAULT_FP_FUSION=1` appears in the receipt commands; Triton reads it, not this code.

## Outputs

`results.jsonl`, one JSON object per case. Drivers fill the fields that apply:
`run_id, paper, kernel, source, benchmark_verdict, iteration, seed, dtype, layout, shape,
input_shapes, passed, failure_kind, max_abs_err, max_rel_err, max_ulp, error_stats, oracle`.
`failure_kind` is `null`, `tolerance`, `nan`, `inf`, `shape` or `exception`.
`error_stats` has `count, num_exceeding, max_abs, mean_abs, p50_abs, p90_abs, p99_abs,
max_rel, mean_rel, max_ulp, mean_ulp`.

`summary.json`: `run_id`, `driver`, `oracle`, `kernels` (one roll-up per op: `kernel,
source, benchmark_verdict, total, passed, failed, failure_kinds, min_failing_numel,
min_failing_shape, gpuemu_verdict, illusion`), `extra_bugs_found` (ops the benchmark passes
and gpuemu fails) and, for `--oracle ptx`, `not_run` (op → reason).

`analysis/p1_table.py <run-id>`, `analysis/summarize.py <run-id>`,
`analysis/p3_strategy_table.py <run-id>` and `analysis/p4_correlation.py <run-id>` read
`data/<run-id>/` (override with `--data-dir`). `analysis/p2_calibrate.py` reads every run
under `data/` and the corpus tolerances (`--corpus`). `scripts/check_receipts.py <fresh>
<committed>` exits 0 when per-op verdicts, counts and `not_run` match, 1 when they
differ, and 2 for bad arguments or a missing `summary.json` in either directory.

## Corpus format

One directory per op under `gpuemu_corpus/data/<op>/` with `meta.json` and `kernel.py`;
reference scripts are shared per family (`meta.json` names the one it uses).

| `meta.json` field | Meaning |
|---|---|
| `name` | Op name (equals the directory name). |
| `source` | Who wrote the kernel: `human`, `human:triton`, `llm:demo` or `llm:demo-triton`. Buggy variants are author-seeded imitations of LLM mistakes. |
| `benchmark_verdict` | The one-shape benchmark check's verdict. `pass` for every op. |
| `input_names` | Names of the kernel's inputs, in order. |
| `reference` | Path of the fp64 reference script, relative to the corpus directory. |
| `kernel` | Path of the kernel under test, relative to the corpus directory. |
| `dtypes` | Dtypes the op is fuzzed in. |
| `tolerances` | Per-dtype absolute tolerance. |
| `notes` | Free text: what the op is and, for a buggy variant, what was seeded. Missing on 2 ops. |
| `requires_gpu` | `true` for the 22 Triton ops (their kernels need CUDA, or `--oracle ptx`); absent on the 4 numpy ops. |
| `op_schema` | Shape generator for gpuemu's fuzzer: `name`, `dims`, `inputs`, `output`. |

Python API (`import gpuemu_corpus`): `corpus_dir()`, `list_ops()`, `meta(name)`,
`write_gpuemu_toml(path)` and `register_all(client)`.

## Analysis confidence intervals

`analysis/p1_table.py`, `analysis/p2_calibrate.py` and
`analysis/p3_strategy_table.py` accept `--ci` to append 95% confidence intervals.
Without it their output is unchanged, including the committed `p1_table.md`
receipts. The scripts only read inputs and print tables; no receipts are rewritten.
For example, from the repository root:

```sh
python analysis/p1_table.py cpu-local --data-dir results --ci
python analysis/p2_calibrate.py --data-dir results --ci
python analysis/p3_strategy_table.py RUN_ID --data-dir data --ci
```

- Per-op failure, recall and control false-positive cells use two-sided Wilson
  score intervals (normal quantile 1.959963984540054). P1 pools each kernel's
  rows; P2 shows separate kernel/dtype cells; P3 shows strategy/kernel cells.
  Wilson uses a binomial working model: correlated cases within an op can make
  these intervals optimistic, so they are descriptive, not evidence of
  independent trials. Empty cells have no interval.
- Aggregate recall and control FP use a percentile cluster bootstrap: sample the
  observed ops with replacement, retaining all cases within each sampled op,
  then recompute `sum(flagged) / sum(total)`. This is a case-weighted pooled
  rate, not an equally weighted mean of op rates. Dtypes and runs for the same
  kernel remain in one cluster in P2; each strategy is bootstrapped separately
  in P3. Ops are identified by kernel name, as in the existing tables.
  Missing/zero-case ops are excluded. The bootstrap uses NumPy's local
  `default_rng(0)`, 10,000 resamples and the 2.5th/97.5th percentiles with linear
  interpolation. It does not change global random state.
- Between-op uncertainty is unavailable with fewer than two observed ops.
  With few ops, bootstrap coverage can be poor; identical observed rates
  (including all-zero FP) give a degenerate interval, not proof of zero risk.
  The bootstrap assumes ops are independent representative clusters; related
  kernels can violate this assumption. These are marginal intervals, with no
  correction for comparing many kernels, strategies or tolerances.
- P2 retains its existing row selection and threshold comparisons: exception
  rows and rows without `error_stats.max_abs` are omitted; a missing
  current or calibrated threshold flags no rows. Its intervals describe those
  same counts, conditional on the fitted thresholds and available records.
  The bootstrap does not refit calibration or account for fitting and evaluating
  on the same controls. P3 retains the existing `buggy` name classification.
  No intervals are assigned to time-to-first-failure or to differences between
  strategies/tolerances. Held-out evaluation is still needed for generalization.

With `--ci`, P2 also displays zero-FP controls (their Wilson upper bounds are
informative) and prints aggregate current/calibrated recall and FP intervals;
P3 adds an aggregate control-FP column. `analysis/_stats.py` provides the
NumPy-only helpers, accepting nonnegative integer counts and returning `None`
when an interval cannot be estimated.
