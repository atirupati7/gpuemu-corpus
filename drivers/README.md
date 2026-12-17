# Experiment drivers

A driver runs on the compute host (local or vast.ai) and writes `results.jsonl`
(+ `summary.json`) into its `--out` directory. The harness collects that directory
into the object store under the run id.

Common CLI contract (all drivers accept these):
`--run-id --paper --iters --kernels --seed --out`. The full contract (every flag
and default, environment variables, exit codes, output schemas and the
`meta.json` format) is in [docs/CONTRACT.md](../docs/CONTRACT.md).

| Driver | Purpose |
|--------|---------|
| `smoke.py` | No-GPU lifecycle check; emits synthetic results in the real schema. |
| `p1_llm_kernels.py` | Fuzz the corpus and contrast gpuemu's verdict with each kernel's benchmark verdict; record failure category + minimal failing case. |
| `p3_strategies.py` | Run the 7 input-generation strategies through a gpuemu daemon (P3). |
| `p4_artifacts.py` | Capture PTX/SASS metrics and CUDA-event timings per correct/buggy pair (P4; needs a CUDA GPU). |

Helpers (not drivers): `_p1lib.py` (corpus loading, oracles, compare/error-stats),
`_ptx.py` (the CPU PTX oracle),
`_capture.py` (PTX/SASS extraction + CUDA-event timing for the P4 artifact track).

### `p1_llm_kernels.py` oracles
- `--oracle local` (default): numpy mini-fuzzer + each op's fp64 reference script,
  compared with the op's tolerances; mirrors gpuemu's validator semantics. No
  daemon / no `pynng` needed — runs anywhere.
- `--oracle ptx`: as `local`, but each Triton kernel is compiled to PTX by
  Triton (no GPU needed) and executed on gpuemu's CPU PTX interpreter through
  its `ptx_run` example (`cargo build --release -p gpuemu-ptx --example
  ptx_run` in a gpuemu checkout; point `GPUEMU_PTX_RUN` at the binary). Needs
  `triton`. Only fp32 elementwise kernels can run today (the interpreter has no
  fp16, shared memory, warp shuffles or tensor-core ops); every other op is
  listed under `not_run` in `summary.json` with the reason, and gets no verdict.
  The PTX is generated for `sm_86`. See `_ptx.py`.
- `--oracle daemon`: the canonical path — gpuemu-py `get_test_batch` + `submit_output`
  against a running daemon. Used on the GPU image.
- `--oracle auto`: daemon if importable, else local.

`results.jsonl` row schema (superset; drivers fill what applies): `run_id, paper,
kernel, source, benchmark_verdict, iteration, seed, dtype, layout, shape,
input_shapes, passed, failure_kind, max_abs_err, max_rel_err, max_ulp,
error_stats{count,num_exceeding,max_abs,mean_abs,p50_abs,p90_abs,p99_abs,max_rel,
mean_rel,max_ulp,mean_ulp}, oracle`.

`summary.json` adds per-kernel roll-ups + `extra_bugs_found` (kernels the benchmark
calls "pass" that gpuemu shows to fail), and `not_run` (op → reason) for ops the
chosen oracle could not run. `analysis/p1_table.py <run_id>` renders the
headline table from `results.jsonl`.
