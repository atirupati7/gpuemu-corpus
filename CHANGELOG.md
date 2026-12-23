# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- P2 calibration maps all 10 buggy variants to their controls; matmul, attention and flash-attention buggy ops were previously treated as controls (#10).

### Added

- The 26-op GPU-kernel corpus (16 correct controls and 10 LLM-style buggy
  variants), each with `meta.json`, an fp64 reference and the kernel under test,
  packaged as `gpuemu_corpus` (the drivers default `--corpus` to it).
- Experiment drivers and analysis scripts that regenerate the tables behind the
  gpuemu papers P1 to P4, plus a replay tool.
- A CPU PTX oracle for the Triton kernels (`drivers/p1_llm_kernels.py --oracle ptx`).
- Receipts for the published per-op verdicts and tables (`results/`), a CPU re-run
  that CI reproduces on every push, and `CLAIMS.md`.
- `docs/CONTRACT.md` for the drivers, their outputs and `meta.json`.
- A CPU-only test suite, `uv.lock`-pinned dependencies, `CITATION.cff` and
  `SECURITY.md`.

[Unreleased]: https://github.com/skelf-labs/gpuemu-corpus/commits/main
