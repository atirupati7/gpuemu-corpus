# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Analysis tables report 95% confidence intervals with `--ci` (Wilson per op, cluster bootstrap across ops) (#26).

## [0.1.1] - 2026-12-24

### Fixed

- `scripts/check_receipts.py` exits 2 with a clear message on bad arguments or a missing
  `summary.json`, keeping 1 for real mismatches (#11; [#34](https://github.com/skelf-labs/gpuemu-corpus/pull/34), thanks @atirupati7).
- Drivers exit with code 2 when a `--kernels` name matches no op, instead of silently
  skipping it (#17; [#35](https://github.com/skelf-labs/gpuemu-corpus/pull/35), thanks @gravion-ux).
- `analysis/p2_calibrate.py` reads every run under `data/`, not only directories named
  `run-*` (#9; [#13](https://github.com/skelf-labs/gpuemu-corpus/pull/13), thanks @atirupati7).
- P2 calibration maps all 10 buggy variants to their controls; matmul, attention and
  flash-attention buggy ops were previously treated as controls
  (#10; [#14](https://github.com/skelf-labs/gpuemu-corpus/pull/14), thanks @atirupati7).

### Changed

- CI actions updated (#7).

## [0.1.0] - 2026-12-23

First tagged release.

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

[Unreleased]: https://github.com/skelf-labs/gpuemu-corpus/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/skelf-labs/gpuemu-corpus/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/skelf-labs/gpuemu-corpus/releases/tag/v0.1.0
