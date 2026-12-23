# Workflows

_How to run, test, measure and release._ (Layer 3 reference.)

- Kaimon: `start_session(project_path = "C:/Users/Nicola/.julia/dev/FinancialClosedForms")`; `kaimon.toml` pins the
  Julia series.
- Tests: `Pkg.test()` (CI: Julia lts and 1 on ubuntu, with the LocalRegistry added); GPU tests by hand,
  `julia --project=test/cuda test/cuda/runtests.jl`.
- Benchmarks: `julia --project=benchmark benchmark/runbenchmarks.jl` (CI `Benchmark.yml`, with the LocalRegistry added, uploads `results.md`).
- CompatHelper runs daily on the root, `test` and `benchmark`, with General and LocalRegistry.
- Release: bump `Project.toml` and `CITATION.cff`, wait for CI on master, register with LocalRegistry
  (`julia +release`, `using LocalRegistry; register(...)`), then tag `vX.Y.Z` and create the GitHub release (no TagBot
  on LocalRegistry). Downstream: FinancialCalibrator's compat.
- Push to `origin` (GitHub); no new push to a branch while its CI runs.
