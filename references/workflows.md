# Workflows

_How to run, test, measure and release._ (Layer 3 reference.)

- Kaimon: `start_session(project_path = "C:/Users/Nicola/.julia/dev/FinancialClosedForms")`; `kaimon.toml` pins the
  Julia series.
- Tests: `Pkg.test()` (CI: Julia 1, the latest release, on ubuntu, with the LocalRegistry added); GPU tests by hand,
  `julia --project=test/cuda test/cuda/runtests.jl`.
- Benchmarks (`benchmark/CONTEXT.md`, D-007): AirspeedVelocity.jl compares `benchmark/benchmarks.jl` with master on every pull request, one comment
  (`Benchmark.yml`); the tables of the docs: `julia --project=benchmark benchmark/docs_tables.jl`.
- CompatHelper runs daily on the root, `test` and `benchmark`, with General and LocalRegistry.
- Release: bump `Project.toml` and `CITATION.cff`, wait for CI on master, register with LocalRegistry
  (`julia +release`, `using LocalRegistry; register(...)`), then tag `vX.Y.Z` and create the GitHub release (no TagBot
  on LocalRegistry). Downstream: FinancialCalibrator's compat.
- Push to `origin` (GitHub); no new push to a branch while its CI runs.
