# Benchmarks

The suite that AirspeedVelocity.jl compares on every pull request, and the script of the tables of the docs (D-007).

## Inputs

| Load | Why |
|:--|:--|
| `benchmarks.jl` | `SUITE`: smile prices per model, number of strikes (1, 100, 1000) and type (Float64, Float32), the `blsprice` broadcast as the reference, a surface of 9 maturities and 11 strikes with its gradients (ForwardDiff, Zygote), and the gradients of 100 prices with ForwardDiff, Zygote and Mooncake |
| `docs_tables.jl` | prints the tables of `docs/src/performance.md` |
| `Project.toml` | the environment of both. AirspeedVelocity installs the two versions in it: on a breaking release keep the previous version in the `[compat]` of the package |

## Process

- **On a pull request** (`.github/workflows/Benchmark.yml`, the same file in every package of the author) AirspeedVelocity runs the suite of the branch
  on master and on the branch, one process each, and keeps one comment. The ratio is master over the branch: above one, the branch is faster. Against any other version, by hand:
  `gh workflow run Benchmark.yml --ref <branch> -f base=v0.1.6`, tables in the summary of the job.
- **A ratio beyond 20%** is measured again before it is believed: a version is one process on a shared runner, and processes differ by up to a third on
  the same code (rcalxrc08/FinancialFFT.jl#162). A wide ± is noise by itself (2.01 ± 2.7 on the same code, FinancialClosedForms.jl#13). Locally `ab_bench.py` of the kaimon-workflow tools runs the same suite, or a part of it, on
  two versions in alternating fresh processes.
- Numbers written down come from an idle machine and say the machine, the date and the versions.

## Outputs

The comment of the pull request; the tables of `docs/src/performance.md`.
