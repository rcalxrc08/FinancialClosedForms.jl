# Benchmark suite

The BenchmarkTools suite run by CI (`Benchmark.yml`) and by hand.

## Inputs

| Load | Why |
|:--|:--|
| `benchmarks.jl` | the suite: smile prices per model, number of strikes (1, 100, 1000) and type (Float64, Float32), the `blsprice` broadcast as the reference, and the gradients of 100 prices with ForwardDiff, Zygote and Mooncake |
| `runbenchmarks.jl` | runs the suite, tunes into `tune.json`, writes `results.json` / `results.md` (git-ignored) and the job summary |
| `references/performance.md` | the last measured numbers and how to measure |

## Process

- CI numbers are for trends only; numbers written down come from an idle machine, one fresh process per variant.
- A change to the kernel or to `pricer` is timed before and after (the old commit in a `git worktree`).

## Outputs

`results.md`, uploaded as a CI artifact; the measured numbers in `references/performance.md` when they change.
