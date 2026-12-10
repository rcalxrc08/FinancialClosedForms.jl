```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide 03</span> Measured, not estimated</p>
```

# Performance

```@raw html
<p class="fc-page-lede">The cost of a smile, by model, number of strikes and number type, and of its gradient with
three AD backends. Measured with the benchmark suite of the repository, not when this site is built.</p>
</div>
```

Median times of `benchmark/runbenchmarks.jl` (BenchmarkTools, 0.5 s per case) on a laptop: Intel i7-8550U, Julia
1.13.4, 2026-12-11, FinancialClosedForms 0.1.3 with FinancialToolbox 0.8.4. A smile has strikes from 60 to 160 (one strike: at the money), calls
above the forward and puts below; the mixtures have three components.

## Prices of a smile

| Model | Type | 1 strike | 100 strikes | 1000 strikes |
|:--|:--|--:|--:|--:|
| Black and Scholes | Float64 | 300 ns | 3.5 μs | 34.4 μs |
| Black and Scholes | Float32 | 300 ns | 2.0 μs | 15.2 μs |
| Lognormal mixture | Float64 | 900 ns | 11.3 μs | 123 μs |
| Lognormal mixture | Float32 | 800 ns | 5.3 μs | 43.4 μs |
| Shifted lognormal mixture | Float64 | 900 ns | 11.2 μs | 123 μs |
| Shifted lognormal mixture | Float32 | 800 ns | 5.4 μs | 43.7 μs |
| `blsprice` broadcast (reference) | Float64 | 300 ns | 3.5 μs | 35.0 μs |
| `blsprice` broadcast (reference) | Float32 | 200 ns | 1.7 μs | 12.0 μs |

- **A smile is a broadcast of FinancialToolbox's formulas:** on host arrays, Black and Scholes broadcasts `blsprice` and
  a mixture one `blkprice` per component, which FinancialToolbox 0.8.4 vectorizes (#3, D-004). Against 0.1.2, which
  broadcast the kernel (one scalar call per strike), 1000 strikes take 4.0× less time in Float64 and 7.7× less in
  Float32 for Black and Scholes, 2.6× and 6.2× for the mixtures; Black and Scholes through `pricer` costs about what
  the `blsprice` broadcast written by hand costs (the same in Float64, a quarter more in Float32).
- **Short smiles:** the broadcast has a fixed cost (a validity pass, a few arrays per component), so a smile of one
  strike costs 2–3 times what it did with the kernel; from 5 strikes the broadcast is faster, 1.6–2.8× at 11 strikes (a
  smile of the DAX). A single `EuropeanOption` keeps the kernel.
- **Float32** is 2.3–2.8× faster than Float64 on long smiles: its vectors hold twice the numbers.

## Gradient of a smile

The gradient of a weighted sum of 100 prices with respect to the parameters of the model and the spot, in Float64:

| Model | ForwardDiff | Mooncake | Zygote |
|:--|--:|--:|--:|
| Black and Scholes | 17.3 μs | 12.9 μs | 64.2 μs |
| Lognormal mixture | 66.2 μs | 62.7 μs | 240 μs |
| Shifted lognormal mixture | 67.8 μs | 58.5 μs | 283 μs |

- **Mooncake and Zygote** gain from the rules of whole broadcasts of FinancialToolbox 0.8.4: Mooncake is the fastest,
  about 4–5.5 times the price. **ForwardDiff** is unchanged: dual numbers take FinancialToolbox's scalar path
  (rcalxrc08/FinancialToolbox.jl#100); with few parameters it stays close to Mooncake.
- **Zygote** is 4–5 times slower than Mooncake. Its cost is the plumbing around the formulas: `to_mode`, the curve
  integrals, `set_parameters!` (rcalxrc08/FinancialMonteCarlo.jl#80).

The CI runs the same suite on every push (the `Benchmark` workflow, results as an artifact), for trends only: shared
runners are noisy.
