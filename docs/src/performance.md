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
1.13.4, 2026-12-08, FinancialClosedForms 0.1.1. A smile has strikes from 60 to 160 (one strike: at the money), calls
above the forward and puts below; the mixtures have three components.

## Prices of a smile

| Model | Type | 1 strike | 100 strikes | 1000 strikes |
|:--|:--|--:|--:|--:|
| Black and Scholes | Float64 | 145 ns | 15.2 μs | 138 μs |
| Black and Scholes | Float32 | 150 ns | 11.4 μs | 117 μs |
| Lognormal mixture | Float64 | 318 ns | 33.2 μs | 325 μs |
| Lognormal mixture | Float32 | 322 ns | 25.5 μs | 269 μs |
| Shifted lognormal mixture | Float64 | 313 ns | 30.5 μs | 326 μs |
| Shifted lognormal mixture | Float32 | 301 ns | 25.6 μs | 261 μs |
| `blsprice` broadcast (reference) | Float64 | 139 ns | 14.0 μs | 138 μs |
| `blsprice` broadcast (reference) | Float32 | 163 ns | 12.3 μs | 122 μs |

- **The interface costs nothing measurable:** Black and Scholes through `pricer` takes the time of the `blsprice`
  broadcast written by hand. Every call allocates only the vector of prices.
- **A mixture costs one Black price per component and strike:** three components take about 2.2–2.4 times Black and
  Scholes. The sum is unrolled, and the shift adds nothing.
- **Float32** is 10–25% faster on long smiles, from the cheaper special functions.

## Gradient of a smile

The gradient of a weighted sum of 100 prices with respect to the parameters of the model and the spot, in Float64:

| Model | ForwardDiff | Mooncake | Zygote |
|:--|--:|--:|--:|
| Black and Scholes | 18.6 μs | 33.7 μs | 93.9 μs |
| Lognormal mixture | 65.5 μs | 54.7 μs | 354 μs |
| Shifted lognormal mixture | 64.3 μs | 54.1 μs | 369 μs |

- **The price of the gradient:** ForwardDiff and Mooncake cost about 1.2–2.2 times the price. ForwardDiff wins with
  few parameters (Black and Scholes, 2 inputs); Mooncake, a reverse mode, wins on the mixtures (6–7 inputs).
- **Zygote** is about 6 times slower. Its cost is the plumbing around the kernel: `to_mode`, the curve integrals,
  `set_parameters!` (rcalxrc08/FinancialMonteCarlo.jl#80). The kernel's own pullback is inferred.

The CI runs the same suite on every push (the `Benchmark` workflow, results as an artifact), for trends only: shared
runners are noisy.
