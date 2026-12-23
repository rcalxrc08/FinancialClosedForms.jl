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

Median times of `benchmark/docs_tables.jl` (BenchmarkTools, 0.5 s per case) on a laptop: Intel i7-8550U, Julia
1.13.4, 2026-12-24, FinancialClosedForms 0.1.6 with FinancialToolbox 0.8.11. A smile has strikes from 60 to 160 (one strike: at the money), calls
above the forward and puts below; the mixtures have three components.

## Prices of a smile

| Model | Type | 1 strike | 100 strikes | 1000 strikes |
|:--|:--|--:|--:|--:|
| Black and Scholes | Float64 | 273 ns | 3.6 μs | 33.1 μs |
| Black and Scholes | Float32 | 228 ns | 1.6 μs | 12.4 μs |
| Lognormal mixture | Float64 | 333 ns | 11.2 μs | 119 μs |
| Lognormal mixture | Float32 | 348 ns | 7.8 μs | 48.5 μs |
| Shifted lognormal mixture | Float64 | 338 ns | 11.6 μs | 121 μs |
| Shifted lognormal mixture | Float32 | 303 ns | 7.7 μs | 43.8 μs |
| `blsprice` broadcast (reference) | Float64 | 262 ns | 3.7 μs | 34.1 μs |
| `blsprice` broadcast (reference) | Float32 | 226 ns | 1.6 μs | 12.4 μs |

- **A smile is a broadcast of FinancialToolbox's formulas:** on host arrays, Black and Scholes broadcasts `blsprice` and
  a mixture one `blkprice` per component, which FinancialToolbox 0.8.4 vectorizes (#3, D-004). Against 0.1.2, which
  broadcast the kernel (one scalar call per strike), 1000 strikes take 4.0× less time in Float64 and 7.7× less in
  Float32 for Black and Scholes, 2.6× and 6.2× for the mixtures (measured against 0.1.2 in one session, before these
  tables); Black and Scholes through `pricer` costs what the `blsprice` broadcast written by hand costs.
- **Short smiles:** the broadcast has a fixed cost (a validity pass, a few arrays per component), so a smile of one
  strike costs Black and Scholes about twice what the kernel cost in 0.1.2; from 5 strikes the broadcast is faster. A mixture
  broadcasts its formulas from 32 strikes on and its kernel below (#5): its dozen broadcasts each have a fixed cost
  under reverse-mode AD, which on small smiles outweighed the vectorization (on 16 strikes the kernel's Zygote gradient
  takes half the time, Mooncake's three quarters), while from 32 strikes the broadcasts price 2.6× faster and Enzyme's
  gradient is 2.4× faster. A single `EuropeanOption` keeps the kernel.
- **Float32** is 2.5–2.8× faster than Float64 on long smiles: its vectors hold twice the numbers.

## Gradient of a smile

The gradient of a weighted sum of 100 prices with respect to the parameters of the model and the spot, in Float64:

| Model | ForwardDiff | Mooncake | Zygote |
|:--|--:|--:|--:|
| Black and Scholes | 7.5 μs | 12.6 μs | 50.2 μs |
| Lognormal mixture | 35.3 μs | 60.5 μs | 179 μs |
| Shifted lognormal mixture | 38.7 μs | 58.9 μs | 142 μs |

- **ForwardDiff** is the fastest with these few parameters (2 to 7), 2–3 times the price: since FinancialToolbox 0.8.5 dual numbers take the
  vectorized broadcasts too (rcalxrc08/FinancialToolbox.jl#100). These gradients take 2.2–2.7 times less than on 2026-12-11, before it; the
  prices, whose code is the same, took 1.2 times less in this measurement, so about that much is the machine.
- **Mooncake** takes 3.5–5.5 times the price, through the rules of whole broadcasts of FinancialToolbox: a cost that does not grow with the
  number of parameters.
- **Zygote** is 2.4–4 times slower than Mooncake. Its cost is the plumbing around the formulas: `to_mode`, the curve
  integrals, `set_parameters!` (rcalxrc08/FinancialMonteCarlo.jl#80).

Every pull request compares the same suite with the released code on `master`
([AirspeedVelocity.jl](https://github.com/MilesCranmer/AirspeedVelocity.jl), the `Benchmark` workflow). Shared runners are noisy: a large ratio is
measured again before it is believed.
