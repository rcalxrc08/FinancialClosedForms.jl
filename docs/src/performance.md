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
1.13.4, 2026-12-11, FinancialClosedForms 0.1.4 (#5) with FinancialToolbox 0.8.4. A smile has strikes from 60 to 160 (one strike: at the money), calls
above the forward and puts below; the mixtures have three components.

## Prices of a smile

| Model | Type | 1 strike | 100 strikes | 1000 strikes |
|:--|:--|--:|--:|--:|
| Black and Scholes | Float64 | 400 ns | 4.1 μs | 41.3 μs |
| Black and Scholes | Float32 | 300 ns | 1.9 μs | 14.0 μs |
| Lognormal mixture | Float64 | 400 ns | 13.3 μs | 144 μs |
| Lognormal mixture | Float32 | 400 ns | 6.4 μs | 50.4 μs |
| Shifted lognormal mixture | Float64 | 400 ns | 12.8 μs | 149 μs |
| Shifted lognormal mixture | Float32 | 400 ns | 6.4 μs | 50.5 μs |
| `blsprice` broadcast (reference) | Float64 | 400 ns | 4.3 μs | 41.0 μs |
| `blsprice` broadcast (reference) | Float32 | 400 ns | 2.0 μs | 14.5 μs |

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
- **Float32** is 2.9–3.0× faster than Float64 on long smiles: its vectors hold twice the numbers.

## Gradient of a smile

The gradient of a weighted sum of 100 prices with respect to the parameters of the model and the spot, in Float64:

| Model | ForwardDiff | Mooncake | Zygote |
|:--|--:|--:|--:|
| Black and Scholes | 20.3 μs | 15.6 μs | 76.3 μs |
| Lognormal mixture | 81.4 μs | 68.9 μs | 306 μs |
| Shifted lognormal mixture | 83.8 μs | 68.4 μs | 313 μs |

- **Mooncake and Zygote** gain from the rules of whole broadcasts of FinancialToolbox 0.8.4: Mooncake is the fastest,
  about 4–5 times the price. **ForwardDiff** is unchanged: dual numbers take FinancialToolbox's scalar path
  (rcalxrc08/FinancialToolbox.jl#100); with few parameters it stays close to Mooncake.
- **Zygote** is 4–5 times slower than Mooncake. Its cost is the plumbing around the formulas: `to_mode`, the curve
  integrals, `set_parameters!` (rcalxrc08/FinancialMonteCarlo.jl#80).

Every pull request compares the same suite with the released code on `master`
([AirspeedVelocity.jl](https://github.com/MilesCranmer/AirspeedVelocity.jl), the `Benchmark` workflow). Shared runners are noisy: a large ratio is
measured again before it is believed.
