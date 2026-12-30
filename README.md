# FinancialClosedForms.jl

[![CI](https://github.com/rcalxrc08/FinancialClosedForms.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rcalxrc08/FinancialClosedForms.jl/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-site-blue.svg)](https://rcalxrc08.github.io/FinancialClosedForms.jl/)
[![codecov](https://codecov.io/gh/rcalxrc08/FinancialClosedForms.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/rcalxrc08/FinancialClosedForms.jl)

Closed-form prices of European options behind the `pricer` interface of
[FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl): the same call prices a model by Monte
Carlo, by Fourier methods ([FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl)) or, when it has one, by
its closed form:

```julia
using FinancialClosedForms, FinancialMonteCarlo

und = Underlying(100.0, 0.02)                      # spot and dividend yield
model = ShiftedProcess(LogNormalMixture((0.2, 0.3), (0.6,)), -0.1)
smile = EuropeanOptionSmile(1.0, [80.0, 100.0, 120.0], [false, true, true])

pricer(model, und, ZeroRate(0.01), AnalyticMethod(), smile)                 # closed form
pricer(model, und, ZeroRate(0.01), MonteCarloConfiguration(2^14, 50), smile) # Monte Carlo of the same model

plan = init(AnalyticMethod(), model, und, ZeroRate(0.01))                   # the same as a plan of FinancialMonteCarlo
solve(plan, smile)
solve(plan, BinaryEuropeanOption(1.0, 100.0))                               # cash or nothing, pays 1
```

Models: Black and Scholes, lognormal mixtures, and both shifted (`ShiftedProcess(model, α)`: the displaced diffusion
and the shifted lognormal mixture of Brigo and Mercurio). The formulas come from
[FinancialToolbox.jl](https://github.com/rcalxrc08/FinancialToolbox.jl).

- Generic in the number type: Float32 in, Float32 out; dual numbers; traced Reactant numbers.
- Differentiable by ForwardDiff, Zygote, Mooncake and Enzyme.
- On the GPU: `AnalyticMethod(; mode = CudaMode())`, or strikes in a `CuArray`, price a smile in one
  broadcast, one thread per strike.

[FinancialCalibrator.jl](https://github.com/rcalxrc08/FinancialCalibrator.jl) calibrates with it.

## Installation

The package is registered in a private registry:

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/rcalxrc08/LocalRegistry.git")
Pkg.add("FinancialClosedForms")
```
