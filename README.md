# FinancialClosedForms.jl

[![CI](https://github.com/rcalxrc08/FinancialClosedForms.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rcalxrc08/FinancialClosedForms.jl/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-site-blue.svg)](https://rcalxrc08.github.io/FinancialClosedForms.jl/)
[![codecov](https://codecov.io/gh/rcalxrc08/FinancialClosedForms.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/rcalxrc08/FinancialClosedForms.jl)

FinancialClosedForms.jl gives the exact price of a European option in the models that have a formula: Black–Scholes, lognormal mixtures, and both with a shift. It is a method for the `pricer` of [FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl), so it takes the place of a simulation without another change in your code.

```julia
using FinancialClosedForms, FinancialMonteCarlo

und, rate = Underlying(100.0, 0.02), ZeroRate(0.01)                   # spot and dividend yield, rate
model = ShiftedProcess(LogNormalMixture((0.2, 0.3), (0.6,)), -0.1)    # two volatilities, a weight, a shift
smile = EuropeanOptionSmile(1.0, [80.0, 100.0, 120.0], [false, true, true])

pricer(model, und, rate, AnalyticMethod(), smile)                     # the formula
pricer(model, und, rate, MonteCarloConfiguration(2^14, 50), smile)    # a simulation of the same model
```

## Install

You need Julia 1.11 or later. The package is in a registry of its own, which you add once:

```julia-repl
pkg> registry add https://github.com/rcalxrc08/LocalRegistry.git
pkg> add FinancialClosedForms FinancialMonteCarlo
```

## What it does

- **Contracts:** European options and options that pay 1, alone, in a smile or in a surface
- **Models:** [Choose a model](https://rcalxrc08.github.io/FinancialClosedForms.jl/models/) says what each parameter does, and [The lognormal mixture](https://rcalxrc08.github.io/FinancialClosedForms.jl/mixture/) proves it
- **Derivatives:** in the parameters and in the market, with ForwardDiff, Zygote, Mooncake and Enzyme
- **Float32 and GPUs:** `AnalyticMethod(; mode = CudaMode())`, or strikes in a `CuArray`. [Derivatives, Float32 and GPUs](https://rcalxrc08.github.io/FinancialClosedForms.jl/performance/)
- **Your own formula**, with one method. [Add a model](https://rcalxrc08.github.io/FinancialClosedForms.jl/adding_a_model/)

[FinancialCalibrator.jl](https://github.com/rcalxrc08/FinancialCalibrator.jl) fits these models to implied volatilities. The formulas come from [FinancialToolbox.jl](https://github.com/rcalxrc08/FinancialToolbox.jl), and [FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl) prices Heston and the models with jumps.
