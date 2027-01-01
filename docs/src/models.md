# Choose a model

Four models have a formula. They are built with the types of FinancialMonteCarlo.jl:

- **One volatility for every strike**: [Black–Scholes](#Black–Scholes), `BlackScholesProcess(σ)`
- **A smile that is symmetric**: a [lognormal mixture](#Lognormal-mixture), `LogNormalMixture(η, λ)`
- **A volatility that falls or rises with the strike**: [Black–Scholes with a shift](#A-shift), `ShiftedProcess(BlackScholesProcess(σ), α)`
- **Both**: a [lognormal mixture with a shift](#A-shift), `ShiftedProcess(LogNormalMixture(η, λ), α)`

```@example models
using FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox

und, rate = Underlying(100.0), ZeroRate(0.02)
strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
calls = EuropeanOptionSmile(1.0, strikes, fill(true, 5))
function volatilities(model)
    prices = pricer(model, und, rate, AnalyticMethod(), calls)
    return blsimpv.(100.0, strikes, 0.02, 1.0, prices, 0.0)
end
volatilities(BlackScholesProcess(0.2))
```

## Black–Scholes

The price is that of `blsprice` in [FinancialToolbox.jl](https://rcalxrc08.github.io/FinancialToolbox.jl/pricing/).

## Lognormal mixture

The volatility is one of ``\eta_1, \dots, \eta_n``, with weights ``w_1, \dots, w_n``. A price is the average of the Black–Scholes prices with these weights:

```math
C(T, K) = \sum_{j=1}^n w_j\, C_{\text{black}}\!\left(F_T,\, K,\, r,\, T,\, \eta_j\right), \qquad F_T = S_0 e^{(r - d) T} .
```

Give the volatilities, and the weights without the last one, which is the rest to 1:

```@example models
mixture = LogNormalMixture((0.12, 0.35), (0.6,))   # weights 0.6 and 0.4
volatilities(mixture)
```

The mean of the volatilities sets the level of the smile, and the distance between them how much it bends. Any positive volatilities and weights give prices without arbitrage ([proof](mixture.md#No-static-arbitrage)).

## A shift

A part ``\alpha`` of the forward does not move, and the model describes the rest. With ``\kappa = K - \alpha F_T``:

```math
C(T, K) = \sum_{j=1}^n w_j\, C_{\text{black}}\!\left((1 - \alpha) F_T,\, \kappa,\, r,\, T,\, \eta_j\right) \qquad (\kappa > 0) .
```

A negative ``\alpha`` gives low strikes the higher volatility, as in equities:

```@example models
volatilities(ShiftedProcess(mixture, -0.3))
```

The shift must be below 1. With a negative one the price of the asset can fall below zero, with a small probability. With a positive one it stays above ``\alpha F_T``: a call with a lower strike is always exercised, and a put is worth nothing.

## Options that pay 1

[`BinaryEuropeanOption`](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/manual/payoffs/#European-options) and its smiles have a formula in all the models:

```@example models
pricer(mixture, und, rate, AnalyticMethod(), BinaryEuropeanOption(1.0, 100.0))
```

## Rates and dividends that change in time

Curves work as in FinancialMonteCarlo.jl. A European option depends only on their averages up to its maturity, so the price is exact:

```@example models
curve = ZeroRate(ImpliedCurve([0.01, 0.02], [0.5, 1.0]))
pricer(mixture, und, curve, AnalyticMethod(), EuropeanOption(1.0, 100.0))
```

## Many strikes in a loop of your own

[`FinancialClosedForms.strike_pricer`](@ref) gives the price at one maturity as a function of the strike, with the rates already computed:

```@example models
price = FinancialClosedForms.strike_pricer(mixture, und, rate, 1.0, Float64)
price(100.0, true), price(110.0, true)   # strike, call
```

If your strikes are in a vector, pass a smile to `pricer`, which is faster.

## A model that is not here

[Add a model](adding_a_model.md) if it has a formula. [FinancialFFT.jl](https://rcalxrc08.github.io/FinancialFFT.jl/) prices Heston and the models with jumps.
