```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> What has a closed form</p>
```

# Models

```@raw html
<p class="fc-page-lede">The models that <code>AnalyticMethod</code> prices, and the formula of each one.</p>
</div>
```

| Model | FinancialMonteCarlo process | Price of a call |
|:--|:--|:--|
| Black and Scholes | `BlackScholesProcess(σ)` | ``C_{\text{bs}}(S_0, K, r, T, \sigma, d)``, `blsprice` |
| Lognormal mixture | `LogNormalMixture(η, λ)` | ``\sum_j w_j\, C_{\text{black}}(F_T, K, r, T, \eta_j)`` |
| Displaced diffusion | `ShiftedProcess(BlackScholesProcess(σ), α)` | ``C_{\text{black}}((1 - \alpha) F_T, K - \alpha F_T, r, T, \sigma)`` |
| Shifted lognormal mixture | `ShiftedProcess(LogNormalMixture(η, λ), α)` | ``\sum_j w_j\, C_{\text{black}}((1 - \alpha) F_T, K - \alpha F_T, r, T, \eta_j)`` |

``F_T = S_0 e^{(r - d) T}`` is the forward, and the weights are ``w_j = \lambda_j`` for ``j < n`` and ``w_n = 1 - \sum_{j<n} \lambda_j``. A model that is not in the table needs one method: see [Adding a model](adding_a_model.md).

## Black and Scholes

`BlackScholesProcess(σ)` is priced by FinancialToolbox's `blsprice`, with everything but the strike fixed once per maturity in a `BlackScholesKernel`. The formula and its derivatives are documented in
[FinancialToolbox.jl](https://rcalxrc08.github.io/FinancialToolbox.jl/pricing/).

## Lognormal mixtures

The spot is a deterministic shift plus a process whose law is a mixture of lognormals, the model of Brigo and Mercurio. It has a smile, no static arbitrage for any parameters, and a price that is a sum of Black prices:

- the volatilities ``\eta_1, \dots, \eta_n > 0`` are the regimes, and the free weights ``\lambda_1, \dots, \lambda_{n-1}`` how likely they are: their spread makes the smile convex;
- the shift ``\alpha < 1`` gives the skew: with ``\alpha < 0`` the implied volatility falls with the strike.

```@example models
using FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox

mixture = ShiftedProcess(LogNormalMixture((0.12, 0.35), (0.6,)), -0.3)
strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
calls = EuropeanOptionSmile(1.0, strikes, fill(true, 5))
prices = pricer(mixture, Underlying(100.0), ZeroRate(0.02), AnalyticMethod(), calls)
blsimpv.(100.0, strikes, 0.02, 1.0, prices, 0.0)
```

For ``K \le \alpha F_T``, a strike that the spot cannot go below, the call is always exercised and costs ``e^{-rT}(F_T - K)``, and the put is worthless.

[The lognormal mixture](mixture.md) has the derivation of the price, the diffusion behind it, and what each parameter does to the smile, with the proofs. The kernel computes the shift, the forward and the weights once per maturity, then
one `blkprice` per component and strike. The number of components is a type parameter, so the sum is unrolled at compile time.

## Cash-or-nothing options

`BinaryEuropeanOption` and its smiles, which pay 1 in the money, have a closed form for every model of the table: the price of a call is ``-\partial C / \partial K``, a sum over the components of FinancialToolbox's `blsbin`.

```@example models
cash = BinaryEuropeanOption(1.0, 100.0, true)
pricer(mixture, Underlying(100.0), ZeroRate(0.02), AnalyticMethod(), cash)
```

## Rates and dividends

The rate and the dividend are curves (FinancialMonteCarlo's `ZeroRate` and `Underlying`). The closed forms use their flat equivalents over the maturity,

```math
r = \frac1T \int_0^T r_s\, ds, \qquad d = \frac1T \int_0^T d_s\, ds,
```

which is exact for European options: only the forward and the discount enter their price.

`strike_pricer(model, und, zero_rate, T, K)` returns the price of one maturity as a function of the strike, with these rates fixed, for a caller that loops over the strikes itself. Its prices are those of the kernel, within a few ulps of
those of `pricer`, which on host arrays broadcasts the formulas so that they vectorize.
