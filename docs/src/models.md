```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide 01</span> The formulas and why they hold</p>
```

# Models

```@raw html
<p class="fc-page-lede">The models with a closed form, the formula each one uses, and a theorem checked when this site
is built.</p>
<div class="fc-meta"><span>Black–Scholes</span><span>lognormal mixtures</span><span>shifted models</span><span class="is-live">checked at build time</span></div>
<nav class="fc-toc">
<a href="#Black-and-Scholes"><b>01</b>Black and Scholes</a>
<a href="#The-shifted-lognormal-mixture"><b>02</b>The shifted lognormal mixture</a>
<a href="#No-static-arbitrage"><b>03</b>No static arbitrage</a>
<a href="#Rates-and-dividends"><b>04</b>Rates and dividends</a>
</nav>
</div>
```

## Black and Scholes

`BlackScholesProcess(σ)` is priced by FinancialToolbox's `blsprice(S0, K, r, T, σ, d, isCall)`, with everything but the
strike fixed once per maturity in a `BlackScholesKernel`. The formula and its derivatives (the Greeks, with their
ChainRules rules) are documented in [FinancialToolbox.jl](https://rcalxrc08.github.io/FinancialToolbox.jl/pricing/).

## The shifted lognormal mixture

The spot is a deterministic shift plus a process ``A`` whose law at each time is a mixture of lognormals:

```math
S_t = \alpha\, S_0\, e^{(r - d) t} + A_t, \qquad A_0 = (1 - \alpha) S_0,
\qquad A_T \sim \sum_{j=1}^{n} w_j\, A_0\, e^{(r - d - \eta_j^2 / 2) T + \eta_j \sqrt{T} Z},
```

with ``Z`` standard normal, volatilities ``\eta_j > 0`` and weights ``w_j = \lambda_j`` for ``j < n``,
``w_n = 1 - \sum_{j<n} \lambda_j``. In FinancialMonteCarlo it is `ShiftedProcess(LogNormalMixture(η, λ), α)`, the
``n`` volatilities and the ``n - 1`` free weights as tuples and the shift ``\alpha < 1``. `LogNormalMixture` alone is
the mixture with no shift, and `ShiftedProcess(BlackScholesProcess(σ), α)` the displaced diffusion, a mixture of one
component. Brigo and Mercurio show that a local volatility ``\sigma(t, A_t)`` exists for which ``A`` has exactly these
marginals: the model is a diffusion, and FinancialMonteCarlo simulates it, so its Monte Carlo prices of European
options converge to the closed form (FinancialCalibrator's documentation checks Dupire's formula on it).

A European option on ``S`` is an option on ``A`` struck at ``\kappa = K - \alpha F_T``, ``F_T = S_0 e^{(r - d) T}``,
and the mixture passes through the expectation: its price is the mixture of Black prices,

```math
C(K, T) = \sum_{j=1}^{n} w_j\, C_{\text{black}}\!\left((1 - \alpha) F_T, \kappa, r, T, \eta_j\right),
```

and the same for a put. For ``\kappa \le 0`` (a positive shift and a strike below it) the call is always exercised,
``C = e^{-rT}(F_T - K)``, and the put is worthless. The kernel computes the shift, the forward and the weights once
per maturity, then one `blkprice` per component and strike; the number of components is a type parameter, so the sum
is unrolled at compile time.

## No static arbitrage

By Breeden and Litzenberger, the risk-neutral density of ``S_T`` at ``K`` is the second derivative of the call price in
the strike:

```math
p_{S_T}(K) = e^{rT}\, \frac{\partial^2 C}{\partial K^2}(K, T).
```

Applied to the closed form above it must give the mixture of the lognormal densities ``p_j`` of the components of
``A_T`` at ``\kappa = K - \alpha F_T``, a nonnegative density that integrates to one: the prices are decreasing and
convex in the strike, for every parameter, and the model is free of static arbitrage with no constraint beyond the
signs of ``\eta`` and ``\lambda``. This site checks it when it is built: the mixture of FinancialToolbox's `blkprice` is
traced with a symbolic strike by [Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl), its price checked
against `pricer` with `AnalyticMethod`, and differentiated twice exactly. For volatilities 15% and 35%, weights 0.6 and
0.4, shift ``\alpha = -0.2``, ``r = 2\%``, ``d = 1\%``, ``T = 1``:

```@eval
Main.DocumentationFormulas.breeden_litzenberger_check()
```

## Rates and dividends

The rate and the dividend are curves (FinancialMonteCarlo's `ZeroRate` and `Underlying`): the closed forms use their
flat equivalents over the maturity, ``r = \frac{1}{T}\int_0^T r_s\, ds`` and likewise ``d``, which is exact for European
options. `strike_pricer(model, und, zero_rate, T, K)` returns the price of one maturity as a function of the strike,
with these rates fixed, for a caller that loops over the strikes itself: the prices of the kernel, within a few ulps
of those of `pricer` on host arrays, where Black and Scholes and the mixtures broadcast FinancialToolbox's `blsprice`
and `blkprice` themselves, so that they vectorize (the mixtures from 32 strikes on: below, the broadcasts cost more to
differentiate than they save).
