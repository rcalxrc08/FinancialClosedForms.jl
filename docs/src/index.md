```@raw html
<div class="fc-hero">
<div class="fc-hero-text">
<p class="fc-eyebrow">FinancialClosedForms.jl</p>
```

# Exact Option Prices behind the Pricer Interface

```@raw html
<p class="fc-lede">Closed-form prices of European options, through the same <code>pricer</code> call as Monte Carlo and
Fourier methods: generic in the number type, differentiable by every AD backend, on the GPU in one broadcast.</p>
<nav class="fc-cta">
<a class="fc-btn fc-btn-primary" href="#Quick-start">Get Started <span aria-hidden="true">→</span></a>
<a class="fc-btn" href="https://github.com/rcalxrc08/FinancialClosedForms.jl">View on GitHub</a>
</nav>
<pre class="fc-hero-code"><code><span class="k">model</span> = ShiftedProcess(LogNormalMixture((0.12, 0.35), (0.6,)), -0.3)
pricer(model, und, ZeroRate(0.01), AnalyticMethod(), smile)              <span class="c"># exact</span>
pricer(model, und, ZeroRate(0.01), MonteCarloConfiguration(2^14, 50), smile) <span class="c"># simulated</span></code></pre>
</div>
<figure class="fc-hero-figure">
<img src="assets/figures/smiles-dark.svg" alt="Implied volatility of the closed-form prices of Black and Scholes and of the shifted lognormal mixture for three shifts">
<img src="assets/figures/smiles-light.svg" alt="Implied volatility of the closed-form prices of Black and Scholes and of the shifted lognormal mixture for three shifts">
<figcaption>The smiles of the closed forms, computed with the package when this site was built: the mixture gives the convexity, the shift the skew.</figcaption>
</figure>
</div>
```

## What it does

```@raw html
<p class="fc-section-lede">A model with a closed form is priced exactly by <code>AnalyticMethod</code>, a method of
<a href="https://github.com/rcalxrc08/FinancialMonteCarlo.jl">FinancialMonteCarlo.jl</a>'s <code>pricer</code>
interface. The same call prices the model by Monte Carlo or, with
<a href="https://github.com/rcalxrc08/FinancialFFT.jl">FinancialFFT.jl</a>, by Fourier methods: a caller such as
<a href="https://rcalxrc08.github.io/FinancialCalibrator.jl/">FinancialCalibrator.jl</a> switches between them by the
method only, and the numerical methods have exact references to test against.</p>
<div class="fc-grid fc-grid-3">
<div class="fc-card"><span class="fc-card-k is-blue">Exact</span><p>The formulas are FinancialToolbox's <code>blsprice</code> and <code>blkprice</code>: no quadrature, no truncation, no simulation. A smile of 100 strikes of a three-component mixture prices in about 30 μs on a laptop.</p></div>
<div class="fc-card"><span class="fc-card-k">Generic</span><p>Float32 in, Float32 out; dual numbers, Taylor series and traced Reactant numbers go through the same code.</p></div>
<div class="fc-card"><span class="fc-card-k is-amber">Differentiable</span><p>ForwardDiff, Zygote, Mooncake and Enzyme, on the host and on the GPU. The kernels are straight-line code, so Zygote's pullback is inferred.</p></div>
<div class="fc-card"><span class="fc-card-k is-blue">On the GPU</span><p>A smile is one broadcast of an isbits kernel over its strikes, one thread per strike, in <code>CudaMode</code>.</p></div>
<div class="fc-card"><span class="fc-card-k">Consistent with the simulation</span><p>FinancialMonteCarlo simulates the Brigo–Mercurio local volatility of the mixture, whose European prices are these closed forms.</p></div>
<div class="fc-card"><span class="fc-card-k is-amber">Extensible</span><p>A new closed form is two methods for its model: see <a href="adding_a_model/">Adding a model</a>.</p></div>
</div>
```

## Quick start

The package is registered in a private registry, next to the packages it works with:

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/rcalxrc08/LocalRegistry.git")
Pkg.add(["FinancialClosedForms", "FinancialMonteCarlo"])
```

A smile of the shifted lognormal mixture, priced exactly and by Monte Carlo:

```@example home
using FinancialClosedForms, FinancialMonteCarlo

und = Underlying(100.0, 0.01)                                         # spot and dividend yield
model = ShiftedProcess(LogNormalMixture((0.12, 0.35), (0.6,)), -0.3)  # volatilities, weights, shift
smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, [80.0, 100.0, 120.0], [false, true, true])

exact = pricer(model, und, ZeroRate(0.02), AnalyticMethod(), smile)
simulated = pricer(model, und, ZeroRate(0.02), MonteCarloConfiguration(2^14, 50; sampling = FinancialMonteCarlo.SobolMC()), smile)
(exact = exact, simulated = simulated)
```

Code that prices through FinancialMonteCarlo's plans (`init`, `solve`, `with_model`, `with_market`), such as a calibration
with FinancialCalibrator, takes `AnalyticMethod` like any other method. A closed form has nothing worth keeping
between two calls, so `solve` costs what `pricer` does and gives the same prices:

```@example home
plan = init(AnalyticMethod(), model, und, ZeroRate(0.02))
solve(plan, smile) == exact
```

## Models

| Model | FinancialMonteCarlo process | Formula |
|:--|:--|:--|
| Black and Scholes | `BlackScholesProcess(σ)` | `blsprice` |
| Lognormal mixture | `LogNormalMixture(η, λ)` | ``\sum_j w_j\, C_{\text{black}}(F, K, \eta_j)`` |
| Displaced diffusion | `ShiftedProcess(BlackScholesProcess(σ), α)` | Black on the shifted forward and strike |
| Shifted lognormal mixture (Brigo–Mercurio) | `ShiftedProcess(LogNormalMixture(η, λ), α)` | the mixture on the shifted forward and strike |

The formulas and the results behind them are in [Models](models.md); the next models are listed in
[issue #2](https://github.com/rcalxrc08/FinancialClosedForms.jl/issues/2).
