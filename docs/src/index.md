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
<pre class="fc-hero-code"><code><span class="k">mixture</span> = LogNormalMixture((0.12, 0.35), (0.6,))
<span class="k">model</span> = ShiftedProcess(mixture, -0.3)
<span class="k">method</span> = AnalyticMethod()  <span class="c"># or a Monte Carlo</span>
pricer(model, und, rate, method, smile)</code></pre>
</div>
<figure class="fc-hero-figure">
<img src="assets/figures/smiles-dark.svg" alt="Implied volatility of the closed-form prices of Black and Scholes and of the shifted lognormal mixture for three shifts">
<img src="assets/figures/smiles-light.svg" alt="Implied volatility of the closed-form prices of Black and Scholes and of the shifted lognormal mixture for three shifts">
<figcaption>The smiles of the closed forms, computed with the package when this site was built: the mixture gives the convexity, the shift the skew.</figcaption>
</figure>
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

und = Underlying(100.0, 0.01)   # spot and dividend yield
# volatilities, weights, shift
model = ShiftedProcess(LogNormalMixture((0.12, 0.35), (0.6,)), -0.3)
smile = EuropeanOptionSmile(1.0, [80.0, 100.0, 120.0], [false, true, true])

exact = pricer(model, und, ZeroRate(0.02), AnalyticMethod(), smile)
paths = MonteCarloConfiguration(2^14, 50; sampling = SobolMC())
simulated = pricer(model, und, ZeroRate(0.02), paths, smile)
[exact simulated]
```

Code that prices through FinancialMonteCarlo's plans (`init`, `solve`, `with_model`, `with_market`), such as a calibration
with FinancialCalibrator, takes `AnalyticMethod` like any other method. A closed form has nothing worth keeping
between two calls, so `solve` costs what `pricer` does and gives the same prices:

```@example home
plan = init(AnalyticMethod(), model, und, ZeroRate(0.02))
solve(plan, smile) == exact
```

A surface, the smiles of several maturities, is priced in one broadcast, and a cash-or-nothing option, which pays 1, by the same method:

```@example home
surface = EuropeanOptionSurface([0.5, 1.0], [[90.0, 110.0], [80.0, 100.0, 120.0]], [[false, true], [false, true, true]])
solve(plan, surface)
```

```@example home
solve(plan, BinaryEuropeanOption(1.0, 100.0))
```

## The mathematics in short

A European option under Black and Scholes has the price of Black's formula. If the law of the spot at the maturity is a mixture of lognormal laws with weights ``w_j``, the expectation of the payoff is the mixture of the expectations. With a
shift ``\alpha F_T`` of the spot, ``F_T = S_0 e^{(r - d) T}``,

```math
C(T, K) = \sum_{j=1}^n w_j\, C_{\text{black}}\!\left((1 - \alpha) F_T,\, K - \alpha F_T,\, r,\, T,\, \eta_j\right).
```

The implied volatility near the money, for a short maturity, is

```math
\sigma(T, K) \approx (1 - \alpha)\, m + \frac{\alpha\, m}{2}\, x + \frac{1}{1 - \alpha} \left(\sum_j \frac{w_j}{\eta_j} - \frac1m\right) \frac{x^2}{2T},
\qquad m = \sum_j w_j \eta_j, \quad x = \log\frac{K}{F_T} :
```

the mean volatility gives the level, the shift the skew, the spread of the volatilities the convexity. [The lognormal mixture](mixture.md) proves both formulas, the absence of static arbitrage and the local volatility of Brigo and Mercurio
that FinancialMonteCarlo.jl simulates, and checks them with the package.

## Models

| Model | FinancialMonteCarlo process | Formula |
|:--|:--|:--|
| Black and Scholes | `BlackScholesProcess(σ)` | `blsprice` |
| Lognormal mixture | `LogNormalMixture(η, λ)` | ``\sum_j w_j\, C_{\text{black}}(F, K, \eta_j)`` |
| Displaced diffusion | `ShiftedProcess(BlackScholesProcess(σ), α)` | Black on the shifted forward and strike |
| Shifted lognormal mixture (Brigo–Mercurio) | `ShiftedProcess(LogNormalMixture(η, λ), α)` | the mixture on the shifted forward and strike |

The next models are listed in [issue #2](https://github.com/rcalxrc08/FinancialClosedForms.jl/issues/2).

## What it does

`AnalyticMethod` is a method of FinancialMonteCarlo.jl's `pricer` interface. The same call prices a model by Monte Carlo or, with [FinancialFFT.jl](https://rcalxrc08.github.io/FinancialFFT.jl/), by Fourier methods, so a caller such as
[FinancialCalibrator.jl](https://rcalxrc08.github.io/FinancialCalibrator.jl/) changes method and nothing else, and the numerical methods have exact prices to be tested against.

- **Exact**: the formulas are FinancialToolbox's `blsprice` and `blkprice`, with no quadrature and no simulation. A smile of 100 strikes of a mixture of three components takes about 12 μs on a laptop.
- **Generic**: `Float32` in, `Float32` out. Dual numbers, Taylor series and traced Reactant numbers go through the same code.
- **Differentiable**: ForwardDiff, Zygote, Mooncake and Enzyme, on the host and on the GPU.
- **On the GPU**: a smile is one broadcast over its strikes, in `CudaMode`.
- **Extensible**: a new closed form is one method for its model.

```@raw html
<div class="fc-next">
<a href="models/"><b>Models</b><span>The formula of each model, its parameters, rates and dividends.</span></a>
<a href="mixture/"><b>The lognormal mixture</b><span>The theory: price, dynamics, arbitrage, and what each parameter does to the smile.</span></a>
<a href="adding_a_model/"><b>Adding a model</b><span>One method, and the rules that keep it differentiable everywhere.</span></a>
<a href="api/"><b>API reference</b><span>Every documented name.</span></a>
</div>
```
