```@raw html
<div class="fc-hero fc-hero-wide">
<div class="fc-hero-text">
```

# Option prices that have a formula

```@raw html
<p class="fc-lede">FinancialClosedForms.jl gives the exact price of a European option in the models that have one: Black–Scholes, lognormal mixtures, and both with a shift. It is a method for the <code>pricer</code> of FinancialMonteCarlo.jl, so it takes the place of a simulation without another change in your code.</p>
<nav class="fc-cta" aria-label="Start here">
<a class="fc-btn fc-btn-primary" href="models/">Choose a model</a>
<a class="fc-btn" href="https://github.com/rcalxrc08/FinancialClosedForms.jl">View the source on GitHub</a>
</nav>
</div>
<div class="fc-pair">
<div class="fc-pair-code">
```

```@example home
using FinancialClosedForms, FinancialMonteCarlo
using FinancialToolbox

# an asset, a rate, and a smile of 46 options
S, d, r, T = 100.0, 0.01, 0.02, 1.0
und, rate = Underlying(S, d), ZeroRate(r)
strikes = collect(60.0:2.0:150.0)
is_call = strikes .> S
smile = EuropeanOptionSmile(T, strikes, is_call)

# volatility of 12% or 35%, with weights 60% and 40%
mixture = LogNormalMixture((0.12, 0.35), (0.6,))

# the implied volatilities of the model with a shift
function volatilities(shift)
    model = ShiftedProcess(mixture, shift)
    prices = pricer(model, und, rate, AnalyticMethod(), smile)
    return blsimpv.(S, strikes, r, T, prices, d, is_call)
end
shifts = [-0.3, 0.0, 0.3]
smiles = volatilities.(shifts)
extrema.(smiles)
```

```@raw html
</div>
<figure class="fc-pair-figure">
<img src="assets/figures/hero-dark.svg" width="960" height="720" alt="Three smiles of implied volatility by strike. With a negative shift low strikes have the higher volatility, with a positive one high strikes do.">
<img src="assets/figures/hero-light.svg" width="960" height="720" alt="Three smiles of implied volatility by strike. With a negative shift low strikes have the higher volatility, with a positive one high strikes do.">
<figcaption>The same mixture with three shifts. The two volatilities bend the smile, and the shift tilts it. An equity index looks like the line with the negative shift.</figcaption>
</figure>
</div>
</div>
```

The code on this page runs each time the site is built, and the picture shows its result.

## Install

You need Julia 1.11 or later. The package is in a registry of its own, which you add once. Type `]` in the Julia prompt, then:

```julia-repl
pkg> registry add https://github.com/rcalxrc08/LocalRegistry.git
pkg> add FinancialClosedForms FinancialMonteCarlo
```

## What it does

### The exact price, with the same call as a simulation

Only the method changes. This is a smile of three options, by formula and by simulation:

```@example home
model = ShiftedProcess(mixture, -0.3)
three = EuropeanOptionSmile(T, [80.0, 100.0, 120.0], [false, true, true])
mc = MonteCarloConfiguration(2^14, 50; sampling = SobolMC())
[pricer(model, und, rate, AnalyticMethod(), three) pricer(model, und, rate, mc, three)]
```

So you can test a simulation against the formula, and then price with it a contract that has none.

### A whole surface, and options that pay 1

A surface has many maturities, and is priced in one call. An option that pays 1 if it ends in the money has a formula too:

```@example home
flags = [[false, true], [false, true]]
surface = EuropeanOptionSurface([0.5, 1.0], [[90.0, 110.0], [80.0, 120.0]], flags)
pricer(model, und, rate, AnalyticMethod(), surface)
```

```@example home
pricer(model, und, rate, AnalyticMethod(), BinaryEuropeanOption(T, 100.0))
```

### Made for a calibration

A formula has no noise, so an optimizer can follow it to the last digit. The prices can be differentiated in every parameter and in the market, with ForwardDiff, Zygote, Mooncake or Enzyme, on a CPU and on a GPU. [FinancialCalibrator.jl](https://rcalxrc08.github.io/FinancialCalibrator.jl/) takes `AnalyticMethod()` as its pricing method. [Derivatives, Float32 and GPUs](performance.md) helps you choose.

## Is it for you?

It is, if you price European or binary options and a smile with few parameters is enough: for a few maturities that are close, or one at a time. [The lognormal mixture](mixture.md#The-limit-of-the-model:-the-term-structure) says why one mixture does not fit a whole surface.

For Heston and the models with jumps use [FinancialFFT.jl](https://rcalxrc08.github.io/FinancialFFT.jl/). For other contracts use [FinancialMonteCarlo.jl](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/). If you want only the Black–Scholes formula, [FinancialToolbox.jl](https://rcalxrc08.github.io/FinancialToolbox.jl/) has it without the types of this package.

## Where to go next

- To write your model: [Choose a model](models.md)
- To know what each parameter does, with the proofs: [The lognormal mixture](mixture.md)
- With a formula of your own: [Add a model](adding_a_model.md)
