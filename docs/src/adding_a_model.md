```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide 02</span> Two methods per model</p>
```

# Adding a model

```@raw html
<p class="fc-page-lede">A new closed form is two methods for its model; the generic <code>pricer</code> does the
rest, on the host and on the device. The kernel is the code every AD backend differentiates, one strike at a time, so
it follows a few rules.</p>
<nav class="fc-toc">
<a href="#The-interface"><b>01</b>The interface</a>
<a href="#Rules-for-the-kernel"><b>02</b>Rules for the kernel</a>
<a href="#Checks"><b>03</b>Checks</a>
</nav>
</div>
```

## The interface

- `FinancialClosedForms.analytic_price_type(model)`: the number type of the prices, from the parameters of the model.
  It is used to allocate the prices, so it must be inferred: `pricer` is then inferred even when the kernel is not.
- `FinancialClosedForms.analytic_kernel(model, S0, r, d, T)`: a callable `(K, isCall) -> price` holding everything
  that does not depend on the strike, with `r` and `d` the flat rates over `T`. It is an isbits struct, so that a GPU
  broadcast captures it.
- Optional, when the price is FinancialToolbox's formulas: `FinancialClosedForms.analytic_prices(PT, kernel, smile::HostSmile)`,
  the broadcast of those formulas over `smile.K` and `smile.isCall` on host arrays, which FinancialToolbox ≥ 0.8.4
  vectorizes (the kernel is one scalar call per strike); its result goes through `as_prices(PT, prices)`. Each broadcast
  has a fixed cost under reverse-mode AD: when the formulas take more than one, time the gradients on small smiles too,
  and keep the kernel below the size where they win (the mixtures: `mixture_broadcasts`, from 32 strikes on).

For example, Black and Scholes:

```julia
analytic_price_type(model::BlackScholesProcess) = float(typeof(model.σ))

struct BlackScholesKernel{S, R, D, T_, Σ}
    S0::S
    r::R
    d::D
    T::T_
    σ::Σ
end
(k::BlackScholesKernel)(K, isCall) = blsprice(k.S0, K, k.r, k.T, k.σ, k.d, isCall)
analytic_kernel(model::BlackScholesProcess, S0, r, d, T) = BlackScholesKernel(S0, r, d, T, model.σ)
```

The formula itself comes from FinancialToolbox; a formula not there goes to FinancialToolbox first.

## Rules for the kernel

- **No branch**, neither on the call flag nor on a value. Calls and puts differ by a weight (`isCall * x` is exact,
  `false * Inf == 0`), and a case such as ``\kappa \le 0`` is a select, `ifelse(positive, a, b)`, whose discarded side
  is still finite. Mooncake and Enzyme compile a branch away; Zygote records it on its tape, and its gradient becomes
  type unstable.
- **Every step inferred under Zygote.** One construct whose pullback Zygote cannot infer makes the whole gradient
  dynamic. `sum(map(f, w, σ))` over tuples and `oftype(x, y)` were two of them: the mixture sums its components with a
  function unrolled at compile time and uses `promote`. Together they had made the gradient of a price about 30 times
  slower.
- **A type parameter per field.** On the device Zygote differentiates the fields of a broadcast callable by rebuilding it
  with dual numbers, which a field typed by a composite type such as `NTuple{N, V}` cannot hold.
- **Scalars and tuples, not arrays.** The kernel runs in a GPU thread, which cannot allocate, and reverse mode
  differentiates the indexing of an array element by element.
- **A stateless twin for Mooncake on the device.** Mooncake's CUDA broadcast refuses a callable with differentiable
  fields, so each kernel has a field-less callable taking its numbers as broadcast arguments (`MixturePrice`,
  `BlackScholesPrice`, through `stateless_prices`), which the extension's rule differentiates. A new kernel joins the
  `Union` of that rule.
- **Checks outside the formula.** A domain check goes in `analytic_kernel`, as a named function marked
  `ChainRulesCore.@non_differentiable` that throws from a `@noinline` function; the Reactant extension skips it on traced
  numbers.

## Checks

A new model is checked against FinancialToolbox where it has the formula, against FinancialFFT or FinancialMonteCarlo's
Monte Carlo of the same model, and for its derivatives against ForwardDiff (`test/runtests.jl`; the device in
`test/cuda/`, run by hand). It also gets a case in the benchmark suite and in [Performance](performance.md).
