# Add a model

A model with a formula needs one method. The prices of options, smiles and surfaces, the derivatives and the GPU then work at once.

## The method to write

`FinancialClosedForms.analytic_kernel(model, S0, r, d, T)` returns an object that you call with a strike and a flag, `true` for a call. It holds all that does not depend on the strike. `r` and `d` are the averages of the rate and the dividend up to `T`.

This is the one of Black–Scholes:

```julia
struct BlackScholesKernel{S, R, D, T_, Σ} <: AnalyticKernel
    S0::S
    r::R
    d::D
    T::T_
    σ::Σ
end
(k::BlackScholesKernel)(K, isCall) = blsprice(k.S0, K, k.r, k.T, k.σ, k.d, isCall)
analytic_kernel(model::BlackScholesProcess, S0, r, d, T) = BlackScholesKernel(S0, r, d, T, model.σ)
```

The formula itself comes from FinancialToolbox.jl. If yours is not there, add it there first.

For options that pay 1 add a method for `BinaryKernel{<:MyKernel}`, unless your model uses one of the two kernels of the package.

## Rules that keep it differentiable everywhere

- **No `if` on the flag or on a value.** Write `isCall * x`, or `ifelse(condition, a, b)` with both sides finite. An `if` makes the gradient of Zygote slow
- **A type parameter for each field**, and only numbers, tuples of numbers or another kernel as fields. The GPU and the rules for Mooncake and Enzyme need it
- **No arrays.** A GPU kernel cannot create them
- **No `map` over tuples and no `oftype`.** Zygote cannot find the types of their derivatives, and the whole gradient gets slow. The mixtures use a function that is unrolled by the compiler
- **Check the arguments in `analytic_kernel`**, in a function of its own marked `ChainRulesCore.@non_differentiable`

## Faster long smiles

The object above is called once for each strike. If the price is a formula of FinancialToolbox.jl, a broadcast of that formula over all the strikes is faster from about 30 strikes on. Add it as a method of `FinancialClosedForms.analytic_prices(PT, kernel, smile::HostSmile)`, and return `as_prices(PT, prices)`. Put the choice between the two in a function with a rule of ChainRules, or Zygote becomes slow.

## Check it

Compare the prices with a simulation of the same model, or with FinancialFFT.jl, and the derivatives with ForwardDiff. The tests of the package show how: `test/runtests.jl` on the CPU, and `test/cuda/` on a GPU.
