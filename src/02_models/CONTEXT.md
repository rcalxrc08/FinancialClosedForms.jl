# Stage 02: the models

## Inputs

| Load | Why |
|:--|:--|
| `black_scholes.jl` | Black and Scholes: `BlackScholesKernel` (`blsprice`) (D-003) |
| `lognormal_mixture.jl` | `LogNormalMixture` (`mixture_volatilities`, `mixture_component_weights`), `LognormalMixtureKernel` (Σ wⱼ `blkprice` with a shift), `mixture_price` |
| `shifted.jl` | `ShiftedProcess{<:Union{BlackScholesProcess, LogNormalMixture}}` on the mixture kernel, `check_shift` |
| `binary.jl` | `BinaryKernel`, the cash-or-nothing price (`blsbin`) from the numbers of the vanilla kernel (D-012, #14) |
| `references/pricing.md` | the method a model defines |

## Process

A new closed form is one method for its model: `analytic_kernel(model, S0, r, d, T)` (an isbits callable `(K, isCall) -> price` holding
everything that does not depend on the strike). If its price is FinancialToolbox's formulas, a second, optional method
broadcasts them over the strikes of a smile on host arrays, `analytic_prices(PT, kernel, ::HostSmile)` (vectorized by
FinancialToolbox ≥ 0.8.4; D-004, #3): Black and Scholes and the mixtures have one, the mixtures from
`MIXTURE_BROADCAST_MIN_STRIKES` = 32 strikes on (below, their dozen broadcasts cost more under reverse-mode AD than the
kernel, #5). The choice is made in `mixture_smile_prices` and `mixture_quote_prices` (stage 03), which have one ChainRules rule each, on `mixture_value_and_partials`: Zygote must not see the branch (D-013, #27). The candidate models are listed in #2 (continues #1, moved from
FinancialCalibrator#19); one PR each, checked against FinancialFFT or Monte Carlo.

## Outputs

The `pricer` of stage 01 prices the model.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| put–call parity and the mixture of `blsprice` on the shifted spot and strike (`test/runtests.jl`) | equal to 1e-12 |
| a model without closed form | `MethodError` |
