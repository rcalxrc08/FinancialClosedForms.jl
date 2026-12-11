# Pricing: AnalyticMethod and the interface of a model

_Stages 01 and 02 reference._ (Layer 3 reference.)

Files of `src/` (included in this order):

- `01_method/analytic_method.jl`: `AnalyticMethod{mode}` (an `AbstractMethod` of FinancialMonteCarlo with its execution
  mode); the generic `pricer(model, und, zero_rate, ::AnalyticMethod, ::Union{EuropeanOption, EuropeanOptionSmile})`
  (flat rates equivalent to the curves over the maturity, the strikes moved to the mode of the method, the price type
  from `analytic_price_type`); `analytic_prices` and `PriceAs` (one broadcast that allocates its result, the conversion
  to the price type as an isbits callable); `strike_pricer(model, und, zero_rate, T, K)`, the `PriceAs` of one maturity
  that `pricer` broadcasts, for a caller that loops over the strikes itself (the prices of the kernel; for a smile on
  host arrays, `HostSmile`, a model may broadcast its FinancialToolbox formulas themselves, which FinancialToolbox
  ≥ 0.8.4 vectorizes, within a few ulps of the kernel: D-004, #3; a mixture from 32 strikes on, #5).
- `02_models/black_scholes.jl`: Black and Scholes, `BlackScholesKernel` (`blsprice` with everything but the strike
  fixed) and its stateless `BlackScholesPrice` for the Mooncake rule on the device (D-003).
- `02_models/lognormal_mixture.jl`: `LogNormalMixture` (n volatilities, n - 1 weights, the last weight 1 - Σλ);
  `LognormalMixtureKernel` (Σ wⱼ `blkprice` over a tuple of components with a shift, a forward when κ = K - shift ≤ 0);
  `MixturePrice`/`stateless_prices` (the same prices with the numbers of the kernel as broadcast arguments, for the
  Mooncake rule on the device).
- `02_models/shifted.jl`: `ShiftedProcess{<:Union{BlackScholesProcess, LogNormalMixture}}` (S = A + αF, A the model
  started from (1 - α) S0, priced by the mixture kernel; `check_shift` requires α < 1).

A model with a closed form defines:

- `analytic_price_type(model)`: the number type of its prices from its parameters, inferred (it allocates the prices,
  so `pricer` is inferred even when the kernel is not);
- `analytic_kernel(model, S0, r, d, T)`: an isbits callable `(K, isCall) -> price`, with `r` and `d` the flat rates
  over `T`; everything independent of the strike is computed once, in the kernel.

FinancialMonteCarlo simulates the Brigo–Mercurio local volatility for the shifted mixture, whose European prices are
these closed forms (checked in `test/runtests.jl`).
