# Stage 01: the method

## Inputs

| Load | Why |
|:--|:--|
| `analytic_method.jl` | `AnalyticMethod`, the generic `pricer`, `analytic_prices`, `PriceAs` (the kernels live with their models, stage 02) |
| `references/pricing.md` | the interface of a model and what each function does |
| `references/autodiff.md` | the kernel must stay inferred under Zygote and broadcastable on the device |

## Process

- `pricer` turns the curves into flat rates over the maturity, moves the strikes to the mode of the method, computes
  the price type (`number_type` of the model, the market, the flat rates and the strikes) and broadcasts the kernel of the model over the strikes. On host arrays
  (`HostSmile`) a model may instead broadcast its FinancialToolbox formulas themselves, which FinancialToolbox ≥ 0.8.4
  vectorizes (`analytic_prices(PT, kernel, ::HostSmile)`, `as_prices`; D-004, #3); GPU and traced arrays keep the kernel
  (`kernel_prices`, the broadcast of `PriceAs`), and so do the mixtures below 32 strikes (#5).
- A flat rate takes the number type of the spot and of the maturity, unless it carries derivatives that this type does not hold (`as_rate`, D-010, #15).
- A kernel's fields are numbers, tuples of numbers or a kernel: the device rules of Mooncake and Enzyme seed them generically
  (`kernel_leaf_count`, `map_kernel_leaves`, #7, D-005) and return their cotangent with `kernel_cotangent`, which does not call the constructor of a model: it
  would check its domain. A kernel is a subtype of `AnalyticKernel`, which those rules take.
- `payoff_kernel` chooses the kernel of the payoff: that of the model for a vanilla, a `BinaryKernel` around it for a cash-or-nothing option (D-012).

## Outputs

One price per strike (a vector on the device of the strikes), or one number for a `EuropeanOption` or a `BinaryEuropeanOption`.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `@inferred pricer(BlackScholesProcess(0.2), Underlying(100.0, 0.03), ZeroRate(0.01), AnalyticMethod(), smile)` with `smile = EuropeanOptionSmile(1.0, collect(40.0:10.0:250.0), ...)` | `Vector{Float64}` equal to `blsprice.(...)` to 1e-12 |
| `test/runtests.jl` | passes |
