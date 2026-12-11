# Stage 01: the method

## Inputs

| Load | Why |
|:--|:--|
| `analytic_method.jl` | `AnalyticMethod`, the generic `pricer`, `analytic_prices`, `PriceAs` (the kernels live with their models, stage 02) |
| `references/pricing.md` | the interface of a model and what each function does |
| `references/autodiff.md` | the kernel must stay inferred under Zygote and broadcastable on the device |

## Process

- `pricer` turns the curves into flat rates over the maturity, moves the strikes to the mode of the method, computes
  the price type (`analytic_price_type`) and broadcasts the kernel of the model over the strikes. On host arrays
  (`HostSmile`) a model may instead broadcast its FinancialToolbox formulas themselves, which FinancialToolbox ≥ 0.8.4
  vectorizes (`analytic_prices(PT, kernel, ::HostSmile)`, `as_prices`; D-004, #3); GPU and traced arrays keep the kernel
  (`kernel_prices`, the broadcast of `PriceAs`), and so do the mixtures below 32 strikes (#5).
- A new field of a kernel (`LognormalMixtureKernel`, `BlackScholesKernel`) also goes into its stateless callable
  (`MixturePrice`, `BlackScholesPrice`, through `stateless_prices`), which Mooncake differentiates on the device
  (`ext/FinancialClosedFormsCUDAMooncakeExt.jl`); a new kernel joins the `Union` of that rule.

## Outputs

One price per strike (a vector on the device of the strikes), or one number for a `EuropeanOption`.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `@inferred pricer(BlackScholesProcess(0.2), Underlying(100.0, 0.03), ZeroRate(0.01), AnalyticMethod(), smile)` with `smile = EuropeanOptionSmile(1.0, collect(40.0:10.0:250.0), ...)` | `Vector{Float64}` equal to `blsprice.(...)` to 1e-12 |
| `test/runtests.jl` | passes |
