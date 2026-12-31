# Stage 03: the quotes of a surface

## Inputs

| Load | Why |
|:--|:--|
| `quote_prices.jl` | `quote_prices(model, S0, K, r, d, T, isCall)`, the callable of one quote (`QuotePrice`) and the host broadcasts (`model_quote_prices`) |
| `surface.jl` | `pricer` of a `EuropeanOptionSurface`, so `solve(plan, surface)` too: the flat rates of each maturity, spread over the quotes on the host (`host_positions`) and moved to the mode (`quotes_in_mode`, with an Enzyme rule on CUDA), then `quote_prices` (D-011) |
| `src/01_method/CONTEXT.md`, `src/02_models/CONTEXT.md` | the kernels it builds, `shifted_mixture_prices` |
| `references/decisions.md` | D-009, D-011 |

## Process

- One broadcast over the quotes of every maturity: the kernel of a model (`analytic_kernel`) is built for each quote, from the rate, the dividend yield and
  the maturity next to its strike. A new model needs nothing here.
- On host arrays Black and Scholes and the mixtures broadcast FinancialToolbox's formulas (D-004), from `MIXTURE_BROADCAST_MIN_STRIKES` quotes for the mixtures (`mixture_quote_prices`, with a ChainRules rule: D-013).
- On the device the rules of Mooncake and Enzyme seed the numbers of the model (`map_kernel_leaves`, through the model of a `ShiftedProcess` too), the spot, and
  the four numbers of the quote, in one broadcast (D-005).

## Outputs

One price per quote, in their order, where the arrays live.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `test/runtests.jl`, "a surface in one broadcast" | the prices of the smile of each maturity within ulps, for constant rates and curves; the derivatives in the model and in the market against central differences, Enzyme without runtime activity; Zygote in the maturities and the strikes, with each kind of curve; Zygote's gradient inferred, for few quotes and for many; a surface that is a part of a larger storage |
| `test/runtests.jl`, "quote_prices" | the prices of the smile of each maturity within ulps, the gradients of the four backends equal to 1e-12 |
| `test/cuda/runtests.jl` | the same on the device |
