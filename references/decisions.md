# Decisions

_Why things are the way they are._ (Layer 3 reference: one entry per decision, never rewritten, only superseded.)

## D-001 (2026-12-08, FinancialCalibrator#19) A package of its own for the closed forms

- **Decision:** `AnalyticMethod`, its generic `pricer`, the mixture kernel and the models move from FinancialCalibrator
  (`src/02_pricing/analytic/`) to this package, with the Mooncake rule on CUDA and the Reactant check. FinancialCalibrator
  depends on it and re-exports `AnalyticMethod`. Registered in LocalRegistry, not in General.
- **Why:** the closed forms are not specific to calibration: they are a method of the `pricer` interface, next to
  FinancialFFT and VibratoMonteCarlo, and the numerical packages need exact references.
- **Consequences:** the history of the moved files stays in FinancialCalibrator (up to its commit before the move); the
  issue numbers cited in comments are FinancialCalibrator's (`FinancialCalibrator#39`, `#41`, ...).
- **Status:** active

## D-002 (inherited from FinancialCalibrator#39, #41) The kernel is straight code and an isbits callable

- **Decision:** `LognormalMixtureKernel` holds every number that does not depend on the strike, each field with a type
  parameter of its own; the sum over the components is unrolled by a `@generated` function into nested `muladd`s; the
  call/put flag selects by `Bool *`, the region κ ≤ 0 by `ifelse` on finite values; `promote`, not `oftype`.
- **Why:** a GPU broadcast captures an isbits callable; Zygote infers the pullback of straight code (an uninferred one made
  the gradient 33 times slower) and rebuilds the callable with dual numbers on the device, which a field typed by
  `NTuple{N, V}` cannot hold.
- **Consequences:** Mooncake's CUDA broadcast refuses a callable with differentiable fields: a rule on the device
  (`ext/FinancialClosedFormsCUDAMooncakeExt.jl`; since D-005 the generic dual-number rule).
- **Status:** active

## D-003 (2026-12-08) Black and Scholes calls `blsprice`, not the mixture kernel

- **Decision:** `analytic_kernel(::BlackScholesProcess, ...)` is a `BlackScholesKernel` calling FinancialToolbox's
  `blsprice`. The shifted Black and Scholes
  (displaced diffusion) stays on the mixture kernel.
- **Why:** the mixture kernel solves a harder problem (a sum of components, the strikes below the shift); for one
  unshifted lognormal the plain formula is the reference, with FinancialToolbox's own AD rules.
- **Consequences:** the test of a mixture with equal volatilities and no shift against Black and Scholes now compares
  two different code paths. A model with a plain FinancialToolbox formula gets a kernel of its own the same way.
- **Status:** active

## D-004 (2026-12-10, #3) Smiles on host arrays broadcast FinancialToolbox's formulas themselves

- **Decision:** for a `EuropeanOptionSmile` whose strikes and flags are `Array`s (`HostSmile`), Black and Scholes broadcasts
  `blsprice.` and the mixtures one `blkprice.` per component over the strikes of the mixture, summed by nested
  `muladd`s, the forward where κ ≤ 0 (`analytic_prices(PT, kernel, ::HostSmile)`, `as_prices` for the price type).
  The kernel stays the scalar price (`strike_pricer`, single options) and the broadcast of GPU and traced arrays.
- **Why:** FinancialToolbox ≥ 0.8.4 vectorizes the one-dimensional broadcasts of `blsprice`/`blkprice` themselves over
  Float32/Float64 vectors, and their gradients with Zygote, Enzyme and Mooncake (its D-012); a broadcast of the kernel
  calls the scalar formula per strike. With FinancialToolbox 0.8.3 the two cost the same.
- **Consequences:** `pricer` on host arrays and the kernel (`strike_pricer`) agree within a few ulps, no longer bit for
  bit. The device rules (D-002) are untouched.
- **Amended (2026-12-11, #5):** a mixture broadcasts its formulas from `MIXTURE_BROADCAST_MIN_STRIKES` = 32 strikes on
  (`mixture_broadcasts(opt.K)`), the kernel below. Its dozen broadcasts (strike of the mixture, its sign, one `blkprice`
  per component, the sum, the forward, the select) each have a fixed cost under reverse-mode AD, which on small smiles
  outweighed the vectorization: FinancialCalibrator's surfaces (9 to 12 strikes per maturity) took Zygote 1.5×,
  Mooncake 1.5× and Enzyme 2× the time on a `vol_errors` Jacobian. On a shifted two-component mixture, 16 strikes:
  Zygote 54 μs with the kernel against 104, Mooncake 7.6 against 9.9; from 32 on the broadcasts price 2.6× faster and
  Enzyme's gradient is 2.4× faster, Mooncake's within 11%, Zygote's 1.3× slower up to 64 strikes. Black and Scholes, one
  `blsprice` broadcast, is faster at every size and keeps it. A branch on the length (Zygote ≥ 0.7.19 differentiates
  branches); Enzyme and Mooncake compile both paths.
- **Status:** active

## D-005 (2026-12-17, #7) One dual-number rule for the device, generic over the kernels

- **Decision:** on the device, Mooncake (`FinancialClosedFormsCUDAMooncakeExt`) and Enzyme reverse
  (`FinancialClosedFormsCUDAEnzymeExt`) differentiate `analytic_prices` through one rule: every number of the kernel
  (`map_kernel_leaves`: a number field, or each number of a tuple field) and the strike are seeded as dual numbers, the
  smile is priced once on them, and each derivative is one reduction. The stateless callables (`BlackScholesPrice`,
  `MixturePrice`, `stateless_prices`) are gone. On the host the smiles keep FinancialToolbox's vectorized formulas.
- **Why:** one rule for every kernel and both back-ends instead of a stateless twin per kernel; Enzyme fails on the device
  broadcast itself (EnzymeAD/Enzyme.jl#3451, #3875), the rule keeps it out of it.
- **Consequences:** a kernel's fields are numbers or tuples of numbers. The Enzyme extension needs ForwardDiff loaded.
- **Status:** active

## D-006 (2026-12-22, rcalxrc08/FinancialMonteCarlo.jl#94) No plan of its own

- **Decision:** `AnalyticMethod` goes through FinancialMonteCarlo's generic plan: `init(AnalyticMethod(), model, und, zero_rate)`
  stores its arguments and `solve` is `pricer`. The compat is FinancialMonteCarlo 0.12.2, where the plans are, and the tests
  cover `init`, `solve`, `with_model` and `with_market` with every AD backend.
- **Why:** a plan keeps what several payoffs or models share. Here that is the kernel of a maturity, a few arithmetic
  operations next to an `erfc` pair per strike, and it depends on the market and on the maturity: a plan of our own would
  save nothing and be one more code path to differentiate on the device. The caller's code is the same either way.
- **Status:** active

## D-007 (2026-12-24) The benchmarks run with AirspeedVelocity.jl

- **Decision:** `benchmark/benchmarks.jl` defines `SUITE`, and AirspeedVelocity.jl's GitHub action compares it with master on every
  pull request, in one comment. The same layout and the same workflow file in every package of the author. The scripts that print the tables of
  the docs stay in `benchmark/`, run by hand.
- **Why:** the packages had five runners of their own, two without any comparison (this one among them); an established library replaces them (the
  author's choice, 2026-12-24).
- **Consequences:** each version is measured once, in one process, on a shared runner: a flagged case is measured again in alternating processes
  (rcalxrc08/FinancialFFT.jl#162). No timings on the pushes to master.
- **Alternatives:** a package of the author with alternating processes (one more repository); identical scripts copied in every package.
- **Status:** active

## D-008 (2026-12-25, rcalxrc08/FinancialMonteCarlo.jl#147) One method per model

- **Decision:** a model with a closed form defines `analytic_kernel` only. The number type of its prices is
  `FinancialMonteCarlo.number_type(model)`, promoted with the market and the strikes; `analytic_price_type` is removed.
- **Why:** FinancialMonteCarlo 0.13 reads the number type of a model from the types of its fields, inferred for a wrapper of
  a model too: the three methods here computed the same type by hand, and a new model had to write one more.
- **Consequences:** the compat is FinancialMonteCarlo 0.13. A model outside this package with a method of `analytic_price_type` deletes it.
- **Status:** active

## D-009 (2026-12-28) The quotes of several maturities in one broadcast

- **Decision:** `quote_prices(model, S0, K, r, d, T, isCall)` prices options of any strike and maturity in one broadcast: each has the zero rate, the dividend yield and the
  maturity of its smile next to its strike. It builds the kernel of the model for each quote, so a model still defines `analytic_kernel` only (D-008). Documented, not exported.
- **Why:** a calibration prices a whole surface at each evaluation of its loss. Through `pricer` that is a broadcast per maturity and their concatenation: on the device a kernel, its
  launch and an allocation for each, and for Zygote a pullback for each. The market numbers do not depend on the parameters, so the caller keeps them as flat arrays.
- **Alternatives:** a method of `pricer` for `EuropeanOptionSurface`: it would integrate the curves and spread them over the quotes at every call, which is what the caller has to avoid;
  a plan of our own (D-006), whose code the back-ends would have to differentiate. The first one is now D-011.
- **Consequences:** the device rules seed the numbers of a model, not of a kernel: a model whose fields are numbers, tuples of numbers or a model needs nothing. The cotangent
  of a model is built without its constructor (`kernel_cotangent`), as the derivative in a volatility may be zero or negative.
- **Status:** active

## D-010 (2026-12-28, #15) A rate that carries derivatives is not converted

- **Decision:** `pricer` converts the flat rate and the flat dividend yield to the number type of the spot and of the maturity, `FT`, only if `FT` holds their derivatives (`as_rate`):
  a plain number always, by its type (`Base.IEEEFloat`, `BigFloat`, `Rational`), any other one when promoting it changes at most the precision of `FT`. Otherwise the rate stays as it
  is. The type of the prices is promoted with those of the rates.
- **Why:** the conversion is there for a curve that integrates in Float64 with a Float32 model. With a plain spot and maturity it threw on a rate that alone carries derivatives (`Float64(::Dual)`).
- **Consequences:** a dual rate in Float64 on a Float32 model and a plain spot gives a price in Float64: there is no generic way to change the precision inside a dual number. On a spot that carries
  the same derivatives in Float32 it still gives Float32. `quote_prices` converts nothing and promotes the types of its arrays: the same types, but for a plain Float64 rate on a Float32 model (Float64 there,
  Float32 from `pricer`), as the caller builds those arrays in the type it wants.
- **Alternatives:** converting every `AbstractFloat` and nothing else (the proposal of #15): Mooncake's `NDual` is an `AbstractFloat` that carries derivatives, and a Float32 dual spot with a curve on Float64 times would
  give prices in Float64, which were in Float32.
- **Status:** active

## D-011 (2026-12-30, #23) A surface is priced in one broadcast by `pricer`

- **Decision:** `pricer` with an `AnalyticMethod` and a `EuropeanOptionSurface`, so `solve(plan, surface)` too, computes the flat rate and the flat dividend yield of each maturity from the
  curves at every call, spreads them over the quotes where the strikes are, and calls `quote_prices`.
- **Why:** a caller such as FinancialCalibrator prices every method in the same way, on a plan, without the name of this one (the author's choice). Supersedes the first alternative rejected in D-009.
- **Alternatives:** the rates kept in the structure of the plan: a constant for differentiation, which `with_market` keeps: zero derivatives in the market without an error, and the old rates on a new market.
- **In `CudaMode` with the surface on the host** the rates are spread over the quotes on the host and moved once, by `quotes_in_mode`, a function of its own for its Enzyme rule on CUDA: Enzyme fails on that copy
  (EnzymeAD/Enzyme.jl#4094, Enzyme 0.13.243).
- **Consequences:** `quote_prices` stays until FinancialCalibrator no longer calls it. A surface of binary options is priced a maturity at a time, by FinancialMonteCarlo's method.
- **Status:** active

## D-012 (2026-12-30, #14) A cash-or-nothing option wraps the kernel of the model

- **Decision:** `BinaryKernel(vanilla)` prices an option that pays 1 with the numbers of the kernel of the model and FinancialToolbox's `blsbin`. `pricer` chooses the kernel by the payoff (`payoff_kernel`). The
  kernels share a supertype, `AnalyticKernel`, which the device rules take in place of a list of names, and `map_kernel_leaves` goes into a kernel inside another.
- **Why:** a model still defines one method, `analytic_kernel`; the device rules need nothing for the new payoff.
- **Alternatives:** a kernel for each payoff and model (two more kernels, the same numbers); the payoff as an argument of the kernels (a flag in the hot loop of the vanilla).
- **Consequences:** no vectorized path: `blsbin` has none in FinancialToolbox. `strike_pricer` and `quote_prices` stay vanilla.
- **Status:** active

## D-013 (2026-12-31, #27) The mixtures have a reverse rule, with the choice of the formula inside

- **Decision:** `mixture_smile_prices` (a smile) and `mixture_quote_prices` (the quotes of several maturities) choose between the kernel and the broadcasts of FinancialToolbox's formulas (D-004), and have a ChainRules rule each. The rule has no choice: one broadcast of
  `mixture_value_and_partials`, the price and its derivatives in every input, from `value_and_partials` of FinancialToolbox. The cotangents of numbers and arrays are lazy.
- **Why:** Zygote differentiates a branch, but records its pullbacks without types when they are large, and the whole gradient of a loss was dynamic. Gradient of the loss of FinancialCalibrator in the parameters, 99 quotes, on a phone (aarch64), with the rule of its loss typed and the curves of
  FinancialMonteCarlo without allocations: mixture 201 to 115 μs, 662 to 106 allocations; with 9 quotes, the prices alone, 62 to 19 μs.
- **Alternatives:** no choice, always the broadcasts: 2 to 3 times slower with Mooncake for few quotes, slower prices below 32; `Val` from a constant function: half of the gain; the choice kept in the plan: `pricer` without a plan would not have it.
- **Consequences:** a change of the formula of the mixtures changes its rule too; the tests compare both with ForwardDiff on both sides of the threshold and below the shift. Mooncake and Enzyme differentiate the code, not the rule.
- **Status:** active

## D-014 (2027-01-02) The benchmark suite: the surface of a calibration, and no row for the mixture without a shift

- **Decision:** Black–Scholes and the shifted mixture only. New: cash-or-nothing options, the plan, Mooncake and Enzyme on a surface, second derivatives. Gone: the mixture without a shift, the smile of 100 strikes next to that of 1000.
- **Why:** the mixture runs the same kernel with and without the shift, and 24 of the 45 rows always moved together on the past pull requests. What a calibration calls, a surface on a plan, had no row.
- **Status:** active
