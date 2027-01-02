# Status

_What is in flight. Layer 4: volatile, rewritten freely; GitHub issues are the source of truth, this file is the index
an agent reads first._ Updated: 2027-01-02

## Current focus

The benchmark suite (2027-01-02, D-014): the surface of a calibration on a plan, Enzyme and the second derivatives have a row; the rows that always moved together are gone.

Documentation redesigned (2027-01-01, #30): which model to choose and what each parameter does to a smile on the page of the models, the mathematics on its own page. The choices are in `references/docs_design.md`. The personal website links this package since 2027-01-02. Code: nothing unreleased.

0.1.12 (2026-12-31), #27, D-013: one reverse rule for the mixtures, with the choice of the formula inside, which Zygote saw as a branch that made the whole gradient dynamic; a Mooncake rule for the numbers of the maturities spread over the
quotes. The loss gradient of FinancialCalibrator with Zygote (99 quotes, idle PC): shifted mixture 136 to 79 μs, mixture 115 to 80; with Mooncake Black–Scholes 89 to 75, mixtures 145 to 125. The other backends as before.

0.1.11 (2026-12-31), #25: reverse rules for the flat rates of the maturities of a surface, which Zygote traced one by one (`references/autodiff.md`): the loss gradient of FinancialCalibrator with Zygote is 17% faster on
Black and Scholes and 9% on a mixture. The prices and the other backends do not change.

0.1.10 (2026-12-31, LocalRegistry), PR #24: `pricer` of a `EuropeanOptionSurface` in one broadcast (#23, D-011), so that FinancialCalibrator prices every method on a plan (its #129), and cash-or-nothing options for every model
(#14, D-012). FinancialCalibrator 0.9.0 needs it. Measured against 0.1.9 on an idle PC: `solve` on a surface 1.7 to 7 times faster on the CPU and 2.8 on the MX150, `quote_prices` and the smiles within 3%, Zygote on a smile 0 to 3% slower (4 more allocations for the mixture).

0.1.9 (2026-12-28, LocalRegistry), #15 (PR #21, D-010): the derivative of `pricer` in the rate or in the dividend yield alone, which threw a MethodError. On the GPU with ForwardDiff, Zygote and Mooncake
(`test/cuda`). FinancialFFT can drop its workaround (`reference_price` in `src/05_methods/control_variate.jl`).

Documentation (2026-12-28): the design shared by the packages, and a theory page on the lognormal mixture (`docs/src/mixture.md`): price, static arbitrage, the diffusion of Brigo and Mercurio with the check of Dupire's formula that was in
FinancialCalibrator's docs, and the expansion of the smile at the money, each proved and checked at build time.

0.1.8 (2026-12-28, LocalRegistry), PR #20: `quote_prices`, the quotes of several maturities in one broadcast, for the loss of FinancialCalibrator (D-009). GPU suite 26/26. The Enzyme rule of the device leaves a constant
array alone under `set_runtime_activity`, as rcalxrc08/FinancialToolbox.jl#133. Julia 1.10 dropped (the author's choice, 2026-12-27): the compat floor is 1.11, CI runs Julia 1.

0.1.7 (2026-12-26, LocalRegistry), on FinancialMonteCarlo 0.13 (its #147), D-008: a closed form is one method, `analytic_kernel`; the number type of the prices
is the `number_type` of the model, and `analytic_price_type` is gone. GPU suite 14/14; FinancialCalibrator's Reactant tests, which price with it, 9/9.

Benchmarks on AirspeedVelocity.jl (2026-12-24, D-007): a comment on every pull request compares `benchmark/benchmarks.jl` with master, the same
workflow in every package of the author; `benchmark/docs_tables.jl` prints the tables of the performance page, measured again on 2026-12-24 (0.1.6, FinancialToolbox 0.8.11): ForwardDiff's gradients
2.2-2.7× faster than in the tables of 0.1.4, the fastest of the three backends.

0.1.6 (2026-12-23, LocalRegistry), PR #12: FinancialMonteCarlo's plans (rcalxrc08/FinancialMonteCarlo.jl#94) with the generic
one, `solve` is `pricer` (D-006); compat FinancialMonteCarlo 0.12.2. No change to the prices. GPU suite 14/14.

0.1.4 (2026-12-11): #5 (merged by #6, 75cfb3b; performance page measured again on it): the mixtures broadcast their formulas from 32 strikes on, the
kernel below (D-004 amended): on FinancialCalibrator's small smiles (9 to 12 strikes) 0.1.3 made the reverse-mode
Jacobians 1.5-2× slower (Zygote, Mooncake, Enzyme; the Enzyme part also rcalxrc08/FinancialToolbox.jl#101). FinancialCalibrator's
benchmark (99 DAX quotes) with FinancialToolbox's PR #102, before (0.8.3, 0.1.2) / after (0.8.4, 0.1.3) / fixed: Enzyme
`vol_errors` Jacobian 1.43 / 3.60 / 1.75 ms, Mooncake 11.5 / 12.7 / 9.5 ms, Zygote 103 / 155 / 116 ms, ForwardDiff at par.
FinancialToolbox 0.8.5 brings the Enzyme part (#101) and ForwardDiff's duals on the broadcasts (#100).

0.1.3 (2026-12-11, compat FinancialToolbox 0.8.4): #3 (D-004, merged by #4, 2dce65b): a smile on host arrays broadcasts FinancialToolbox's
`blsprice`/`blkprice` themselves (one `blkprice.` per mixture component), which FinancialToolbox 0.8.4 vectorizes
(its #97). 1000 strikes, i7-8550U, against master on FinancialToolbox 0.8.4: prices 10.4× (Black and Scholes, Float32),
4.8× (Float64), mixtures 7.2-7.6× and 3.8-3.9×; Zygote gradients 2.2-4.5×, Mooncake 1.5-10.5×, ForwardDiff at par.
On FinancialToolbox 0.8.3 prices at par, Zygote 1.1-1.5× faster, Mooncake on the mixtures 10% slower: the release
raises the compat to 0.8.4. GPU and traced arrays keep the kernel; the flags may be a BitVector (FinancialCalibrator's
smiles). `docs/src/performance.md` measured again on 0.1.3: from 5 strikes the broadcast is faster, a one-strike smile
costs 2-3× the kernel. ForwardDiff gains nothing until rcalxrc08/FinancialToolbox.jl#100.

0.1.2 (2026-12-08): compat FinancialMonteCarlo 0.10.1, 0.11; the tests pass against 0.11.0.

Docs (2026-12-08): a Documenter site (home, models with a Breeden–Litzenberger check derived with Symbolics, adding a
model, performance, API), deployed by `DeployPage.yml`; not linked from the author's website.

0.1.1 (2026-12-08): `strike_pricer`, the price of one maturity as a function of the strike (the `PriceAs` that `pricer`
broadcasts), for FinancialCalibrator's scalar-loop loss on the host (FinancialCalibrator#44).

0.1.0 (2026-12-08): the closed forms moved from FinancialCalibrator 0.4.7 (`src/02_pricing/analytic/`, its #19, D-001):
`AnalyticMethod`, Black and Scholes, `LogNormalMixture` and the shifted models, the Mooncake rule on CUDA and the
Reactant check, with their tests and a benchmark suite. FinancialCalibrator depends on it from its next release.

## Open issues

- #2 (continues #1, moved from FinancialCalibrator#19), the roadmap: the models that admit a closed form (Merton's series, Kou,
  Variance Gamma, Bachelier and normal mixtures, CEV, SABR/SVI parametrizations, Black and Scholes exotics), one PR
  each, checked against FinancialFFT or Monte Carlo.

## Known problems

- The GPU tests (`test/cuda/`) run by hand only: 12/12 on 2026-12-08 (MX150, CUDA 6.5, Julia 1.13.4), Zygote and the
  Mooncake rule on the device equal to ForwardDiff on the host.
