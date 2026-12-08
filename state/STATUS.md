# Status

_What is in flight. Layer 4: volatile, rewritten freely; GitHub issues are the source of truth, this file is the index
an agent reads first._ Updated: 2026-12-08

## Current focus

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
