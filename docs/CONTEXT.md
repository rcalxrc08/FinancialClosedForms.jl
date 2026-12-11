# Documentation

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | the pages, the modules, `canonical = "https://rcalxrc08.github.io/FinancialClosedForms.jl/"` |
| `figures.jl` | the figures computed at build time, light and dark SVG (the palette and base plot of the other sites) |
| `formulas.jl` | Breeden–Litzenberger on the closed form of the shifted mixture, derived with Symbolics and checked against `pricer` and the mixture of lognormal densities (asserted at build time) |
| `src/*.md` | the pages: home, models, adding a model, performance, API |
| `src/assets/*.css`, `dark.js` | the design shared with the other sites (copied from FinancialCalibrator.jl: keep them in sync) |

## Process

- Derived formulas are generated with Symbolics at build time from the package's own functions and asserted
  numerically; no derived formula is typed by hand.
- Measured numbers (the Performance page) come from `benchmark/runbenchmarks.jl` on an idle machine and say which
  machine; they are not timed at build time.
- GR is capped at 0.73.27 in `Project.toml`: from 0.73.28 (0.73.29 included), once a process has drawn a few
  figures, GR draws new colours with its colormap's (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210), closed as fixed in 0.73.29, which still does it;
  checked 2026-12-11). Remove the cap when a GR release draws `docs/figures.jl` in the theme colours.

## Outputs

`julia --project=docs docs/make.jl` builds `docs/build`; `.github/workflows/DeployPage.yml` publishes it with GitHub
Pages (source "GitHub Actions") on every push to `master`. Not linked from the author's website (by request).
