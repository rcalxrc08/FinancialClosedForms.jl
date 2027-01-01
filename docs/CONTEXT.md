# Documentation

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | the pages, the modules, `canonical = "https://rcalxrc08.github.io/FinancialClosedForms.jl/"` |
| `references/docs_design.md` | the reader, the job of each page, the rules of the text and of the look |
| `figures.jl` | the picture of the home page and the charts, light and dark SVG |
| `src/assets/measurements.toml` | the measured times that the charts of `performance.md` draw |
| `formulas.jl` | the results of `mixture.md` asserted at build time: Breeden–Litzenberger and Dupire on the closed form, derived with Symbolics, and the expansion of the smile at the money |
| `src/*.md` | the pages: home, choose a model, derivatives, Float32 and GPUs (`performance.md`), add a model, the theory of the lognormal mixture (`mixture.md`), API |
| `src/assets/*` | the design shared with the other sites |

## Process

- The text, the look and how each part is built follow `references/docs_design.md`.
- `mixture.md` has the theory with its proofs, `models.md` the formulas to use: a result goes to the first, how to call it to the second. FinancialCalibrator.jl's old page on the closed forms leads to `models/`.
- Derived formulas are generated with Symbolics at build time from the package's own functions and asserted
  numerically; no derived formula is typed by hand.
- Measured times come from `benchmark/docs_tables.jl` on an idle machine: write them in `src/assets/measurements.toml` with the machine, the versions and the date.
- GR excludes 0.73.28 and 0.73.29 in `Project.toml` (`"0.73 - 0.73.27, 0.73.30"`): once a process has drawn a few
  figures, those two releases draw new colours with GR's colormap (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210)). 0.73.30 draws like 0.73.27 (checked 2026-12-13 on the
  seven docs builds against the sites built with 0.73.27: the same colours on every page, but for the shades of
  FinancialMonteCarlo's hero gradient, within 10/255). Both stop drawing new colours after about 900 distinct colours
  in one process; the figures the docs draw with GR stay well below.

## Outputs

`julia --project=docs docs/make.jl` builds `docs/build`; `.github/workflows/DeployPage.yml` publishes it with GitHub
Pages (source "GitHub Actions") on every push to `master`, and builds a pull request that changes the docs (artifact `docs-preview`). Not linked from the author's website (by request).
