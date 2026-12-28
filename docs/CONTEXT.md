# Documentation

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | the pages, the modules, `canonical = "https://rcalxrc08.github.io/FinancialClosedForms.jl/"` |
| `figures.jl` | the figures computed at build time, light and dark SVG (the palette and base plot of the other sites) |
| `formulas.jl` | the results of `mixture.md` asserted at build time: Breeden–Litzenberger and Dupire on the closed form, derived with Symbolics, and the expansion of the smile at the money |
| `src/*.md` | the pages: home, models, adding a model, performance, the theory of the lognormal mixture (`mixture.md`), API |
| `src/assets/*` | the design shared with the other sites |

## Process

- The design is shared by the docs of all the rcalxrc08 packages (identical copies of `src/assets/{style,site,home,figures}.css`, `theme.js` (the theme of the system, unless the reader picks one), `page.js`: edit them together). Its rules (2026-12-28): text at about 75 characters a
  line, code, tables, figures and formulas across the column (lines of code up to about 90 characters, or they scroll); one colour for links, inline code without colour; no numbers, chips or strips of links by hand (`page.js` lists the
  sections of a page on the right of a wide screen); table headers as they are written, never in capitals; statements as `!!! theorem "…"` or `!!! definition "…"`, a long proof or table as `!!! details "…"`; the home page is what it
  is, how to start, the mathematics in short, then the rest.
- `mixture.md` has the theory with its proofs, `models.md` the formulas to use: a result goes to the first, how to call it to the second. FinancialCalibrator.jl's old page on the closed forms leads to `models/`.
- Derived formulas are generated with Symbolics at build time from the package's own functions and asserted
  numerically; no derived formula is typed by hand.
- Measured numbers (the Performance page) come from `benchmark/docs_tables.jl` on an idle machine and say which
  machine; they are not timed at build time.
- GR excludes 0.73.28 and 0.73.29 in `Project.toml` (`"0.73 - 0.73.27, 0.73.30"`): once a process has drawn a few
  figures, those two releases draw new colours with GR's colormap (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210)). 0.73.30 draws like 0.73.27 (checked 2026-12-13 on the
  seven docs builds against the sites built with 0.73.27: the same colours on every page, but for the shades of
  FinancialMonteCarlo's hero gradient, within 10/255). Both stop drawing new colours after about 900 distinct colours
  in one process; the figures the docs draw with GR stay well below.

## Outputs

`julia --project=docs docs/make.jl` builds `docs/build`; `.github/workflows/DeployPage.yml` publishes it with GitHub
Pages (source "GitHub Actions") on every push to `master`, and builds a pull request that changes the docs (artifact `docs-preview`). Not linked from the author's website (by request).
