# Documentation design

_The Documenter site: who reads it, what each page is for, how it looks._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

## The reader

A quant or a Julia programmer who uses the packages of the family and needs an exact price: to check a simulation, or because a calibration asks for thousands of them.

What the package does, in the order the home page shows it, each with code and its result:

1. The exact price, with the same call as a simulation.
2. Smiles, surfaces and options that pay 1, in one call.
3. Models that are made for a calibration: a smile for every choice of the parameters, without arbitrage.

## The pages

One job for each page ([Diataxis](https://diataxis.fr)). `make.jl` has their order.

| Page | The question it answers |
|:--|:--|
| `index.md` | What is it, and is it for me? |
| `models.md` | Which model, and what does each parameter do? |
| `performance.md` | Which differentiation package, and when is Float32 or a GPU worth it? |
| `adding_a_model.md` | How do I add a formula of my own? |
| `mixture.md` | Why is it right? All the mathematics, with its proofs |
| `api.md` | Reference |

An address never disappears: FinancialCalibrator.jl's old page on the closed forms leads to `models/`.

## Rules for the content and the look

They are those of FinancialCalibrator.jl, in its `references/docs_design.md`: the answer first, plain English, no internal names nor issue numbers, a table only for a lookup with two or three columns, one picture on the home page. For this package:

- `mixture.md` has the theory with its proofs, `models.md` how to use it: a result goes to the first, how to call it to the second.
- A statement of the theory is `!!! theorem "…"`, and its proof `!!! details "Proof"`. The title of a box has no formula: Documenter does not render it.

## How it is built

- `formulas.jl` generates the derived formulas with Symbolics from the package's own functions, and asserts them numerically. No derived formula is typed by hand.
- `figures.jl` draws the picture of the home page (an SVG written by hand, from the variables of its `@example` block) and the charts, each in a light and a dark variant.
- The measured times are in `src/assets/measurements.toml`, with the machine, the versions and the date. They come from `benchmark/docs_tables.jl`: run it on an idle machine, edit the file, and the charts follow.
- `style.css`, `site.css`, `home.css`, `figures.css`, `theme.js` and `page.js` are identical in the docs of all the rcalxrc08 packages: edit them together.
- Local preview: `CI=true julia --project=docs docs/make.jl`, two minutes, then serve `docs/build` over HTTP. `DeployPage.yml` publishes the site from Actions.
