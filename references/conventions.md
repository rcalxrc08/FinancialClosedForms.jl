# Conventions

_How code is written here._ (Layer 3 reference.)

- Closed forms from FinancialToolbox (`blkprice`, `blsprice`); a formula not there goes to FinancialToolbox first.
- Generic number types: no `Float64` literals, constants or buffers; integer literals and `one`/`zero`; Float32 in,
  Float32 out.
- `@muladd`/`muladd` for every `a * b + c`, never negating an `Irrational` inside it.
- Validations are named functions marked `ChainRulesCore.@non_differentiable`, called directly (no
  `@ignore_derivatives` block); errors are thrown from a `@noinline` function, with constant messages.
- Every exported function documents all its arguments.
- ASCII function names.
- Format with `.JuliaFormatter.toml` (margin 1200).
- Reuse the author's packages (FinancialMonteCarlo, FinancialToolbox, FinancialFFT for references) and established
  libraries.
