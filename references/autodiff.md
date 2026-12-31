# Automatic differentiation

_What each backend needs from the kernel._ (Layer 3 reference.)

| Backend | Host | Device (`CudaMode`) |
|:--|:--|:--|
| ForwardDiff | dual numbers through the kernel | dual numbers in the broadcast |
| Zygote | the pullback of the kernel, inferred (no branch on the flag, no tuple `map`, no `oftype`) | rebuilds the callable with dual numbers: each field typed by its own parameter |
| Mooncake | the kernel as plain code | rule in `ext/FinancialClosedFormsCUDAMooncakeExt.jl`: one dual-number rule (#7, D-005): the numbers of the kernel (`map_kernel_leaves`) and the strike seeded once, every derivative read from one device broadcast |
| Enzyme | the kernel as plain code | not tested here (FinancialCalibrator#41 lists the combinations) |
| Reactant | traced parameters; `check_shift` skipped on traced values | — |

An input may carry derivatives alone, the others plain floats (#15, D-010): no number is converted to the type of another one unless that type holds its
derivatives, and the type of the prices is promoted with every input. The gradient of all the inputs at once does not test it: there they have one type. A curve
integrates in its own type, so the flat rate goes through `as_rate`: a plain float takes the type of the spot and of the maturity, a dual rate on a plain spot stays as it is.

Zygote traced the flat rate and the flat dividend yield of each maturity of a surface, also where only the model is differentiated: `flat_rates` has a ChainRules rule for a number and one for a curve, on the rule of
FinancialMonteCarlo's `integral` (#25, 2026-12-31). The range of the quotes in the storage (`stored_range`) is a constant.

**One rule for the mixtures under Zygote** (D-013, #27, 2026-12-31): a branch between two large formulas makes everything around it dynamic (Zygote 0.7.25 records the pullbacks of a branch without types above `MAX_BRANCHY_PULLBACK_NODES`), so
the choice between the kernel and the broadcasts is inside `mixture_smile_prices` and `mixture_quote_prices`, whose rules take the price and its derivatives from FinancialToolbox's `value_and_partials` in one broadcast, for every number of quotes. The other backends
differentiate the code. Tried and left out: a rule around the whole `pricer` of a surface with `rrule_via_ad` (8 to 35% slower: not inferred under Zygote), and lazy cotangents for the curves (`@thunk`: an error where the curve is built in the differentiated function).
Mooncake records an indexing by a vector element by element: `over_quotes` has a rule in its extension.

Checks: `test/runtests.jl` (the Zygote pullback of the kernel inferred and equal to ForwardDiff; Zygote and Mooncake
gradients of a smile against ForwardDiff; Zygote, Mooncake and Enzyme through a plan; every input alone with every backend and number type), `test/cuda/runtests.jl` (device, local).

The stateless rule is a workaround: remove it when Mooncake differentiates the fields of a broadcast callable on CUDA.
Zygote's device broadcast infers dual numbers for at most 10 arguments, and a mixture of N components has 2N + 6, so the
stateless callable is not the default.
