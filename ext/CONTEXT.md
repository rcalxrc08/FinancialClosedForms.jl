# Extensions

| File | What |
|:--|:--|
| `FinancialClosedFormsCUDAMooncakeExt.jl` | the Mooncake rule of `analytic_prices` on the device: one dual-number rule (#7, D-005): the numbers of the kernel (`map_kernel_leaves`) and the strike seeded once, every derivative read from one device broadcast (Mooncake's CUDA broadcast refuses a callable with state, FinancialCalibrator#41 group 3c) |
| `FinancialClosedFormsCUDAEnzymeExt.jl` | the same rule for Enzyme reverse mode on the device, with ForwardDiff duals (Enzyme fails on the device broadcast itself: EnzymeAD/Enzyme.jl#3451, #3875); and the rule of `quotes_in_mode`, the copy of the quotes of a surface to the device (#4094) |
| both | the same for `quote_prices` (`model_quote_prices`): the numbers of the model, the spot and the four numbers of each quote (D-009) |
| both | every kernel, the `BinaryKernel` of the cash-or-nothing options included: its leaves are those of the kernel inside (D-012) |
| `FinancialClosedFormsMooncakeExt.jl` | the Mooncake rule of `over_quotes`, the numbers of the maturities spread over their quotes, on the host: Mooncake records an indexing by a vector element by element (#27) |
| `FinancialClosedFormsReactantExt.jl` | skips `check_shift` on traced values (a traced `Bool` has no value to branch on) |

Verify: `test/cuda/runtests.jl` (local, needs a GPU) for the Mooncake rule; the Reactant path is exercised by
FinancialCalibrator's `test/reactant` (local).
