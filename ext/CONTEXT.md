# Extensions

| File | What |
|:--|:--|
| `FinancialClosedFormsCUDAMooncakeExt.jl` | the Mooncake rule of `analytic_prices` on the device: differentiates `stateless_prices`, since Mooncake's CUDA broadcast refuses a callable with state (FinancialCalibrator#41 group 3c) |
| `FinancialClosedFormsReactantExt.jl` | skips `check_shift` on traced values (a traced `Bool` has no value to branch on) |

Verify: `test/cuda/runtests.jl` (local, needs a GPU) for the Mooncake rule; the Reactant path is exercised by
FinancialCalibrator's `test/reactant` (local).
