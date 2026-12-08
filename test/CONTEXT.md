# Tests

| File | What |
|:--|:--|
| `runtests.jl` | Aqua; Black and Scholes against `blsprice`, Float32; the shifted mixture (parity, the mixture of `blsprice`, κ ≤ 0, the shift check, inference, FinancialMonteCarlo's Monte Carlo); the kernel's Zygote pullback inferred and equal to ForwardDiff; gradients of a smile with Zygote and Mooncake against ForwardDiff |
| `cuda/runtests.jl` | local, needs a GPU: `CudaMode` and device strikes against the host, Zygote and Mooncake on the device against ForwardDiff on the host |

Run: `julia --project -e 'using Pkg; Pkg.test()'` (or Kaimon `run_tests`); the GPU tests with
`julia --project=test/cuda test/cuda/runtests.jl`.
