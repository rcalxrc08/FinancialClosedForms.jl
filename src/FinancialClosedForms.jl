"""
    FinancialClosedForms

Closed-form option prices behind the `pricer` interface of FinancialMonteCarlo: `AnalyticMethod` prices a
`EuropeanOption`, a `EuropeanOptionSmile` or a `EuropeanOptionSurface` of a model with a closed form, and the cash-or-nothing
ones (`BinaryEuropeanOption`), generic in the number type, differentiable
by every AD backend and, in `CudaMode`, on the GPU.
"""
module FinancialClosedForms

using ArraysOfArrays: fused # the storage of a surface of FinancialMonteCarlo
using ChainRulesCore
using FinancialMonteCarlo
using FinancialMonteCarlo: BlackScholesProcess, LogNormalMixture, ShiftedProcess
using FinancialToolbox: blkprice, blsbin, blsprice, value_and_partials
import FinancialMonteCarlo: pricer

# 01: the method and the generic pricer of a model with a closed form (analytic_kernel)
include("01_method/analytic_method.jl")
# 02: the models, one method each, and their kernels
include("02_models/black_scholes.jl")
include("02_models/lognormal_mixture.jl")
include("02_models/shifted.jl")
include("02_models/binary.jl")
# 03: the quotes of several maturities in one broadcast, and a surface
include("03_quotes/quote_prices.jl")
include("03_quotes/surface.jl")

export AnalyticMethod

end # module
