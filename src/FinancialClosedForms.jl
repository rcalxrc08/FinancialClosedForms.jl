"""
    FinancialClosedForms

Closed-form option prices behind the `pricer` interface of FinancialMonteCarlo: `AnalyticMethod` prices a
`EuropeanOption` or a `EuropeanOptionSmile` of a model with a closed form, generic in the number type, differentiable
by every AD backend and, in `CudaMode`, on the GPU.
"""
module FinancialClosedForms

using ChainRulesCore
using FinancialMonteCarlo
using FinancialMonteCarlo: BlackScholesProcess, LogNormalMixture, ShiftedProcess
using FinancialToolbox: blkprice, blsprice
import FinancialMonteCarlo: pricer

# 01: the method and the generic pricer of a model with a closed form (analytic_kernel)
include("01_method/analytic_method.jl")
# 02: the models, one method each, and their kernels
include("02_models/black_scholes.jl")
include("02_models/lognormal_mixture.jl")
include("02_models/shifted.jl")
# 03: the quotes of several maturities in one broadcast
include("03_quotes/quote_prices.jl")

export AnalyticMethod

end # module
