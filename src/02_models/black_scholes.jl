# Black and Scholes: `blsprice` of FinancialToolbox, with everything but the strike in the kernel. Not the mixture kernel
# with one component: the formula is the plain one, with its own AD rules in FinancialToolbox. The shifted Black and
# Scholes (the displaced diffusion) goes through the mixture kernel, which handles the strikes below the shift.
analytic_price_type(model::BlackScholesProcess) = float(typeof(model.σ))

"""
    BlackScholesKernel(S0, r, d, T, σ)

The price of a European option under Black and Scholes at the strike `K`, `blsprice(S0, K, r, T, σ, d, isCall)` of
FinancialToolbox: an isbits callable `(K, isCall) -> price`, so that a GPU broadcast captures it.
"""
struct BlackScholesKernel{S, R, D, T_, Σ}
    S0::S
    r::R
    d::D
    T::T_
    σ::Σ
end
@inline (k::BlackScholesKernel)(K, isCall) = blsprice(k.S0, K, k.r, k.T, k.σ, k.d, isCall)

analytic_kernel(model::BlackScholesProcess, S0, r, d, T) = BlackScholesKernel(S0, r, d, T, model.σ)
# a smile on host arrays: the broadcast of blsprice itself, vectorized by FinancialToolbox (D-004, #3)
analytic_prices(::Type{PT}, k::BlackScholesKernel, opt::HostSmile) where {PT} = as_prices(PT, blsprice.(k.S0, opt.K, k.r, k.T, k.σ, k.d, opt.isCall))

# The same prices with a stateless callable, the numbers of the kernel as broadcast arguments: the Mooncake rule on the
# device differentiates this (see MixturePrice in 01_method/analytic_method.jl).
struct BlackScholesPrice{PT} end
@inline function (::BlackScholesPrice{PT})(K, isCall, S0, r, d, T, σ) where {PT}
    kernel = BlackScholesKernel(S0, r, d, T, σ)
    return PriceAs{PT, typeof(kernel)}(kernel)(K, isCall)
end
stateless_prices(::Type{PT}, k::BlackScholesKernel, opt::FinancialMonteCarlo.EuropeanOptionSmile) where {PT} = BlackScholesPrice{PT}().(opt.K, opt.isCall, k.S0, k.r, k.d, k.T, k.σ)
