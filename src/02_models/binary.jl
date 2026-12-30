# Cash-or-nothing options, which pay 1 above the strike (call) or below it (put) (#14): `blsbin` of FinancialToolbox. The
# numbers are those of the vanilla kernel of the model, so a model defines nothing else.

"""
    BinaryKernel(vanilla)

The price of a cash-or-nothing European option that pays 1, for the model of the kernel `vanilla`
(`BlackScholesKernel` or `LognormalMixtureKernel`): an isbits callable `(K, isCall) -> price`, as that kernel.
"""
struct BinaryKernel{V <: AnalyticKernel} <: AnalyticKernel
    vanilla::V
end
payoff_kernel(::Union{FinancialMonteCarlo.BinaryEuropeanOption, FinancialMonteCarlo.BinaryEuropeanOptionSmile}, kernel) = BinaryKernel(kernel)

@inline function (b::BinaryKernel{<:BlackScholesKernel})(K, isCall)
    k = b.vanilla
    return blsbin(k.S0, K, k.r, k.T, k.σ, k.d, isCall)
end

# On the forward: a dividend equal to the rate
@inline blkbin(F, K, r, T, σ, isCall) = blsbin(F, K, r, T, σ, r, isCall)
# As the vanilla of the mixture, which says why it is written so: any positive strike where κ ≤ 0, and `promote`
@inline function (b::BinaryKernel{<:LognormalMixtureKernel})(K, isCall)
    k = b.vanilla
    κ = K - k.shift
    positive = κ > 0
    κ⁺ = ifelse(positive, κ, one(κ))
    mixture = mixture_price(blkbin, k.F, κ⁺, k.r, k.T, k.σ, k.w, isCall)
    # the price stays above κ ≤ 0: the call always pays, the put never
    return ifelse(positive, promote(mixture, isCall * exp(-k.r * k.T))...)
end
