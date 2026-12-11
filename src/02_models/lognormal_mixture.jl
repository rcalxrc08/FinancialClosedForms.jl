# The lognormal mixture: n lognormals with volatilities η and weights λ (n - 1 of them, the last weight is 1 - Σλ), so the
# mixture is a sum over n components of the same kind, and its arity is a type parameter of the kernel (a tuple), which a
# GPU thread can unroll. FinancialMonteCarlo writes it LogNormalMixture(η, λ) (η and λ tuples). The kernel also prices the
# shifted mixture (shifted.jl): S_T = A_T + s, with A_T the mixture.
mixture_volatilities(model::LogNormalMixture) = model.η
mixture_component_weights(model::LogNormalMixture) = (model.λ..., 1 - sum(model.λ))

analytic_price_type(model::LogNormalMixture) = float(promote_type(eltype(model.η), eltype(model.λ)))

function analytic_kernel(model::LogNormalMixture, S0, r, d, T)
    F = S0 * exp((r - d) * T)
    return LognormalMixtureKernel(F, zero(F), mixture_volatilities(model), mixture_component_weights(model), r, T)
end

# Every field is typed by a type parameter of its own (the tuples too, not NTuple{N, V}): on the device Zygote
# differentiates the fields of a broadcast callable by rebuilding it with dual numbers, which a field of a composite
# type such as NTuple{N, V} cannot hold (it returned `nothing`, FinancialCalibrator#41), nor a parameter bounded by another one: N is set by
# the outer constructor.
"""
    LognormalMixtureKernel(F, shift, σ, w, r, T)

The price of a European option on ``S_T = A_T + s`` (`s` the shift) where ``A_T`` is a mixture of lognormals of forward
`F`: with weight `w[j]` its volatility is `σ[j]`, each priced by Black's formula (`blkprice` of FinancialToolbox). The
strike of ``A`` is ``κ = K - s``; when ``κ ≤ 0`` the call is a forward (always exercised) and the put is worthless.
"""
struct LognormalMixtureKernel{N, F_, S, Σ, W, R, T_}
    F::F_
    shift::S
    σ::Σ
    w::W
    r::R
    T::T_
end
LognormalMixtureKernel(F, shift, σ::NTuple{N, Any}, w::NTuple{N, Any}, r, T) where {N} = LognormalMixtureKernel{N, typeof(F), typeof(shift), typeof(σ), typeof(w), typeof(r), typeof(T)}(F, shift, σ, w, r, T)

# Σⱼ w[j] blkprice(σ[j]), unrolled at compile time into nested muladds. Not `sum(map(closure, w, σ))`: here Zygote did not
# infer its pullback (a minimal `map` over tuples it does infer, the cause is not pinned down), and one uninferred
# pullback makes the whole gradient dynamic (FinancialCalibrator#39: with the
# `promote` below, the Zygote gradient of a price is 1.4 times the price instead of ~30 times; Mooncake and Enzyme unchanged).
@generated function mixture_price(F, κ, r, T, σ::NTuple{N, Any}, w::NTuple{N, Any}, isCall) where {N}
    ex = :(w[$N] * blkprice(F, κ, r, T, σ[$N], isCall))
    for j = (N-1):-1:1
        ex = :(muladd(w[$j], blkprice(F, κ, r, T, σ[$j], isCall), $ex))
    end
    return ex
end

@inline function (k::LognormalMixtureKernel)(K, isCall)
    κ = K - k.shift
    positive = κ > 0
    # any positive strike where κ ≤ 0: that branch is discarded, it must only stay finite (and so its derivatives)
    κ⁺ = ifelse(positive, κ, one(κ))
    mixture = mixture_price(k.F, κ⁺, k.r, k.T, k.σ, k.w, isCall)
    # no branch on isCall (FinancialCalibrator#39): `Bool * x` is a select with a strong zero, straight-line code for every AD backend
    linear = exp(-k.r * k.T) * (isCall * (k.F - κ))
    # `promote`, not `oftype(mixture, linear)`: Zygote's pullback of `oftype` is not inferred, Base's `oftype` has an `isa`
    # branch (FluxML/Zygote.jl#1751, Zygote 0.7.18; FinancialCalibrator#39)
    return ifelse(positive, promote(mixture, linear)...)
end

# A smile on host arrays (D-004, #3): one broadcast of blkprice per component, which FinancialToolbox vectorizes, at the
# strikes of the mixture (κ⁺ as in the kernel), summed by nested muladds (fused into one broadcast, each blkprice
# evaluated first); the forward where κ ≤ 0. The prices of the kernel within a few ulps. From
# MIXTURE_BROADCAST_MIN_STRIKES strikes on: below, the broadcast of the kernel, since each of the dozen broadcasts has a
# fixed cost under reverse-mode AD (#5). Shifted mixture of two components, 16 strikes: the kernel's Zygote gradient
# 54 μs instead of 104, Mooncake's 7.6 instead of 9.9; from 32 strikes the broadcasts price 2.6× faster, Enzyme's
# gradient 2.4×, Mooncake's within 11%, Zygote's 1.3× slower up to 64 strikes (1.3× faster on 256).
const MIXTURE_BROADCAST_MIN_STRIKES = 32
mixture_broadcasts(opt::HostSmile) = length(opt.K) >= MIXTURE_BROADCAST_MIN_STRIKES
ChainRulesCore.@non_differentiable mixture_broadcasts(::Any)
@generated function mixture_prices(F, κ, r, T, σ::NTuple{N, Any}, w::NTuple{N, Any}, isCall) where {N}
    ex = :(w[$N] .* blkprice.(F, κ, r, T, σ[$N], isCall))
    for j = (N-1):-1:1
        ex = :(muladd.(w[$j], blkprice.(F, κ, r, T, σ[$j], isCall), $ex))
    end
    return ex
end
# the mixture where κ > 0, the forward elsewhere, in one type (`promote`, as the kernel)
@inline select_price(positive, mixture, linear) = ifelse(positive, promote(mixture, linear)...)
function analytic_prices(::Type{PT}, k::LognormalMixtureKernel, opt::HostSmile) where {PT}
    mixture_broadcasts(opt) || return kernel_prices(PT, k, opt)
    κ = opt.K .- k.shift
    positive = κ .> 0
    κ⁺ = ifelse.(positive, κ, one.(κ))
    mixture = mixture_prices(k.F, κ⁺, k.r, k.T, k.σ, k.w, opt.isCall)
    discount = exp(-k.r * k.T)
    return as_prices(PT, select_price.(positive, mixture, discount .* (opt.isCall .* (k.F .- κ))))
end

# The same prices with a stateless callable: the numbers of the kernel are broadcast arguments, not fields. Mooncake's
# CUDA broadcast refuses a callable with differentiable fields (FinancialCalibrator#41 group 3c), so its rule for `analytic_prices` on the
# device (FinancialClosedFormsCUDAMooncakeExt) differentiates this function instead. Not the default: Zygote's device
# broadcast infers its dual numbers for at most 10 arguments, a mixture of N components has 2N + 6.
struct MixturePrice{PT, N} end
@generated function (::MixturePrice{PT, N})(K, isCall, F, shift, r, T, σw::Vararg{Any, M}) where {PT, N, M}
    σ = Expr(:tuple, (:(σw[$j]) for j = 1:N)...)
    w = Expr(:tuple, (:(σw[$(N+j)]) for j = 1:N)...)
    return quote
        kernel = LognormalMixtureKernel(F, shift, $σ, $w, r, T)
        return PriceAs{PT, typeof(kernel)}(kernel)(K, isCall)
    end
end
stateless_prices(::Type{PT}, k::LognormalMixtureKernel{N}, opt::FinancialMonteCarlo.EuropeanOptionSmile) where {PT, N} = MixturePrice{PT, N}().(opt.K, opt.isCall, k.F, k.shift, k.r, k.T, k.σ..., k.w...)
