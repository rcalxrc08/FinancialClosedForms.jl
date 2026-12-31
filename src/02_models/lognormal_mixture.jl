# The lognormal mixture: n lognormals with volatilities η and weights λ (n - 1 of them, the last weight is 1 - Σλ), so the
# mixture is a sum over n components of the same kind, and its arity is a type parameter of the kernel (a tuple), which a
# GPU thread can unroll. FinancialMonteCarlo writes it LogNormalMixture(η, λ) (η and λ tuples). The kernel also prices the
# shifted mixture (shifted.jl): S_T = A_T + s, with A_T the mixture.
mixture_volatilities(model::LogNormalMixture) = model.η
mixture_component_weights(model::LogNormalMixture) = (model.λ..., 1 - sum(model.λ))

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
struct LognormalMixtureKernel{N, F_, S, Σ, W, R, T_} <: AnalyticKernel
    F::F_
    shift::S
    σ::Σ
    w::W
    r::R
    T::T_
end
LognormalMixtureKernel(F, shift, σ::NTuple{N, Any}, w::NTuple{N, Any}, r, T) where {N} = LognormalMixtureKernel{N, typeof(F), typeof(shift), typeof(σ), typeof(w), typeof(r), typeof(T)}(F, shift, σ, w, r, T)

# Σⱼ w[j] price(σ[j]), `price` the formula of a component (`blkprice`, or `blkbin` of binary.jl), unrolled at compile time into nested muladds. Not `sum(map(closure, w, σ))`: here Zygote did not
# infer its pullback (a minimal `map` over tuples it does infer, the cause is not pinned down), and one uninferred
# pullback makes the whole gradient dynamic (FinancialCalibrator#39: with the
# `promote` below, the Zygote gradient of a price is 1.4 times the price instead of ~30 times; Mooncake and Enzyme unchanged).
@generated function mixture_price(price, F, κ, r, T, σ::NTuple{N, Any}, w::NTuple{N, Any}, isCall) where {N}
    ex = :(w[$N] * price(F, κ, r, T, σ[$N], isCall))
    for j = (N-1):-1:1
        ex = :(muladd(w[$j], price(F, κ, r, T, σ[$j], isCall), $ex))
    end
    return ex
end

@inline function (k::LognormalMixtureKernel)(K, isCall)
    κ = K - k.shift
    positive = κ > 0
    # any positive strike where κ ≤ 0: that branch is discarded, it must only stay finite (and so its derivatives)
    κ⁺ = ifelse(positive, κ, one(κ))
    mixture = mixture_price(blkprice, k.F, κ⁺, k.r, k.T, k.σ, k.w, isCall)
    # no branch on isCall (FinancialCalibrator#39): `Bool * x` is a select with a strong zero, straight-line code for every AD backend
    linear = exp(-k.r * k.T) * (isCall * (k.F - κ))
    # `promote`, not `oftype(mixture, linear)`: Zygote's pullback of `oftype` is not inferred, Base's `oftype` has an `isa`
    # branch (FluxML/Zygote.jl#1751, fixed in Zygote 0.7.20; FinancialCalibrator#39)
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
mixture_broadcasts(strikes) = length(strikes) >= MIXTURE_BROADCAST_MIN_STRIKES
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
    return as_prices(PT, mixture_smile_prices(k.F, k.shift, k.σ, k.w, opt.K, k.r, k.T, opt.isCall))
end
# The choice of the formula, in a function with a reverse rule: Zygote does not see the branch. It limits the size of the types that it records for one (its
# MAX_BRANCHY_PULLBACK_NODES), these two formulas are above the limit, and everything around them was dynamic: a fifth of the gradient of a loss (#27).
function mixture_smile_prices(F, shift, σ, w, K, r, T, isCall)
    mixture_broadcasts(K) || return LognormalMixtureKernel(F, shift, σ, w, r, T).(K, isCall)
    return shifted_mixture_prices(F, shift, σ, w, K, r, T, isCall)
end
# The forward, the shift, the rate and the maturity are numbers for a smile, vectors for the quotes of several maturities (quote_prices.jl)
function shifted_mixture_prices(F, shift, σ, w, K, r, T, isCall)
    κ = K .- shift
    positive = κ .> 0
    κ⁺ = ifelse.(positive, κ, one.(κ))
    mixture = mixture_prices(F, κ⁺, r, T, σ, w, isCall)
    # out of the broadcast below, which would compute the exponential of a smile again at every strike
    discount = exp.(-r .* T)
    return select_price.(positive, mixture, discount .* (isCall .* (F .- κ)))
end

# The price of a quote and its partial derivatives, those of FinancialToolbox's Black formula for each component: (price, those in (F, shift, K, r, T), in σ, in w)
weighted_sum(w::Tuple{Any}, x::Tuple{Any}) = w[1] * x[1]
weighted_sum(w::Tuple, x::Tuple) = muladd(w[1], x[1], weighted_sum(Base.tail(w), Base.tail(x)))
@inline function mixture_value_and_partials(F, shift, σ::NTuple{N, Any}, w::NTuple{N, Any}, K, r, T, isCall) where {N}
    κ = K - shift
    positive = κ > 0
    κ⁺ = ifelse(positive, κ, one(κ))
    components = map(s -> value_and_partials(blkprice, F, κ⁺, r, T, s, isCall), σ)
    prices = map(first, components)
    ∂F, ∂κ, ∂r, ∂T = ntuple(i -> weighted_sum(w, map(c -> last(c)[i], components)), Val(4))
    # the forward where κ ≤ 0
    discount = exp(-r * T) * isCall
    linear = discount * (F - κ)
    of_quote(mixture, forward) = ifelse(positive, promote(mixture, forward)...)
    in_strike = of_quote(∂κ, -discount)
    value = of_quote(weighted_sum(w, prices), linear)
    in_volatilities = map((c, x) -> of_quote(x * last(c)[5], zero(x)), components, w)
    in_weights = map(x -> of_quote(x, zero(x)), prices)
    return value, (of_quote(∂F, discount), -in_strike, in_strike, of_quote(∂r, -T * linear), of_quote(∂T, -r * linear)), in_volatilities, in_weights
end
# The cotangent of an argument of a broadcast: a sum for a number, one entry for each quote otherwise; `partial` takes the derivative out of the results of a quote
function cotangent_of(::Number, partial, Δ, results)
    total = zero(eltype(Δ)) * zero(partial(first(results)))
    @inbounds @simd for i in eachindex(Δ, results)
        total = muladd(Δ[i], partial(results[i]), total)
    end
    return total
end
cotangent_of(::AbstractArray, partial, Δ, results) = Δ .* partial.(results)
cotangent_of(x::Tuple, partial, Δ, results) = Tangent{typeof(x)}(ntuple(j -> cotangent_of(x[j], y -> partial(y)[j], Δ, results), Val(length(x)))...)
# no derivative in the shift of a model without one
cotangent_of(::Bool, partial, Δ, results) = NoTangent()

function ChainRulesCore.rrule(::typeof(mixture_smile_prices), F, shift, σ, w, K, r, T, isCall)
    results = broadcast((F, shift, K, r, T, isCall) -> mixture_value_and_partials(F, shift, σ, w, K, r, T, isCall), F, shift, K, r, T, isCall)
    function mixture_smile_prices_pullback(dy)
        Δ = unthunk(dy)
        of(x, i) = @thunk cotangent_of(x, y -> y[2][i], Δ, results)
        return NoTangent(), of(F, 1), of(shift, 2), cotangent_of(σ, y -> y[3], Δ, results), cotangent_of(w, y -> y[4], Δ, results), of(K, 3), of(r, 4), of(T, 5), NoTangent()
    end
    return first.(results), mixture_smile_prices_pullback
end
