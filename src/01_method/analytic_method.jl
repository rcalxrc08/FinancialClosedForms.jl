"""
    AnalyticMethod(; mode = SerialMode())

Pricing method selecting the closed-form pricer of a model, through the `pricer` interface of FinancialMonteCarlo:
`pricer(model, und, zero_rate, AnalyticMethod(), smile)`. Implemented for `BlackScholesProcess`, `LogNormalMixture`
and their shifted versions, `ShiftedProcess(model, α)` (the displaced diffusion and the shifted lognormal mixture). It
sits next to the numerical methods of the same interface (FinancialMonteCarlo's Monte Carlo, FinancialFFT's Fourier
methods), so a caller such as FinancialCalibrator switches between them by the method only. Like every method of
FinancialMonteCarlo it carries its execution mode: `FinancialMonteCarlo.CudaMode()` prices the strikes of a smile on the
GPU, in one broadcast.

# Arguments
- `mode`: the execution mode, `FinancialMonteCarlo.SerialMode()` (default) or `FinancialMonteCarlo.CudaMode()`.
"""
struct AnalyticMethod{modeType <: FinancialMonteCarlo.AbstractMode} <: FinancialMonteCarlo.AbstractMethod
    mode::modeType
end
AnalyticMethod(; mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = AnalyticMethod(mode)

# What the kernels of the models are: an isbits callable (K, isCall) -> price.
abstract type AnalyticKernel end

# The payoffs with a closed form. The kernel of a model prices a vanilla; that of a binary is made from it (binary.jl), so a model defines one kernel.
const SingleOption = Union{FinancialMonteCarlo.EuropeanOption, FinancialMonteCarlo.BinaryEuropeanOption}
const SingleSmile = FinancialMonteCarlo.OptionSmile{<:SingleOption}

# A model with a closed form defines one method:
#   analytic_kernel(model, S0, r, d, T): a callable (K, isCall) -> price, an isbits struct so that it is captured by a
#       GPU broadcast, with r and d the flat rates equivalent to the curves over the maturity T.
# Everything that depends on the parameters and not on the strike is computed once, in the kernel.

"""
    pricer(model, und, zero_rate, method::AnalyticMethod, opt)

Closed-form price of a `EuropeanOption` or of a `EuropeanOptionSmile`, or of a cash-or-nothing `BinaryEuropeanOption` or
`BinaryEuropeanOptionSmile`, which pays 1. The spot, the dividend curve and the rate curve
are those of the underlying `und` and of `zero_rate`, as for the numerical methods; the rate and the dividend are
flat-equivalent over the maturity of `opt`. The strikes of a smile go to the device of the mode of `method`: in
`CudaMode` the prices are computed on the GPU, one thread per strike.

# Arguments
- `model`: a model with a closed form (`BlackScholesProcess`, `LogNormalMixture`, or one of them in a `ShiftedProcess`).
- `und`: the `Underlying`, spot and dividend curve.
- `zero_rate`: the zero rate curve.
- `method`: an `AnalyticMethod`.
- `opt`: a `EuropeanOption` or a `BinaryEuropeanOption` (one price), a `EuropeanOptionSmile` or a `BinaryEuropeanOptionSmile` (one price per strike).
"""
function pricer(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::AnalyticMethod, opt_::Union{SingleOption, SingleSmile})
    opt = FinancialMonteCarlo.to_mode(opt_, FinancialMonteCarlo.execution_mode(method))
    price_of = strike_pricer(model, und, zero_rate, opt.T, eltype(opt.K))
    return analytic_prices(prices_type(price_of), payoff_kernel(opt, price_of.kernel), opt)
end
payoff_kernel(::Union{FinancialMonteCarlo.EuropeanOption, FinancialMonteCarlo.EuropeanOptionSmile}, kernel) = kernel

"""
    strike_pricer(model, und, zero_rate, T, ::Type{K})

The closed-form price of the European options of maturity `T` as a function of the strike: an isbits callable
`(K, isCall) -> price`, everything that does not depend on the strike computed once. It is what `pricer` broadcasts over
the strikes of a smile, for a caller that loops over strikes itself (FinancialCalibrator's loss on the host): the prices
of the kernel, bit for bit, and within a few ulps of those `pricer` gives for a smile on host arrays, which broadcasts
FinancialToolbox's formulas themselves (vectorized, #3).

# Arguments
- `model`: a model with a closed form.
- `und`: the `Underlying`, spot and dividend curve.
- `zero_rate`: the zero rate curve.
- `T`: the maturity.
- `K`: the number type of the strikes (it enters the type of the prices).
"""
function strike_pricer(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, T, ::Type{K}) where {K}
    S0 = und.S0
    # the curves may integrate in a wider type than the model (e.g. Float64 for a Float32 model)
    FT = float(promote_type(typeof(S0), typeof(T)))
    r = flat_rate(FT, zero_rate.r, T)
    d = flat_rate(FT, FinancialMonteCarlo.dividend(und), T)
    # the number type of the parameters is inferred, so the price is too, even when the kernel is not; those of the rates count: they may be the only
    # ones that carry derivatives (#15)
    PT = float(promote_type(FinancialMonteCarlo.number_type(model), FT, K, typeof(r), typeof(d)))
    kernel = analytic_kernel(model, S0, r, d, T)
    return PriceAs{PT, typeof(kernel)}(kernel)
end

# The constant rate with the integral of the curve up to the maturity T
flat_rate(::Type{FT}, curve, T) where {FT} = as_rate(FT, FinancialMonteCarlo.integral(curve, T) / T)

# A flat rate in the number type FT of the spot and of the maturity, unless it carries derivatives that FT does not hold: then as it is, since a dual
# number cannot be converted to a float (#15). The plain numbers by name, not AbstractFloat: Mooncake's NDual is an AbstractFloat with derivatives.
as_rate(::Type{FT}, x::Union{Base.IEEEFloat, BigFloat, Rational}) where {FT} = FT(x)
as_rate(::Type{FT}, x) where {FT} = holds_derivatives(FT, typeof(x)) ? convert(FT, x) : x
# Whether the promotion with X changes at most the precision of FT: in Float64, the promotion with X changes nothing. A constant for the compiler.
holds_derivatives(::Type{FT}, ::Type{X}) where {FT, X} = promote_type(FT, Float64, X) === promote_type(FT, Float64)

# The prices have the type computed by `pricer`. The number of components of a mixture is in the type of the model
# (FinancialMonteCarlo's LogNormalMixture holds tuples), so the kernel and its call are inferred: no assertion (FinancialCalibrator#35).
analytic_prices(::Type{PT}, kernel, opt::SingleOption) where {PT} = convert(PT, kernel(opt.K, opt.isCall))
# One broadcast that allocates its result, no `.=` into `similar`: Zygote cannot differentiate a mutation ("Mutating
# arrays is not supported"). The conversion to PT is an isbits callable, which a GPU broadcast captures (a closure over
# the type PT is not isbits); Zygote differentiates its fields on the host and, by dual numbers, on the device, where the
# price is a dual: hence the conversion to the promotion of PT and its type, PT for a plain number (FinancialCalibrator#41).
struct PriceAs{PT, K}
    kernel::K
end
@inline function (p::PriceAs{PT})(K, isCall) where {PT}
    price = p.kernel(K, isCall)
    return convert(promote_type(PT, typeof(price)), price)
end
kernel_prices(::Type{PT}, kernel, opt::SingleSmile) where {PT} = PriceAs{PT, typeof(kernel)}(kernel).(opt.K, opt.isCall)
analytic_prices(::Type{PT}, kernel, opt::SingleSmile) where {PT} = kernel_prices(PT, kernel, opt)
# A smile whose strikes and flags are host arrays: the models broadcast FinancialToolbox's `blsprice`/`blkprice`
# themselves, which FinancialToolbox ≥ 0.8.4 vectorizes over Float32/Float64 vectors (its D-012), the kernel being a
# scalar call per strike (D-004, #3). GPU and traced arrays keep the broadcast of the kernel above, on which the device
# rules are built (D-002). The flags may be a BitVector (`K .>= F`, as FinancialCalibrator builds them), which
# FinancialToolbox copies to an Array of Bool for the vectorized loop.
const HostSmile = FinancialMonteCarlo.EuropeanOptionSmile{<:Any, <:Any, <:Array, <:Union{Array, BitArray}}
# The prices of such a broadcast in the type of `pricer`, the promotion of PT and of their own (as PriceAs); no copy when
# it is theirs
as_prices(::Type{PT}, prices::AbstractArray) where {PT} = prices_of_type(promote_type(PT, eltype(prices)), prices)
prices_of_type(::Type{P}, prices::AbstractArray{P}) where {P} = prices
prices_of_type(::Type{P}, prices::AbstractArray) where {P} = convert.(P, prices)
prices_type(::PriceAs{PT}) where {PT} = PT

# The numbers of a kernel, or of a model, as leaves (#7): a number field is one leaf, a tuple of numbers one leaf per element, a model
# (that of a ShiftedProcess) or a kernel (that of a BinaryKernel) its own leaves, in field order. The device rules of the AD extensions seed every leaf as a dual number, price once
# on the duals and read every derivative from them: generic over the kernels and the models, no rule per model.
field_leaf_count(::Type{<:Number}) = 1
field_leaf_count(::Type{<:NTuple{N, Number}}) where {N} = N
const Nested = Union{FinancialMonteCarlo.BaseProcess, AnalyticKernel}
field_leaf_count(::Type{M}) where {M <: Nested} = kernel_leaf_count(M)
# generated: a constant, so that Val(count) is inferred
@generated kernel_leaf_count(::Type{K}) where {K} = sum(field_leaf_count, fieldtypes(K); init = 0)
# f on the leaves of a model, or of a kernel, inside another one, whose first leaf comes after J others: a callable, as the code of a generated function has no closure.
struct LeavesAfter{J, F}
    f::F
end
LeavesAfter{J}(f::F) where {J, F} = LeavesAfter{J, F}(f)
(l::LeavesAfter{J})(x, j) where {J} = l.f(x, J + j)
# One expression per field of K, every leaf x replaced by f(x, j), j its position; `rebuild` is the function that does it for a model inside K.
function rebuilt_fields(rebuild::Symbol, K)
    args = Any[]
    j = 0
    for (i, T) in enumerate(fieldtypes(K))
        if T <: Number
            j += 1
            push!(args, :(f(getfield(k, $i), $j)))
        elseif T <: Nested
            push!(args, :($rebuild(LeavesAfter{$j}(f), getfield(k, $i))))
            j += kernel_leaf_count(T)
        else
            push!(args, Expr(:tuple, (:(f(getfield(k, $i)[$m], $(j + m))) for m = 1:fieldcount(T))...))
            j += fieldcount(T)
        end
    end
    return args
end
# The kernel (or the model) rebuilt with every leaf x replaced by f(x, j): generated, so that j is a constant.
@generated map_kernel_leaves(f, k::K) where {K} = :($(Base.typename(K).wrapper)($(rebuilt_fields(:map_kernel_leaves, K)...)))
# Its cotangent, of the type of k, from the cotangents f(x, j) of the leaves, each of the type of x. Not through the constructor of a model, which
# checks its domain: the derivative in a volatility may be zero or negative.
@generated kernel_cotangent(f, k::K) where {K} = Expr(:new, K, rebuilt_fields(:kernel_cotangent, K)...)
