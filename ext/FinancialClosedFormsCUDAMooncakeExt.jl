# Mooncake on the device (FinancialCalibrator#41 group 3c, #7): Mooncake's CUDA broadcast refuses a callable with
# differentiable fields, and the closed form broadcasts its kernel over the strikes. This rule prices the smile once with
# every number of the kernel (map_kernel_leaves) and the strike seeded as Mooncake's own dual numbers, one partial each,
# and reads the derivatives from them: one device broadcast and one reduction per number, for every kernel. Only on the
# device: on the host the smiles go through FinancialToolbox's vectorized blsprice and its rules.
module FinancialClosedFormsCUDAMooncakeExt

using CUDA: CuArray
using FinancialMonteCarlo: BaseProcess, EuropeanOptionSmile
using FinancialClosedForms: FinancialClosedForms, BlackScholesKernel, LognormalMixtureKernel, analytic_kernel, kernel_cotangent, kernel_leaf_count, map_kernel_leaves
using Mooncake: Mooncake, CoDual, NoRData, primal, tangent, rdata, zero_rdata, zero_tangent, primal_to_tangent!!, @is_primitive, DefaultCtx, ReverseMode
using Mooncake.Nfwd: NDual

@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialClosedForms.analytic_prices), Type, Union{BlackScholesKernel, LognormalMixtureKernel}, EuropeanOptionSmile{<:Any, <:Any, <:CuArray}}

onehot(::Type{T}, j, ::Val{P}) where {T, P} = ntuple(i -> T(i == j), Val(P))
# The kernel on duals and the strike seeded as the last partial: an isbits callable, which the device broadcast captures
struct SeededPrice{K, P}
    kernel::K
end
@inline function (s::SeededPrice{K, P})(strike, isCall) where {K, P}
    T = typeof(strike)
    return s.kernel(NDual(strike, onehot(T, P, Val(P))), isCall)
end
value_of(v::NDual) = v.value
partial_of(v::NDual, j) = v.partials[j]

function Mooncake.rrule!!(::CoDual{typeof(FinancialClosedForms.analytic_prices)}, PT::CoDual, kernel::CoDual, opt::CoDual)
    k, o = primal(kernel), primal(opt)
    T = eltype(o.K)
    P = kernel_leaf_count(typeof(k)) + 1
    dual_kernel = map_kernel_leaves((x, j) -> NDual(T(x), onehot(T, j, Val(P))), k)
    z = SeededPrice{typeof(dual_kernel), P}(dual_kernel).(o.K, o.isCall)
    y = convert.(primal(PT), value_of.(z))
    ȳ = zero(y)
    function analytic_prices_pullback(::NoRData)
        dK = tangent(opt).data.K
        dK .+= ȳ .* partial_of.(z, P)
        cotangents = ntuple(j -> sum(ȳ .* partial_of.(z, j)), Val(P - 1))
        dk = rdata(primal_to_tangent!!(zero_tangent(k), kernel_cotangent((x, j) -> oftype(x, cotangents[j]), k)))
        # the smile: its strikes above (fdata); its maturity enters through the kernel, so zero here
        return NoRData(), NoRData(), dk, zero_rdata(o)
    end
    return CoDual(y, ȳ), analytic_prices_pullback
end

# The quotes of several maturities (quote_prices): the numbers of the model, the spot, then the strike, the rate, the dividend yield and the
# maturity of the quote, one partial each, in one broadcast as above.
@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialClosedForms.model_quote_prices), Type, BaseProcess, Number, CuArray, CuArray, CuArray, CuArray, CuArray}

struct SeededQuote{M, P}
    model::M
end
@inline function (s::SeededQuote{M, P})(S0, K, r, d, T, isCall) where {M, P}
    seeded(x, j) = NDual(x, onehot(typeof(x), P - 4 + j, Val(P)))
    return analytic_kernel(s.model, S0, seeded(r, 2), seeded(d, 3), seeded(T, 4))(seeded(K, 1), isCall)
end

function Mooncake.rrule!!(::CoDual{typeof(FinancialClosedForms.model_quote_prices)}, PT::CoDual, model::CoDual, S0::CoDual, K::CoDual, r::CoDual, d::CoDual, T::CoDual, isCall::CoDual)
    m, E = primal(model), eltype(primal(K))
    P = kernel_leaf_count(typeof(m)) + 5
    dual_model = map_kernel_leaves((x, j) -> NDual(E(x), onehot(E, j, Val(P))), m)
    dual_spot = NDual(E(primal(S0)), onehot(E, P - 4, Val(P)))
    z = SeededQuote{typeof(dual_model), P}(dual_model).(dual_spot, primal(K), primal(r), primal(d), primal(T), primal(isCall))
    y = convert.(primal(PT), value_of.(z))
    ȳ = zero(y)
    function quote_prices_pullback(::NoRData)
        for (j, x) in enumerate((K, r, d, T))
            tangent(x) .+= ȳ .* partial_of.(z, P - 4 + j)
        end
        cotangents = ntuple(j -> sum(ȳ .* partial_of.(z, j)), Val(P - 4))
        dm = rdata(primal_to_tangent!!(zero_tangent(m), kernel_cotangent((x, j) -> oftype(x, cotangents[j]), m)))
        return NoRData(), NoRData(), dm, oftype(primal(S0), cotangents[P-4]), NoRData(), NoRData(), NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, ȳ), quote_prices_pullback
end

end # module
