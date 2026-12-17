# Mooncake on the device (FinancialCalibrator#41 group 3c, #7): Mooncake's CUDA broadcast refuses a callable with
# differentiable fields, and the closed form broadcasts its kernel over the strikes. This rule prices the smile once with
# every number of the kernel (map_kernel_leaves) and the strike seeded as Mooncake's own dual numbers, one partial each,
# and reads the derivatives from them: one device broadcast and one reduction per number, for every kernel. Only on the
# device: on the host the smiles go through FinancialToolbox's vectorized blsprice and its rules.
module FinancialClosedFormsCUDAMooncakeExt

using CUDA: CuArray
using FinancialMonteCarlo: EuropeanOptionSmile
using FinancialClosedForms: FinancialClosedForms, BlackScholesKernel, LognormalMixtureKernel, kernel_leaf_count, map_kernel_leaves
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
        dk = rdata(primal_to_tangent!!(zero_tangent(k), map_kernel_leaves((x, j) -> cotangents[j], k)))
        # the smile: its strikes above (fdata); its maturity enters through the kernel, so zero here
        return NoRData(), NoRData(), dk, zero_rdata(o)
    end
    return CoDual(y, ȳ), analytic_prices_pullback
end

end # module
