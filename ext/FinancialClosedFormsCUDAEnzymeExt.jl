# Enzyme reverse mode on the device (#7): the same rule as FinancialClosedFormsCUDAMooncakeExt, with ForwardDiff's dual
# numbers. Enzyme does not differentiate the device broadcast of the kernel, which fails upstream (a float field in a
# broadcast over a CuArray, EnzymeAD/Enzyme.jl#3451, #3875): the rule prices the smile once on duals, one partial per
# number of the kernel and one for the strike, and reads the derivatives from them.
module FinancialClosedFormsCUDAEnzymeExt

using CUDA: CuArray
using FinancialMonteCarlo: EuropeanOptionSmile
using FinancialClosedForms: FinancialClosedForms, BlackScholesKernel, LognormalMixtureKernel, kernel_leaf_count, map_kernel_leaves
using EnzymeCore: Const, Active, Duplicated, Annotation
using EnzymeCore.EnzymeRules: EnzymeRules, RevConfigWidth, augmented_rule_return_type, needs_primal, needs_shadow
using ForwardDiff: Dual, Partials, value, partials

struct DeviceTag end
const Smile = EuropeanOptionSmile{<:Any, <:Any, <:CuArray}
const Kernel = Union{BlackScholesKernel, LognormalMixtureKernel}

onehot(::Type{T}, j, ::Val{P}) where {T, P} = Partials(ntuple(i -> T(i == j), Val(P)))
struct SeededPrice{K, P}
    kernel::K
end
@inline (s::SeededPrice{K, P})(strike, isCall) where {K, P} = s.kernel(Dual{DeviceTag}(strike, onehot(typeof(strike), P, Val(P))), isCall)
partial_of(v, j) = partials(v, j)

function seeded_prices(k, o)
    T = eltype(o.K)
    P = kernel_leaf_count(typeof(k)) + 1
    dual_kernel = map_kernel_leaves((x, j) -> Dual{DeviceTag}(T(x), onehot(T, j, Val(P))), k)
    return SeededPrice{typeof(dual_kernel), P}(dual_kernel).(o.K, o.isCall), P
end

function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(FinancialClosedForms.analytic_prices)}, ::Type{RT}, PT::Const, kernel::Annotation{<:Kernel}, opt::Annotation{<:Smile}) where {RT}
    z, _ = seeded_prices(kernel.val, opt.val)
    y = convert.(PT.val, value.(z))
    shadow = needs_shadow(config) ? zero(y) : nothing
    # the concrete return type Enzyme expects for this configuration (a Union of the branches above is refused)
    return augmented_rule_return_type(config, RT)(needs_primal(config) ? y : nothing, shadow, (z, shadow))
end

function EnzymeRules.reverse(::RevConfigWidth{1}, ::Const{typeof(FinancialClosedForms.analytic_prices)}, ::Type{RT}, tape, PT::Const, kernel::Annotation{<:Kernel}, opt::Annotation{<:Smile}) where {RT}
    z, ȳ = tape
    ȳ === nothing && return (nothing, kernel isa Active ? map_kernel_leaves((x, j) -> zero(x), kernel.val)::typeof(kernel.val) : nothing, nothing)
    P = kernel_leaf_count(typeof(kernel.val)) + 1
    if opt isa Duplicated
        opt.dval.K .+= ȳ .* partial_of.(z, P)
    end
    # the tape comes back untyped: the assertion gives Enzyme the concrete type of the kernel's cotangent
    dk = kernel isa Active ? map_kernel_leaves((x, j) -> typeof(x)(sum(ȳ .* partial_of.(z, j))), kernel.val)::typeof(kernel.val) : nothing
    return (nothing, dk, nothing)
end

end # module
