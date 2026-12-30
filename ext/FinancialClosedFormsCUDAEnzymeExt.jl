# Enzyme reverse mode on the device (#7): the same rule as FinancialClosedFormsCUDAMooncakeExt, with ForwardDiff's dual
# numbers. Enzyme does not differentiate the device broadcast of the kernel, which fails upstream (a float field in a
# broadcast over a CuArray, EnzymeAD/Enzyme.jl#3451, #3875): the rule prices the smile once on duals, one partial per
# number of the kernel and one for the strike, and reads the derivatives from them.
module FinancialClosedFormsCUDAEnzymeExt

using CUDA: CuArray
using FinancialMonteCarlo: BaseProcess, CudaMode, OptionSmile
using FinancialClosedForms: FinancialClosedForms, AnalyticKernel, SingleOption, analytic_kernel, kernel_cotangent, kernel_leaf_count, map_kernel_leaves
using EnzymeCore: Const, Active, Duplicated, Annotation
using EnzymeCore.EnzymeRules: EnzymeRules, RevConfigWidth, augmented_rule_return_type, needs_primal, needs_shadow, runtime_activity
using ForwardDiff: Dual, Partials, value, partials

struct DeviceTag end
const Smile = OptionSmile{<:SingleOption, <:Any, <:Any, <:CuArray}
const Kernel = AnalyticKernel

onehot(::Type{T}, j, ::Val{P}) where {T, P} = Partials(ntuple(i -> T(i == j), Val(P)))
struct SeededPrice{K, P}
    kernel::K
end
@inline (s::SeededPrice{K, P})(strike, isCall) where {K, P} = s.kernel(Dual{DeviceTag}(strike, onehot(typeof(strike), P, Val(P))), isCall)
partial_of(v, j) = partials(v, j)
# A cotangent added to the shadow of an array. With set_runtime_activity the shadow of an array that is constant at run time only is the
# array itself: it is left alone (rcalxrc08/FinancialToolbox.jl#133).
add_cotangent!(config, x, dx, g) = (runtime_activity(config) && dx === x) || (dx .+= g)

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

function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(FinancialClosedForms.analytic_prices)}, ::Type{RT}, tape, PT::Const, kernel::Annotation{<:Kernel}, opt::Annotation{<:Smile}) where {RT}
    z, ȳ = tape
    ȳ === nothing && return (nothing, kernel isa Active ? kernel_cotangent((x, j) -> zero(x), kernel.val) : nothing, nothing)
    P = kernel_leaf_count(typeof(kernel.val)) + 1
    opt isa Duplicated && add_cotangent!(config, opt.val.K, opt.dval.K, Broadcast.broadcasted(*, ȳ, Broadcast.broadcasted(partial_of, z, P)))
    # the tape comes back untyped: the assertion on each leaf gives Enzyme the concrete type of the kernel's cotangent
    dk = kernel isa Active ? kernel_cotangent((x, j) -> typeof(x)(sum(ȳ .* partial_of.(z, j)))::typeof(x), kernel.val) : nothing
    return (nothing, dk, nothing)
end

# The quotes of several maturities (quote_prices): the numbers of the model, the spot, then the strike, the rate, the dividend yield and the
# maturity of the quote, one partial each, in one broadcast as above.
struct SeededQuote{M, P}
    model::M
end
@inline function (s::SeededQuote{M, P})(S0, K, r, d, T, isCall) where {M, P}
    seeded(x, j) = Dual{DeviceTag}(x, onehot(typeof(x), P - 4 + j, Val(P)))
    return analytic_kernel(s.model, S0, seeded(r, 2), seeded(d, 3), seeded(T, 4))(seeded(K, 1), isCall)
end

function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(FinancialClosedForms.model_quote_prices)}, ::Type{RT}, PT::Const, model::Annotation{<:BaseProcess}, S0::Annotation{<:Number}, K::Annotation{<:CuArray}, r::Annotation{<:CuArray}, d::Annotation{<:CuArray}, T::Annotation{<:CuArray}, isCall::Annotation{<:CuArray}) where {RT}
    m, E = model.val, eltype(K.val)
    P = kernel_leaf_count(typeof(m)) + 5
    dual_model = map_kernel_leaves((x, j) -> Dual{DeviceTag}(E(x), onehot(E, j, Val(P))), m)
    z = SeededQuote{typeof(dual_model), P}(dual_model).(Dual{DeviceTag}(E(S0.val), onehot(E, P - 4, Val(P))), K.val, r.val, d.val, T.val, isCall.val)
    y = convert.(PT.val, value.(z))
    shadow = needs_shadow(config) ? zero(y) : nothing
    return augmented_rule_return_type(config, RT)(needs_primal(config) ? y : nothing, shadow, (z, shadow))
end

function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(FinancialClosedForms.model_quote_prices)}, ::Type{RT}, tape, PT::Const, model::Annotation{<:BaseProcess}, S0::Annotation{<:Number}, K::Annotation{<:CuArray}, r::Annotation{<:CuArray}, d::Annotation{<:CuArray}, T::Annotation{<:CuArray}, isCall::Annotation{<:CuArray}) where {RT}
    z, ȳ = tape
    P = kernel_leaf_count(typeof(model.val)) + 5
    ȳ === nothing || foreach(((j, x),) -> x isa Duplicated && add_cotangent!(config, x.val, x.dval, Broadcast.broadcasted(*, ȳ, Broadcast.broadcasted(partial_of, z, P - 4 + j))), ((1, K), (2, r), (3, d), (4, T)))
    cotangent(x, j) = ȳ === nothing ? zero(x) : typeof(x)(sum(ȳ .* partial_of.(z, j)))::typeof(x)
    dm = model isa Active ? kernel_cotangent(cotangent, model.val) : nothing
    return (nothing, dm, S0 isa Active ? cotangent(S0.val, P - 4) : nothing, nothing, nothing, nothing, nothing, nothing)
end

# A surface on the host in CudaMode (#23): the arrays of its quotes move to the device inside the call that is differentiated, and Enzyme fails on that copy
# (EnzymeAD/Enzyme.jl#4094, AssertionError num_inline_roots). The cotangent of the copy, moved back.
const HostArray = Union{Array, BitArray}
function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(FinancialClosedForms.quotes_in_mode)}, ::Type{RT}, x::Annotation{<:HostArray}, mode::Const{CudaMode}) where {RT}
    y = FinancialClosedForms.quotes_in_mode(x.val, mode.val)
    shadow = needs_shadow(config) ? zero(y) : nothing
    return augmented_rule_return_type(config, RT)(needs_primal(config) ? y : nothing, shadow, shadow)
end
function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(FinancialClosedForms.quotes_in_mode)}, ::Type{RT}, shadow, x::Annotation{<:HostArray}, mode::Const{CudaMode}) where {RT}
    x isa Duplicated && shadow !== nothing && add_cotangent!(config, x.val, x.dval, Array(shadow))
    return (nothing, nothing)
end
EnzymeRules.inactive(::typeof(FinancialClosedForms.host_positions), args...) = nothing

end # module
