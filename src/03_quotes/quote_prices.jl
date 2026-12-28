# The quotes of a whole surface in one broadcast: `pricer` prices the smile of one maturity, so a surface of ten maturities is ten broadcasts, ten
# kernels on the GPU, and their concatenation. Here every quote carries the rate, the dividend yield and the maturity of its smile.

"""
    quote_prices(model, S0, K, r, d, T, isCall)

The closed-form prices of European options of any strike and maturity on one underlying, in one broadcast. The option `j` has the strike `K[j]`,
the maturity `T[j]` and the flag `isCall[j]`; `r[j]` and `d[j]` are the zero rate and the dividend yield of its maturity, flat-equivalent. They are the prices
that [`pricer`](@ref) with an [`AnalyticMethod`](@ref) gives for the smile of each maturity, within a few ulps, in the order of the quotes. The arrays live where the prices
are computed: with `CuArray`s it is one kernel on the GPU.

It is what a calibration needs at each evaluation of its loss: the arrays depend on the market only and are built once.

# Arguments
- `model`: a model with a closed form (`BlackScholesProcess`, `LogNormalMixture`, or one of them in a `ShiftedProcess`).
- `S0`: the spot.
- `K`, `r`, `d`, `T`: the strikes, the zero rates, the dividend yields and the maturities, one entry per option.
- `isCall`: the call flags, one per option.
"""
function quote_prices(model::FinancialMonteCarlo.BaseProcess, S0::Number, K::AbstractVector, r::AbstractVector, d::AbstractVector, T::AbstractVector, isCall::AbstractVector)
    # the number type of the parameters is inferred, so the prices are too
    PT = float(promote_type(FinancialMonteCarlo.number_type(model), typeof(S0), eltype(K), eltype(r), eltype(d), eltype(T)))
    return model_quote_prices(PT, model, S0, K, r, d, T, isCall)
end

# The price of one quote: the kernel of its maturity, built in place. An isbits callable, which a GPU broadcast captures.
struct QuotePrice{PT, M}
    model::M
end
@inline function (q::QuotePrice{PT})(S0, K, r, d, T, isCall) where {PT}
    kernel = analytic_kernel(q.model, S0, r, d, T)
    return PriceAs{PT, typeof(kernel)}(kernel)(K, isCall)
end
model_quote_prices(::Type{PT}, model, S0, K, r, d, T, isCall) where {PT} = QuotePrice{PT, typeof(model)}(model).(S0, K, r, d, T, isCall)

# On host arrays the formulas of FinancialToolbox themselves, vectorized, as for a smile (D-004)
model_quote_prices(::Type{PT}, model::BlackScholesProcess, S0, K::Array, r, d, T, isCall) where {PT} = as_prices(PT, blsprice.(S0, K, r, T, model.σ, d, isCall))
shift_of(model::ShiftedProcess) = model.α
shift_of(model::LogNormalMixture) = false
function model_quote_prices(::Type{PT}, model::Union{LogNormalMixture, ShiftedProcess{<:LognormalMixtureModel}}, S0, K::Array, r, d, T, isCall) where {PT}
    mixture_broadcasts(K) || return QuotePrice{PT, typeof(model)}(model).(S0, K, r, d, T, isCall)
    α = shift_of(model)
    F = S0 .* exp.((r .- d) .* T)
    return as_prices(PT, shifted_mixture_prices((1 - α) .* F, α .* F, mixture_volatilities(model), mixture_component_weights(model), K, r, T, isCall))
end
