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
    return as_prices(PT, mixture_quote_prices(S0, shift_of(model), mixture_volatilities(model), mixture_component_weights(model), K, r, d, T, isCall))
end
# The choice of the formula, with a reverse rule for the reason of mixture_smile_prices (#27)
struct MixtureQuote{A, Σ, W}
    α::A
    σ::Σ
    w::W
end
@inline function (q::MixtureQuote)(S0, K, r, d, T, isCall)
    F = S0 * exp((r - d) * T)
    return LognormalMixtureKernel((1 - q.α) * F, q.α * F, q.σ, q.w, r, T)(K, isCall)
end
function mixture_quote_prices(S0, α, σ, w, K, r, d, T, isCall)
    mixture_broadcasts(K) || return MixtureQuote(α, σ, w).(S0, K, r, d, T, isCall)
    F = S0 .* exp.((r .- d) .* T)
    return shifted_mixture_prices((1 - α) .* F, α .* F, σ, w, K, r, T, isCall)
end
# those of mixture_value_and_partials through the forward: (price, in (S0, α, K, r, d, T), in σ, in w)
@inline function quote_value_and_partials(S0, α, σ, w, K, r, d, T, isCall)
    growth = exp((r - d) * T)
    F = S0 * growth
    value, (∂A, ∂shift, ∂K, ∂r, ∂T), in_volatilities, in_weights = mixture_value_and_partials((1 - α) * F, α * F, σ, w, K, r, T, isCall)
    ∂F = muladd(1 - α, ∂A, α * ∂shift)
    F∂F = F * ∂F
    return value, (growth * ∂F, F * (∂shift - ∂A), ∂K, muladd(T, F∂F, ∂r), -T * F∂F, muladd(r - d, F∂F, ∂T)), in_volatilities, in_weights
end
function ChainRulesCore.rrule(::typeof(mixture_quote_prices), S0, α, σ, w, K, r, d, T, isCall)
    results = broadcast((S0, K, r, d, T, isCall) -> quote_value_and_partials(S0, α, σ, w, K, r, d, T, isCall), S0, K, r, d, T, isCall)
    function mixture_quote_prices_pullback(dy)
        Δ = unthunk(dy)
        of(x, i) = @thunk cotangent_of(x, y -> y[2][i], Δ, results)
        return NoTangent(), of(S0, 1), of(α, 2), cotangent_of(σ, y -> y[3], Δ, results), cotangent_of(w, y -> y[4], Δ, results), of(K, 3), of(r, 4), of(d, 5), of(T, 6), NoTangent()
    end
    return first.(results), mixture_quote_prices_pullback
end
