# A whole surface in one broadcast (#23): what a caller needs to price every quote on one plan, `solve(plan, surface)`, whatever the method.
# Without this method a surface is priced a maturity at a time: a broadcast for each, and on the device a kernel for each.

"""
    pricer(model, und, zero_rate, method::AnalyticMethod, surface::EuropeanOptionSurface)

Closed-form prices of the options of a surface, one per option in the order of `flatview(surface.K)`, in one broadcast: one kernel on the
GPU in `CudaMode`. They are the prices of the smile of each maturity, within a few ulps. The rate and the dividend yield are flat-equivalent
over each maturity, computed from the curves at every call, once per maturity.

# Arguments
- `model`: a model with a closed form (`BlackScholesProcess`, `LogNormalMixture`, or one of them in a `ShiftedProcess`).
- `und`: the `Underlying`, spot and dividend curve.
- `zero_rate`: the zero rate curve.
- `method`: an `AnalyticMethod`.
- `surface`: a `EuropeanOptionSurface`. A surface of binary options is priced a maturity at a time.
"""
function pricer(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::AnalyticMethod, surface::FinancialMonteCarlo.EuropeanOptionSurface)
    mode = FinancialMonteCarlo.execution_mode(method)
    # the flat arrays move to the mode, not the surface: its vectors of vectors are rebuilt with a type that is not inferred
    in_mode(x) = FinancialMonteCarlo.to_mode(x, mode)
    maturities, K, isCall, maturity_of = surface.T, in_mode(stored_quotes(surface.K)), in_mode(stored_quotes(surface.isCall)), in_mode(surface.maturity_of)
    # as strike_pricer: the curves may integrate in a wider type than the model
    FT = float(promote_type(typeof(und.S0), eltype(maturities)))
    r = flat_rates(FT, zero_rate.r, maturities)
    d = flat_rates(FT, FinancialMonteCarlo.dividend(und), maturities)
    of_quotes(x) = quote_values(x, maturity_of, mode)
    return quote_prices(model, und.S0, K, of_quotes(r), of_quotes(d), of_quotes(maturities), isCall)
end
flat_rates(::Type{FT}, curve, maturities) where {FT} = [flat_rate(FT, curve, T) for T in maturities]

# The quotes of a surface as one array, those between its first and last offset: the storage may be longer. Not `flatview`, typed as a union (the prices would
# not be inferred), and no branch between the storage and a copy: Enzyme cannot tell whether the result is constant (EnzymeRuntimeActivityError).
# A copy on the host, where a view would miss the vectorized formulas; elsewhere a view, which is an array of the device and costs no kernel.
function stored_quotes(A)
    offsets = FinancialMonteCarlo.maturity_offsets(A)
    return quotes_between(fused(A), first(offsets), last(offsets) - 1)
end
quotes_between(x::Union{Array, BitArray}, i, j) = x[i:j]
quotes_between(x::AbstractArray, i, j) = view(x, i:j)

# A number per maturity, spread over its quotes, where the mode has its arrays. In bounds: the surface built the positions from its maturities, and on
# the device the check is a reduction read back to the host.
quote_values(x::AbstractVector{T}, maturity_of, mode) where {T} = @inbounds FinancialMonteCarlo.array_type(mode){T}(x)[maturity_of]
quote_values(x::Vector, maturity_of::Array, mode) = x[maturity_of]
