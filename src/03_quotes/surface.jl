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
    maturities, K, isCall = surface.T, quotes_in_mode(stored_quotes(surface.K), mode), quotes_in_mode(stored_quotes(surface.isCall), mode)
    # as strike_pricer: the curves may integrate in a wider type than the model
    FT = float(promote_type(typeof(und.S0), eltype(maturities)))
    r = flat_rates(FT, zero_rate.r, maturities)
    d = flat_rates(FT, FinancialMonteCarlo.dividend(und), maturities)
    # a number per maturity, spread over its quotes on the host and moved once: no kernel on the device
    maturity_of = host_positions(surface)
    of_quotes(x) = quotes_in_mode(over_quotes(x, maturity_of), mode)
    return quote_prices(model, und.S0, K, of_quotes(r), of_quotes(d), of_quotes(maturities), isCall)
end
# A number per maturity, spread over its quotes. A function of its own for its rule in the extension of Mooncake, which records each element otherwise (#27).
over_quotes(x, maturity_of) = x[maturity_of]
flat_rates(::Type{FT}, curve, maturities) where {FT} = [flat_rate(FT, curve, T) for T in maturities]
# Reverse rules for Zygote (#25), which traced each maturity also where only the model is differentiated: half the time of a Black–Scholes gradient. The rule of the integral of a
# curve is that of FinancialMonteCarlo; a curve without one, as the difference of two, is traced as before.
function ChainRulesCore.rrule(::typeof(flat_rates), ::Type{FT}, rate::Number, maturities) where {FT}
    flat_rates_pullback(dy) = (NoTangent(), NoTangent(), sum(unthunk(dy)), ZeroTangent())
    return flat_rates(FT, rate, maturities), flat_rates_pullback
end
function ChainRulesCore.rrule(::typeof(flat_rates), ::Type{FT}, curve::FinancialMonteCarlo.NodeCurve, maturities) where {FT}
    rates = flat_rates(FT, curve, maturities)
    # of integral(curve, T) / T
    function of_maturity(T, rate, dy)
        w = dy / T
        _, dcurve, dT = last(ChainRulesCore.rrule(FinancialMonteCarlo.integral, curve, T))(w)
        return dcurve, muladd(-w, rate, dT)
    end
    function flat_rates_pullback(dy)
        parts = of_maturity.(maturities, rates, unthunk(dy))
        return NoTangent(), NoTangent(), sum(first, parts), last.(parts)
    end
    return rates, flat_rates_pullback
end

# The quotes of a surface as one array, those between its first and last offset: the storage may be longer. Not `flatview`, typed as a union (the prices would
# not be inferred), and no branch between the storage and a copy: Enzyme cannot tell whether the result is constant (EnzymeRuntimeActivityError).
# A copy on the host, where a view would miss the vectorized formulas; elsewhere a view, which is an array of the device and costs no kernel.
stored_quotes(A) = quotes_between(fused(A), stored_range(A))
quotes_between(x::Union{Array, BitArray}, range) = x[range]
quotes_between(x::AbstractArray, range) = view(x, range)
function stored_range(A)
    offsets = FinancialMonteCarlo.maturity_offsets(A)
    return first(offsets):(last(offsets)-1)
end
ChainRulesCore.@non_differentiable stored_range(::Any)

# An array of the quotes where the mode computes. A function of its own for its rule in the extension of Enzyme on CUDA: Enzyme fails on the copy from the host to
# the device (EnzymeAD/Enzyme.jl#4094).
quotes_in_mode(x, mode) = FinancialMonteCarlo.to_mode(x, mode)

# The index of the maturity of each quote, on the host: those of a surface moved to the device are built again, not read back
host_positions(surface) = surface.maturity_of isa Array ? surface.maturity_of : FinancialMonteCarlo.maturity_indices(surface.K)
ChainRulesCore.@non_differentiable host_positions(::Any)
