# Mooncake on the host (#27): the adjoint of the values of the maturities spread over their quotes, which Mooncake records element by element otherwise: 7 μs for 99 quotes,
# three times for each surface, a quarter of the gradient of a Black–Scholes loss.
module FinancialClosedFormsMooncakeExt

using FinancialClosedForms: over_quotes
using Mooncake: Mooncake, CoDual, NoRData, primal, tangent, @is_primitive, DefaultCtx, ReverseMode

@is_primitive DefaultCtx ReverseMode Tuple{typeof(over_quotes), Vector{<:Base.IEEEFloat}, Vector{Int}}

function Mooncake.rrule!!(::CoDual{typeof(over_quotes)}, x::CoDual{<:Vector{<:Base.IEEEFloat}}, maturity_of::CoDual{Vector{Int}})
    k, dx = primal(maturity_of), tangent(x)
    y = over_quotes(primal(x), k)
    dy = zero(y)
    function over_quotes_pullback(::NoRData)
        for i in eachindex(k, dy)
            dx[k[i]] += dy[i]
        end
        return NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, dy), over_quotes_pullback
end

end
