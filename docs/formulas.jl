# The results of mixture.md checked at build time. Derived formulas come from FinancialToolbox's blkprice traced with Symbolics, so their derivatives are exact, not finite differences, and each is asserted against the package. The
# same approach as docs/formulas.jl of the other packages.
using Symbolics, Markdown, Printf, FinancialToolbox, FinancialMonteCarlo, FinancialClosedForms

# By Breeden and Litzenberger the risk-neutral density of S_T at K is e^{rT} ∂²C/∂K²: for the closed form of the shifted mixture it must be the mixture of the lognormal densities of the components at the shifted strike.
function breeden_litzenberger_check()
    S0, r, d, T, α = 100.0, 0.02, 0.01, 1.0, -0.2
    η, λ = (0.15, 0.35), (0.6,)
    w = (λ..., 1 - sum(λ))
    F = S0 * exp((r - d) * T)
    A, shift = (1 - α) * F, α * F
    model = ShiftedProcess(LogNormalMixture(η, λ), α)
    und = FinancialMonteCarlo.Underlying(S0, d)
    @variables K
    # the closed form of the package, traced: the mixture of Black prices of A at the shifted strike
    C = sum(w[j] * blkprice(A, K - shift, r, T, η[j]) for j in eachindex(η))
    density = build_function(exp(r * T) * expand_derivatives(Differential(K)(Differential(K)(C))), K; expression = Val(false))
    price = build_function(C, K; expression = Val(false))
    # the mixture of lognormal densities of A_T = A e^{-η²T/2 + η√T Z}, at κ = K - shift
    lognormal_density(κ, η) = exp(-(log(κ / A) + η^2 * T / 2)^2 / (2 * η^2 * T)) / (κ * η * sqrt(2π * T))
    mixture_density(k) = sum(w[j] * lognormal_density(k - shift, η[j]) for j in eachindex(η))
    rows = map((40.0, 60.0, 80.0, 100.0, 120.0, 150.0, 200.0)) do k
        @assert price(k) ≈ pricer(model, und, ZeroRate(r), AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(T, k)) rtol = 1e-12
        a, b = density(k), mixture_density(k)
        @assert a ≈ b rtol = 1e-9 "Breeden–Litzenberger at K = $k"
        @sprintf("| %g | %.10e | %.10e | %.1e |", k, a, b, abs(a / b - 1))
    end
    header = "| ``K`` | ``e^{rT}\\, \\partial^2_K C``, derived from the closed form | ``\\sum_j w_j\\, p_j(K - \\alpha F)``, the mixture of lognormal densities | relative difference |\n|:--|:--|:--|:--|"
    return Markdown.parse(join([header; collect(rows)], "\n"))
end

# Dupire's formula on the closed form of the mixture returns the local variance that FinancialMonteCarlo simulates (lnm_local_variance), the result of Brigo and Mercurio.
function dupire_check()
    F, η, λ = 100.0, (0.15, 0.35), (0.6, 0.4)
    @variables T K
    # no rates nor dividends: the forward is the spot, and Dupire's formula has no drift terms
    C = sum(λ[j] * blkprice(F, K, 0.0, T, η[j]) for j in eachindex(η))
    dupire = 2 * expand_derivatives(Differential(T)(C)) / (K^2 * expand_derivatives(Differential(K)(Differential(K)(C))))
    local_variance = build_function(dupire, T, K; expression = Val(false))
    price = build_function(C, T, K; expression = Val(false))
    model = LogNormalMixture(η, λ[1:(end-1)])
    logw = map((l, e) -> log(l) - log(e), λ, η)
    rows = map(((0.25, 80.0), (0.25, 100.0), (0.25, 120.0), (1.0, 70.0), (1.0, 100.0), (1.0, 140.0), (3.0, 60.0), (3.0, 180.0))) do (t, k)
        # the traced price is the closed form of the package
        @assert price(t, k) ≈ pricer(model, FinancialMonteCarlo.Underlying(F), ZeroRate(0.0), AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(t, k)) rtol = 1e-12
        a, b = local_variance(t, k), FinancialMonteCarlo.lnm_local_variance(log(k / F), t, η, logw)
        @assert a ≈ b rtol = 1e-10 "Dupire at T = $t, K = $k"
        @sprintf("| %g | %g | %.12f | %.12f | %.1e |", t, k, sqrt(a), sqrt(b), abs(a / b - 1))
    end
    header = "| ``T`` | ``K`` | ``\\sigma(T, K)``, Dupire on the closed form | ``\\sigma(T, K)``, simulated | relative difference of the variances |\n|:--|:--|:--|:--|:--|"
    return Markdown.parse(join([header; collect(rows)], "\n"))
end

# The expansion of the smile at the money: level, slope and curvature of the implied volatilities of the closed form, by central differences in the log-moneyness, against their limits for a small maturity.
function smile_expansion_check()
    η, λ, α = (0.12, 0.35), (0.6,), -0.3
    w = (λ..., 1 - sum(λ))
    m, q = sum(w .* η), sum(w ./ η)
    level, slope, curvature = (1 - α) * m, α * m / 2, (q - 1 / m) / (1 - α)
    model = ShiftedProcess(LogNormalMixture(η, λ), α)
    rows = map((0.01, 0.1, 0.5, 1.0, 4.0)) do T
        h = 0.005 * sqrt(T)
        strikes = 100 .* exp.([-h, 0.0, h])
        prices = pricer(model, FinancialMonteCarlo.Underlying(100.0), ZeroRate(0.0), AnalyticMethod(), EuropeanOptionSmile(T, strikes, fill(true, 3)))
        a, b, c = blsimpv.(100.0, strikes, 0.0, T, prices, 0.0)
        found = (b, (c - a) / 2h, T * (a - 2b + c) / h^2)
        T == 0.01 && @assert all(isapprox.(found, (level, slope, curvature); rtol = 1e-2)) "the expansion at T = $T"
        @sprintf("| %g | %.5f | %.5f | %.4f |", T, found...)
    end
    header = "| ``T`` | level ``\\sigma`` | slope ``\\partial_x \\sigma`` | ``T\\, \\partial_x^2 \\sigma`` |\n|:--|:--|:--|:--|"
    limit = @sprintf("| the limit | %.5f | %.5f | %.4f |", level, slope, curvature)
    return Markdown.parse(join([header; collect(rows); limit], "\n"))
end
