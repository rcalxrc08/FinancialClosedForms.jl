# A theorem checked at build time with Symbolics: by Breeden and Litzenberger, the risk-neutral density of S_T at K is
# e^{rT} ∂²C/∂K². Applied to the closed form of the shifted lognormal mixture (pricer with AnalyticMethod), it must give
# the mixture of the lognormal densities of the components at the shifted strike, a nonnegative density: the prices are
# free of static arbitrage. The price is FinancialToolbox's blkprice traced with a symbolic strike, so the derivatives are
# exact, not finite differences. The same approach as the formulas of FinancialCalibrator.jl, FinancialFFT.jl and
# VibratoMonteCarlo.jl (docs/formulas.jl there).
using Symbolics, Markdown, Printf, FinancialToolbox, FinancialMonteCarlo, FinancialClosedForms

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
