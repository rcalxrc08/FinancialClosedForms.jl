# Figures of the documentation, computed with the package at build time and saved as SVG in src/assets/figures, in a
# light and a dark variant: the stylesheet assets/figures.css shows the one of the theme of the reader. The palette and
# the base plot are those of the other sites (FinancialCalibrator.jl, FinancialFFT.jl).
using Plots, FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox
# GR draws without a display on the CI runner
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
gr()

const FIGURES = mkpath(joinpath(@__DIR__, "src", "assets", "figures"))
const THEMES = (light = (series = ["#2563d9", "#0a8a6f", "#b86e0b", "#0b7fb3", "#2f8a3c", "#c2456e"], text = "#1f2328", muted = "#5b6470", axis = "#b9b4ab", grid = "#e6e3de"), dark = (series = ["#4f8cff", "#00d4aa", "#ffb84d", "#38cfff", "#7ee787", "#ff6b9d"], text = "#f5f7fa", muted = "#a0aec0", axis = "#3a4466", grid = "#252d47"))
# The secondary encoding of the series: the light slots 3-5 are below 3:1 contrast on the surface.
const MARKERS = [:circle, :rect, :utriangle, :diamond, :dtriangle, :star5]

function base_plot(theme; kwargs...)
    return plot(; size = (760, 430), background_color = :transparent, foreground_color_text = theme.muted, foreground_color_guide = theme.muted, foreground_color_axis = theme.axis, foreground_color_border = theme.axis, foreground_color_legend = nothing, legend_background_color = :transparent, legendfontcolor = theme.text, titlefontcolor = theme.text, gridcolor = theme.grid, gridalpha = 1, gridlinewidth = 1, framestyle = :axes, fontfamily = "sans-serif", titlefontsize = 12, guidefontsize = 10, tickfontsize = 9, legendfontsize = 9, titlelocation = :left, left_margin = 4Plots.mm, bottom_margin = 4Plots.mm, kwargs...)
end

function save_themes(draw, name)
    for (theme_name, theme) in pairs(THEMES)
        savefig(draw(theme), joinpath(FIGURES, "$name-$theme_name.svg"))
    end
end

# The implied volatility smile of the shifted lognormal mixture for three shifts, against the flat smile of Black and
# Scholes: the mixture gives the convexity, the shift the skew. The prices come from pricer with AnalyticMethod, the
# implied volatilities from blsimpv.
function smile_figure(theme)
    S0, r, d, T = 100.0, 0.01, 0.0, 1.0
    und = FinancialMonteCarlo.Underlying(S0, d)
    strikes = collect(range(60.0, 160.0; length = 101))
    smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, strikes .>= S0 * exp((r - d) * T))
    models = ["Black and Scholes, σ = 20%" => BlackScholesProcess(0.2), "mixture, α = 0" => LogNormalMixture((0.12, 0.35), (0.6,)), "mixture, α = −0.3" => ShiftedProcess(LogNormalMixture((0.12, 0.35), (0.6,)), -0.3), "mixture, α = 0.3" => ShiftedProcess(LogNormalMixture((0.12, 0.35), (0.6,)), 0.3)]
    p = base_plot(theme; title = "Implied volatility of the closed-form prices, T = 1", xlabel = "strike", ylabel = "implied volatility", legend = :top)
    marked = 1:10:length(strikes)
    for (j, (label, model)) in enumerate(models)
        prices = pricer(model, und, ZeroRate(r), AnalyticMethod(), smile)
        vols = blsimpv.(S0, strikes, r, T, prices, d, smile.isCall)
        plot!(p, strikes, vols; label = nothing, color = theme.series[j], linewidth = 2)
        scatter!(p, strikes[marked], vols[marked]; label = label, color = theme.series[j], marker = MARKERS[j], markersize = 5, markerstrokewidth = 0)
    end
    return p
end
smile_figures() = save_themes(smile_figure, "smiles")
