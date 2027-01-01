# Figures of the documentation, computed with the package at build time and saved as SVG in src/assets/figures, in a
# light and a dark variant: the stylesheet assets/figures.css shows the one of the theme of the reader.
using FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox, Plots, Printf, TOML
# GR draws without a display on the CI runner
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
gr()

const FIGURES = mkpath(joinpath(@__DIR__, "src", "assets", "figures"))

# The palette of the figures, in the order of its use: blue, teal, amber; `quiet` for the marks that are context. The diverging
# pair is blue below zero and amber above. The light variants are darker steps of the same hues.
const THEMES = (light = (series = ["#2563d9", "#0a8a6f", "#b86e0b"], quiet = "#a7adb8", ring = "#ffffff", text = "#1f2328", muted = "#5b6470", axis = "#b9b4ab", grid = "#e6e3de", floor = "#f3f1ec", mesh = ["#dfe5f0", "#8fa9d6"], diverging = ["#2563d9", "#f1efeb", "#c47a12"], ramp = ["#9db8ec", "#2563d9", "#12306b"]), dark = (series = ["#4f8cff", "#00d4aa", "#ffb84d"], quiet = "#5a6684", ring = "#0b1020", text = "#f5f7fa", muted = "#a0aec0", axis = "#3a4466", grid = "#252d47", floor = "#151b2e", mesh = ["#1b2442", "#3d5596"], diverging = ["#4f8cff", "#1d2540", "#ffb84d"], ramp = ["#c3d6ff", "#4f8cff", "#2b4a8c"]))
# The second encoding of the series, for a reader who does not see the colours
const MARKERS = [:circle, :rect, :utriangle]

# 760 points wide, the column of the text: on a phone a figure scrolls inside its frame instead of getting too small to read (site.css)
function base_plot(theme; kwargs...)
    return plot(; size = (760, 430), background_color = :transparent, foreground_color_text = theme.muted, foreground_color_guide = theme.muted, foreground_color_axis = theme.axis, foreground_color_border = theme.axis, foreground_color_legend = nothing, legend_background_color = :transparent, legendfontcolor = theme.text, titlefontcolor = theme.text, gridcolor = theme.grid, gridalpha = 1, gridlinewidth = 1, framestyle = :axes, fontfamily = "sans-serif", titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 10, titlelocation = :left, left_margin = 3Plots.mm, bottom_margin = 3Plots.mm, kwargs...)
end

function save_themes(draw, name)
    for (theme_name, theme) in pairs(THEMES)
        savefig(draw(theme), joinpath(FIGURES, "$name-$theme_name.svg"))
    end
end

# The @example blocks of a page, run in a module of their own up to the one that defines `last_name`, so that a figure
# shows the data of the page without a copy of its code. The bindings are newer than this function: they are read in
# the latest world.
function page_module(page_name, block_name, last_name)
    page = read(joinpath(@__DIR__, "src", page_name), String)
    # not the name of the block alone: a page may give it to a variable, and a module has its own name as a constant
    example = Module(Symbol(block_name, :_page))
    for block in eachmatch(Regex("```@example $block_name\\r?\\n(.*?)```", "s"), page)
        Base.include_string(example, block.captures[1])
        Base.invokelatest(isdefined, example, last_name) && break
    end
    return example
end
"The variables `names` of a page, as a named tuple."
from_page(page, names...) = Base.invokelatest(() -> NamedTuple{names}(map(name -> getfield(page, name), names)))

# The picture of the home page, an SVG written by hand: the implied volatilities of the @example block of index.md, a line for each shift
function hero_svg(theme, (; strikes, shifts, smiles))
    W, H, left, right, top, bottom = 960, 720, 84, 800, 50, 640
    low, high = 0.10, 0.02 * ceil(maximum(maximum, smiles) / 0.02)
    X(k) = muladd(right - left, (k - first(strikes)) / (last(strikes) - first(strikes)), left)
    Y(s) = muladd(bottom - top, (high - s) / (high - low), top)
    label(x, y, s; anchor = "middle", colour = theme.muted) = @sprintf("<text x=\"%.1f\" y=\"%.1f\" fill=\"%s\" font-size=\"21\" text-anchor=\"%s\">%s</text>", x, y, colour, anchor, s)
    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">""")
    for s = 0.10:0.05:high
        print(io, "<line x1=\"$left\" y1=\"$(Y(s))\" x2=\"$right\" y2=\"$(Y(s))\" stroke=\"$(theme.grid)\"/>", label(left - 12, Y(s) + 7, "$(round(Int, 100s))%"; anchor = "end"))
    end
    foreach(k -> print(io, label(X(k), bottom + 36, string(k))), 60:20:140)
    print(io, label((left + right) / 2, bottom + 70, "strike, for a spot of 100"), label(left - 54, top - 20, "implied volatility"; anchor = "start"))
    for (j, (shift, smile)) in enumerate(zip(shifts, smiles))
        points = join((@sprintf("%.1f,%.1f", X(k), Y(s)) for (k, s) in zip(strikes, smile)), " ")
        colour = (theme.series[1], theme.quiet, theme.series[3])[j]
        print(io, "<polyline points=\"$points\" fill=\"none\" stroke=\"$colour\" stroke-width=\"5\" stroke-linejoin=\"round\"/>")
        print(io, label(right + 14, Y(last(smile)) + 7, shift == 0 ? "no shift" : "shift $(shift < 0 ? "−" : "+")$(abs(shift))"; anchor = "start", colour = theme.text))
    end
    print(io, "</svg>")
    return String(take!(io))
end
let page = from_page(page_module("index.md", "home", :smiles), :strikes, :shifts, :smiles)
    for (name, theme) in pairs(THEMES)
        write(joinpath(FIGURES, "hero-$name.svg"), hero_svg(theme, page))
    end
end

# ---------- Times, measured by hand: src/assets/measurements.toml ----------

const MEASURED = TOML.parsefile(joinpath(@__DIR__, "src", "assets", "measurements.toml"))
measured_note() = HTML("<p class=\"fc-machine\">Measured on $(MEASURED["measured"]) with $(MEASURED["versions"]), on a laptop ($(MEASURED["cpu"])). The mixtures have three volatilities.</p>")
time_text(t) = @sprintf("%.3g μs", t)

"Horizontal bars with their value at the end: no axis, a colour for each bar."
function bars(theme, names, values; title, colors, text_of = time_text, kwargs...)
    n = length(names)
    p = base_plot(theme; title, legend = false, grid = false, xticks = false, xaxis = false, yticks = (1:n, names), yflip = true, ylims = (0.4, n + 0.6), xlims = (0, 1.35 * maximum(values)), tickfontsize = 10, kwargs...)
    bar!(p, 1:n, values; orientation = :horizontal, bar_width = 0.5, color = colors, linewidth = 0)
    for (i, x) in enumerate(values)
        annotate!(p, muladd(0.02, maximum(values), x), i, text(text_of(x), 10, theme.text, :left))
    end
    return p
end

save_themes("gradient") do theme
    data = MEASURED["gradient"]
    panels = [bars(theme, data["packages"], data[key]; title, colors = [theme.quiet; fill(theme.series[1], 3)]) for (key, title) in (("black_scholes", "Black–Scholes"), ("mixture", "Mixture with a shift"))]
    plot(panels...; layout = (1, 2), size = (820, 230), background_color = :transparent, left_margin = 5Plots.mm)
end
save_themes("smile") do theme
    data = MEASURED["smile"]
    strikes = data["strikes"]
    p = base_plot(theme; title = "Time of a smile, by number of options", xscale = :log10, yscale = :log10, xlims = (0.8, 2e5), ylims = (0.15, 300), xticks = (strikes, ["1", "100", "1,000"]), yticks = ([1, 10, 100], ["1 μs", "10 μs", "100 μs"]), xlabel = "options", legend = false, size = (760, 380))
    for (key, name, colour, style) in (("mixture_float64", "mixture, Float64", 1, :solid), ("mixture_float32", "mixture, Float32", 1, :dash), ("black_scholes_float64", "Black–Scholes, Float64", 2, :solid), ("black_scholes_float32", "Black–Scholes, Float32", 2, :dash))
        plot!(p, strikes, data[key]; color = theme.series[colour], linewidth = 2.5, linestyle = style, marker = MARKERS[colour], markersize = 6, markerstrokecolor = theme.ring, markerstrokewidth = 1)
        nudge = key == "mixture_float32" ? 1.25 : key == "black_scholes_float64" ? 0.8 : 1
        annotate!(p, 1500, nudge * last(data[key]), text(name, 10, theme.text, :left))
    end
    p
end
