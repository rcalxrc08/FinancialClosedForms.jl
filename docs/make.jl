using Documenter, FinancialClosedForms, FinancialMonteCarlo
# The figures are computed with the package at build time, in a light and a dark variant (figures.jl and
# assets/figures.css), in a module of their own.
module DocumentationFigures
include(joinpath(@__DIR__, "figures.jl"))
end
# The results derived with Symbolics and checked against the package (formulas.jl, called by the @eval blocks).
module DocumentationFormulas
include(joinpath(@__DIR__, "formulas.jl"))
end
makedocs(format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true", canonical = "https://rcalxrc08.github.io/FinancialClosedForms.jl/", assets = ["assets/figures.css", "assets/style.css", "assets/site.css", "assets/home.css", "assets/theme.js", "assets/page.js"], edit_link = "master"), repo = Remotes.GitHub("rcalxrc08", "FinancialClosedForms.jl"), sitename = "FinancialClosedForms.jl", modules = [FinancialClosedForms], checkdocs = :exports, pages = [
    "Home" => "index.md",
    "Guides" => ["Choose a model" => "models.md", "Derivatives, Float32 and GPUs" => "performance.md", "Add a model" => "adding_a_model.md"],
    "Explanation" => ["The lognormal mixture" => "mixture.md"],
    "Reference" => ["API" => "api.md"],
])
