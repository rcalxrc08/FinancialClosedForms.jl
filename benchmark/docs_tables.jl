# The tables of docs/src/performance.md, printed as markdown: the median times of the suite. By hand, on an idle machine:
#   julia --project=benchmark benchmark/docs_tables.jl
using Statistics
include(joinpath(@__DIR__, "benchmarks.jl"))

tune!(SUITE)
estimates = median(run(SUITE))
cell(estimate) = BenchmarkTools.prettytime(time(estimate))
function print_table(header, rows)
    println("\n| ", join(header, " | "), " |\n|", join((i <= 2 && header[i] in ("Model", "Type") ? ":--" : "--:" for i in eachindex(header)), "|"), "|")
    foreach(row -> println("| ", join(row, " | "), " |"), rows)
end

println("Julia $VERSION, $(strip(Sys.cpu_info()[1].model)), FinancialClosedForms $(pkgversion(FinancialClosedForms)), FinancialToolbox $(pkgversion(FinancialToolbox))")
print_table(["Model"; "Type"; [n == 1 ? "1 strike" : "$n strikes" for n in SIZES]], [[name; F; [cell(estimates["prices"][name][string(F)][n]) for n in SIZES]] for name in [first.(MODELS)...; "blsprice broadcast"] for F in NUMBER_TYPES])
const BACKENDS = ("ForwardDiff", "Mooncake", "Zygote")
print_table(["Model"; BACKENDS...], [[name; [cell(estimates["gradients"][name][backend]) for backend in BACKENDS]] for name in first.(MODELS)])
