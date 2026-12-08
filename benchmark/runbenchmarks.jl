# Runs the suite of benchmarks.jl and writes a summary.
#   julia --project=benchmark benchmark/runbenchmarks.jl
# Tuning parameters are read from (or, when missing or outdated, written to) benchmark/tune.json; results go to
# benchmark/results.json and benchmark/results.md (and to the GitHub job summary when run in GitHub Actions).
using BenchmarkTools, Printf, Statistics

BenchmarkTools.DEFAULT_PARAMETERS.seconds = parse(Float64, get(ENV, "BENCHMARK_SECONDS", "0.5"))
include(joinpath(@__DIR__, "benchmarks.jl"))

const TUNE_FILE = joinpath(@__DIR__, "tune.json")
const RESULTS_FILE = joinpath(@__DIR__, "results.json")
const REPORT_FILE = joinpath(@__DIR__, "results.md")

function load_or_tune!(suite)
    if isfile(TUNE_FILE)
        try
            loadparams!(suite, BenchmarkTools.load(TUNE_FILE)[1], :evals, :samples)
            println("Loaded tuning parameters from $TUNE_FILE")
            return suite
        catch e
            println("Tuning parameters in $TUNE_FILE do not match the suite ($(typeof(e))): tuning again")
        end
    end
    tune!(suite)
    BenchmarkTools.save(TUNE_FILE, params(suite))
    println("Saved tuning parameters to $TUNE_FILE")
    return suite
end

load_or_tune!(SUITE)
results = run(SUITE; verbose = false)
BenchmarkTools.save(RESULTS_FILE, results)
estimates = median(results)

cell(e) = BenchmarkTools.prettytime(time(e)) * " (" * string(allocs(e)) * " allocs)"
io = IOBuffer()
println(io, "## FinancialClosedForms.jl benchmarks\n")
println(io, "Median times (allocations). Julia $(VERSION), $(Sys.cpu_info()[1].model).\n")
println(io, "### Prices of a smile\n")
sizes = collect(SIZES)
println(io, "| Model | Type | ", join((n == 1 ? "1 strike" : "$n strikes" for n in sizes), " | "), " |")
println(io, "|:--|:--|", repeat("--:|", length(sizes)))
for name in [first.(MODELS)...; "blsprice broadcast"], F in NUMBER_TYPES
    row = [cell(estimates["prices"][name][string(F)][n]) for n in sizes]
    println(io, "| $name | $F | ", join(row, " | "), " |")
end
backends = ("ForwardDiff", "Zygote", "Mooncake")
println(io, "\n### Gradient of a weighted sum of 100 prices (parameters and spot, Float64)\n")
println(io, "| Model | ", join(backends, " | "), " |")
println(io, "|:--|", repeat("--:|", length(backends)))
for name in first.(MODELS)
    println(io, "| $name | ", join((cell(estimates["gradients"][name][b]) for b in backends), " | "), " |")
end

report = String(take!(io))
print(report)
write(REPORT_FILE, report)
haskey(ENV, "GITHUB_STEP_SUMMARY") && open(io -> write(io, report), ENV["GITHUB_STEP_SUMMARY"], "a")
println("\nSaved results to $RESULTS_FILE and $REPORT_FILE")
