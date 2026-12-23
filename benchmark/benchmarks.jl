# Benchmark suite of FinancialClosedForms.jl: the closed-form prices of a smile, per model, number of strikes and number
# type, against the same prices written directly with FinancialToolbox (the overhead of the pricer interface), and the
# gradients of a weighted sum of the prices with ForwardDiff, Zygote and Mooncake. Defines `SUITE`, which AirspeedVelocity.jl runs
# on every pull request (Benchmark.yml).
using FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox, BenchmarkTools, ForwardDiff, Zygote, Mooncake
# half a second per benchmark, set before the suite is built: each benchmark copies the parameters when it is created
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5

const T_ = 1.0
# x: the parameters of the model, then the spot, as a vector, so that the gradients are with respect to all of them
const MODELS = ("BlackScholes" => (x -> BlackScholesProcess(x[1]), [0.2]), "LogNormalMixture(3)" => (x -> LogNormalMixture((x[1], x[2], x[3]), (x[4], x[5])), [0.2, 0.25, 0.3, 0.2, 0.3]), "ShiftedLogNormalMixture(3)" => (x -> ShiftedProcess(LogNormalMixture((x[1], x[2], x[3]), (x[4], x[5])), x[6]), [0.2, 0.25, 0.3, 0.2, 0.3, -0.1]))
const SIZES = (1, 100, 1000)
const NUMBER_TYPES = (Float64, Float32)

# n strikes from 60 to 160 (one strike: at the money)
strikes(::Type{F}, n) where {F} = n == 1 ? [F(100)] : collect(range(F(60), F(160); length = n))
smile(::Type{F}, n) where {F} = (K = strikes(F, n); FinancialMonteCarlo.EuropeanOptionSmile(one(F), K, K .>= 100))
underlying(::Type{F}) where {F} = FinancialMonteCarlo.Underlying(F(100), F(0.02))
prices(model, und, zr, opt) = pricer(model, und, zr, AnalyticMethod(), opt)

const SUITE = BenchmarkGroup()
for (name, (model_of, x0)) in MODELS, F in NUMBER_TYPES, n in SIZES
    model, und, zr, opt = model_of(F.(x0)), underlying(F), ZeroRate(F(0.01)), smile(F, n)
    SUITE["prices"][name][string(F)][n] = @benchmarkable prices($model, $und, $zr, $opt)
end
# Black and Scholes written directly: the broadcast of blsprice over the strikes
for F in NUMBER_TYPES, n in SIZES
    opt = smile(F, n)
    SUITE["prices"]["blsprice broadcast"][string(F)][n] = @benchmarkable blsprice.($(F(100)), $(opt.K), $(F(0.01)), $(F(1)), $(F(0.2)), $(F(0.02)), $(opt.isCall))
end

# gradients of the weighted sum of 100 prices with respect to the parameters and the spot, Float64
for (name, (model_of, x0)) in MODELS
    opt = smile(Float64, 100)
    w = collect(range(1.0, 2.0; length = 100))
    f(x) = sum(w .* pricer(model_of(x), FinancialMonteCarlo.Underlying(x[end], 0.02), ZeroRate(0.01), AnalyticMethod(), opt))
    x = [x0; 100.0]
    SUITE["gradients"][name]["ForwardDiff"] = @benchmarkable ForwardDiff.gradient($f, $x)
    SUITE["gradients"][name]["Zygote"] = @benchmarkable Zygote.gradient($f, $x)
    cache = Mooncake.prepare_gradient_cache(f, x)
    SUITE["gradients"][name]["Mooncake"] = @benchmarkable Mooncake.value_and_gradient!!($cache, $f, $x)
end
