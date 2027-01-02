# Benchmark suite of FinancialClosedForms.jl, `SUITE`, which AirspeedVelocity.jl compares with master on every pull request (Benchmark.yml). A row for each path of the
# package: how a row is chosen is in benchmark/CONTEXT.md. The mixture is the shifted one everywhere: without the shift it runs the same kernel.
#   smile      the prices of a smile, next to the same prices written with blsprice (the overhead of the pricer interface), and of cash-or-nothing options
#   surface    9 maturities of 11 strikes on curves, as in a calibration: the prices, the same on a plan, and the gradient in the parameters and the spot
#   gradients  of a smile of 100 prices, for each back-end
using FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox, BenchmarkTools, Enzyme, ForwardDiff, Zygote, Mooncake
const FMC = FinancialMonteCarlo
# half a second per benchmark, set before the suite is built: each benchmark copies the parameters when it is created
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5

# from the parameters of the model
const MODELS = ("Black-Scholes" => (x -> BlackScholesProcess(x[1]), [0.2]), "Shifted mixture" => (x -> ShiftedProcess(LogNormalMixture((x[1], x[2], x[3]), (x[4], x[5])), x[6]), [0.2, 0.25, 0.3, 0.2, 0.3, -0.1]))
const NUMBER_TYPES = (Float64, Float32)

strikes(F, n) = collect(range(F(60), F(160); length = n))
smile(F, n) = FMC.EuropeanOptionSmile(one(F), strikes(F, n), strikes(F, n) .>= 100)
binary_smile(F, n) = FMC.BinaryEuropeanOptionSmile(one(F), strikes(F, n), strikes(F, n) .>= 100)
# one strike is a loop of one: what the interface costs by itself
at_the_money(F) = FMC.EuropeanOptionSmile(one(F), [F(100)], [true])

const SUITE = BenchmarkGroup()
for (name, (model_of, x0)) in MODELS, F in NUMBER_TYPES
    market = (model_of(F.(x0)), Underlying(F(100), F(0.02)), ZeroRate(F(0.01)), AnalyticMethod())
    SUITE["smile"]["$name, 1000 strikes, $F"] = @benchmarkable pricer($(market)..., $(smile(F, 1000)))
    SUITE["smile"]["$name, cash or nothing, 1000 strikes, $F"] = @benchmarkable pricer($(market)..., $(binary_smile(F, 1000)))
    F == Float64 && (SUITE["smile"]["$name, 1 strike"] = @benchmarkable pricer($(market)..., $(at_the_money(F))))
end
for F in NUMBER_TYPES
    opt = smile(F, 1000)
    SUITE["smile"]["blsprice, 1000 strikes, $F"] = @benchmarkable blsprice.($(F(100)), $(opt.K), $(F(0.01)), $(F(1)), $(F(0.2)), $(F(0.02)), $(opt.isCall))
end

const MATURITIES = collect(0.25:0.25:2.25)
surface(F) = FMC.EuropeanOptionSurface(F.(MATURITIES), [strikes(F, 11) for _ in MATURITIES], [strikes(F, 11) .>= 100 for _ in MATURITIES])
curve(F, r) = ImpliedCurve(F.(r .+ 0.001 .* MATURITIES), F.(MATURITIES))
function add_gradients!(group, f, x)
    group["ForwardDiff"] = @benchmarkable ForwardDiff.gradient($f, $x)
    group["Zygote"] = @benchmarkable Zygote.gradient($f, $x)
    group["Mooncake"] = @benchmarkable Mooncake.value_and_gradient!!($(Mooncake.prepare_gradient_cache(f, x)), $f, $x)
    group["Enzyme"] = @benchmarkable Enzyme.gradient($(Enzyme.set_runtime_activity(Enzyme.Reverse)), $(Enzyme.Const(f)), $x)
    return group
end
for (name, (model_of, x0)) in MODELS
    for F in NUMBER_TYPES
        und, rate = Underlying(F(100), curve(F, 0.02)), ZeroRate(curve(F, 0.01))
        SUITE["surface"][name]["prices, $F"] = @benchmarkable pricer($(model_of(F.(x0))), $und, $rate, $(AnalyticMethod()), $(surface(F)))
    end
    # the parameters and the spot, as the loss of a calibration: on the plan, new parameters at each call
    quotes, dividend, rate = surface(Float64), curve(Float64, 0.02), ZeroRate(curve(Float64, 0.01))
    plan = init(AnalyticMethod(), model_of(x0), Underlying(100.0, dividend), rate)
    on_plan(x) = sum(solve(with_model(plan, model_of(x)), quotes))
    total(x) = sum(pricer(model_of(x), Underlying(x[end], dividend), rate, AnalyticMethod(), quotes))
    SUITE["surface"][name]["plan"] = @benchmarkable $on_plan($x0)
    add_gradients!(SUITE["surface"][name], total, [x0; 100.0])
    SUITE["surface"][name]["ForwardDiff, second derivatives"] = @benchmarkable ForwardDiff.hessian($total, $([x0; 100.0]))

    one_smile = smile(Float64, 100)
    weights = collect(range(1.0, 2.0; length = 100))
    weighted(x) = sum(weights .* pricer(model_of(x), Underlying(x[end], 0.02), ZeroRate(0.01), AnalyticMethod(), one_smile))
    add_gradients!(SUITE["gradients"][name], weighted, [x0; 100.0])
end
