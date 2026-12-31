using Test
using FinancialClosedForms
using FinancialMonteCarlo
using FinancialToolbox
using ForwardDiff
using Zygote
using Mooncake
using Enzyme
using ADTypes
import DifferentiationInterface as DI
using Aqua
using ArraysOfArrays: VectorOfArrays, fused
import DualNumbers, HyperDualNumbers, TaylorSeries

const FCF = FinancialClosedForms

@testset "FinancialClosedForms" begin
    @testset "Aqua" begin
        Aqua.test_all(FinancialClosedForms)
    end

    S0, r, d, T = 100.0, 0.01, 0.03, 1.0
    und = FinancialMonteCarlo.Underlying(S0, d)
    zr = ZeroRate(r)

    @testset "Black and Scholes" begin
        σ = 0.2
        bs = BlackScholesProcess(σ)
        strikes = collect(40.0:10.0:250.0)
        for isCall in (true, false)
            smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, fill(isCall, length(strikes)))
            @test (@inferred pricer(bs, und, zr, AnalyticMethod(), smile)) ≈ blsprice.(S0, strikes, r, T, σ, d, isCall) rtol = 1e-12
        end
        @test (@inferred pricer(bs, und, zr, AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(T, 110.0))) ≈ blsprice(S0, 110.0, r, T, σ, d) rtol = 1e-12
        # a shifted lognormal mixture with no shift and equal volatilities is Black and Scholes
        smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, strikes .>= S0)
        @test pricer(ShiftedProcess(LogNormalMixture((σ, σ), (0.3,)), 0.0), und, zr, AnalyticMethod(), smile) ≈ pricer(bs, und, zr, AnalyticMethod(), smile) rtol = 1e-12
        # far out of the money, where 1 + erf cancels: the implied volatility is still recovered
        far = FinancialMonteCarlo.EuropeanOptionSmile(T, [20.0, 400.0], [false, true])
        prices = pricer(bs, und, zr, AnalyticMethod(), far)
        @test all(prices .> 0)
        @test blsimpv.(S0, [20.0, 400.0], r, T, prices, d, [false, true]) ≈ [σ, σ] rtol = 1e-6
        # the kernel calls blsprice: its Zygote pullback is inferred and equal to ForwardDiff
        for K in (80.0, 120.0), isCall in (true, false)
            k = FCF.analytic_kernel(bs, S0, r, d, T)
            price_of(k) = k(K, isCall)
            @test !occursin("Any", string(only(Base.return_types(Zygote.pullback, Tuple{typeof(price_of), typeof(k)}))))
            g = Zygote.gradient(price_of, k)[1]
            fd = ForwardDiff.gradient(x -> FCF.BlackScholesKernel(x...)(K, isCall), [k.S0, k.r, k.d, k.T, k.σ])
            @test [g.S0, g.r, g.d, g.T, g.σ] ≈ fd rtol = 1e-12
        end
        # Float32 in, Float32 out
        und32 = FinancialMonteCarlo.Underlying(100.0f0, 0.03f0)
        smile32 = FinancialMonteCarlo.EuropeanOptionSmile(1.0f0, Float32[90, 100, 110], [true, true, false])
        @test pricer(BlackScholesProcess(0.2f0), und32, ZeroRate(0.01f0), AnalyticMethod(), smile32) isa Vector{Float32}
    end

    @testset "Shifted lognormal mixture" begin
        strikes = [80.0, 100.0, 120.0]
        model = ShiftedProcess(LogNormalMixture((0.2, 0.25), (0.5,)), -0.1)
        calls = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, fill(true, 3))
        puts = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, fill(false, 3))
        pc = pricer(model, und, zr, AnalyticMethod(), calls)
        pp = pricer(model, und, zr, AnalyticMethod(), puts)
        @test all(pc .> 0)
        @test issorted(pc, rev = true)  # call prices decrease in strike
        # put-call parity
        @test pc .- pp ≈ S0 * exp(-d * T) .- strikes .* exp(-r * T)
        # a single option agrees with the smile
        @test pricer(model, und, zr, AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(T, 100.0)) ≈ pc[2]
        # and with the mixture of Black and Scholes prices on the shifted spot and strike
        shift = -0.1 * S0 * exp((r - d) * T)
        mixture(K, isCall) = 0.5 * blsprice(1.1 * S0, K - shift, r, T, 0.2, d, isCall) + 0.5 * blsprice(1.1 * S0, K - shift, r, T, 0.25, d, isCall)
        @test pc ≈ mixture.(strikes, true) rtol = 1e-12
        @test pp ≈ mixture.(strikes, false) rtol = 1e-12
        # a positive shift and a strike below it: the call is a forward, the put is worthless
        up = ShiftedProcess(LogNormalMixture((0.2, 0.25), (0.5,)), 0.5)
        low = FinancialMonteCarlo.EuropeanOptionSmile(T, [10.0, 10.0], [true, false])
        @test pricer(up, und, zr, AnalyticMethod(), low) ≈ [S0 * exp(-d * T) - 10.0 * exp(-r * T), 0.0]
        # a shift that leaves no mixture
        @test_throws DomainError pricer(ShiftedProcess(LogNormalMixture((0.2, 0.25), (0.5,)), 1.0), und, zr, AnalyticMethod(), calls)
        # the number of components is in the type of the model (tuples): the prices are inferred
        @test (@inferred pricer(model, und, zr, AnalyticMethod(), calls)) == pc
        @test (@inferred pricer(model, und, zr, AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(T, 100.0))) ≈ pc[2]
        # no shift: the mixture itself; one component: the displaced diffusion
        mixture_model = LogNormalMixture((0.2, 0.25), (0.5,))
        @test pricer(mixture_model, und, zr, AnalyticMethod(), calls) ≈ pricer(ShiftedProcess(mixture_model, 0.0), und, zr, AnalyticMethod(), calls) rtol = 1e-14
        displaced = ShiftedProcess(BlackScholesProcess(0.2), -0.1)
        @test pricer(displaced, und, zr, AnalyticMethod(), calls) ≈ pricer(ShiftedProcess(LogNormalMixture((0.2, 0.2), (0.5,)), -0.1), und, zr, AnalyticMethod(), calls) rtol = 1e-12
        # FinancialMonteCarlo simulates the Brigo–Mercurio local volatility, whose European prices are these closed forms
        sobol = MonteCarloConfiguration(2^14, 50; sampling = FinancialMonteCarlo.SobolMC())
        @test pricer(model, und, zr, sobol, calls) ≈ pc atol = 0.05
        # the kernel is straight code for Zygote (FinancialCalibrator#39): no branch, no tuple `map`, no `oftype`, so its
        # pullback is inferred; the gradient against ForwardDiff, also where κ ≤ 0
        for (m, K) in ((model, 100.0), (up, 10.0)), isCall in (true, false)
            k = FCF.analytic_kernel(m, S0, r, d, T)
            price_of(k) = k(K, isCall)
            @test !occursin("Any", string(only(Base.return_types(Zygote.pullback, Tuple{typeof(price_of), typeof(k)}))))
            g = Zygote.gradient(price_of, k)[1]
            fd = ForwardDiff.gradient(x -> FCF.LognormalMixtureKernel(x[1], x[2], (x[3], x[4]), (x[5], x[6]), r, T)(K, isCall), [k.F, k.shift, k.σ..., k.w...])
            @test [g.F, g.shift, g.σ..., g.w...] ≈ fd rtol = 1e-12
        end
    end

    @testset "gradients of a smile: Zygote and Mooncake against ForwardDiff" begin
        # the kernel on 5 strikes, the broadcasts of the formulas on 40 (#5)
        for strikes in ([80.0, 90.0, 100.0, 110.0, 120.0], collect(60.0:2.5:157.5))
            smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, strikes .>= S0)
            weights = collect(1.0:length(strikes))
            # x = [S0, η₁, η₂, λ₁, α, r]
            f(x) = sum(weights .* pricer(ShiftedProcess(LogNormalMixture((x[2], x[3]), (x[4],)), x[5]), FinancialMonteCarlo.Underlying(x[1], d), ZeroRate(x[6]), AnalyticMethod(), smile))
            x0 = [S0, 0.2, 0.3, 0.4, -0.1, r]
            reference = ForwardDiff.gradient(f, x0)
            @test Zygote.gradient(f, x0)[1] ≈ reference rtol = 1e-12
            cache = Mooncake.prepare_gradient_cache(f, x0)
            @test Mooncake.value_and_gradient!!(cache, f, x0)[2][2] ≈ reference rtol = 1e-12
        end
    end

    @testset "strike_pricer: the prices of pricer within ulps" begin
        # a smile on host arrays broadcasts blsprice/blkprice themselves, which FinancialToolbox vectorizes (#3): the
        # prices of the kernel, one strike at a time, within a few ulps (bit for bit with FinancialToolbox 0.8.3)
        strikes = [80.0, 100.0, 120.0]
        smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, [false, true, true])
        for model in (BlackScholesProcess(0.2), LogNormalMixture((0.2, 0.3), (0.4,)), ShiftedProcess(LogNormalMixture((0.2, 0.3), (0.4,)), -0.1))
            price_of = @inferred FCF.strike_pricer(model, und, zr, T, Float64)
            @test price_of.(strikes, smile.isCall) ≈ pricer(model, und, zr, AnalyticMethod(), smile) rtol = 1e-14
        end
    end

    @testset "smiles on host arrays: broadcasts of the formulas (#3)" begin
        for Tp in (Float32, Float64)
            S0p, rp, dp, Tm = Tp(S0), Tp(r), Tp(d), Tp(T)
            undp, zrp = FinancialMonteCarlo.Underlying(S0p, dp), ZeroRate(rp)
            # strikes below the shift too (κ ≤ 0: the call is a forward, the put worthless); a mixture broadcasts its
            # formulas from FCF.MIXTURE_BROADCAST_MIN_STRIKES strikes on (60 here), the kernel below (9, #5)
            for strikes in (Tp.(collect(5.0:5.0:300.0)), Tp[5, 15, 60, 80, 95, 100, 105, 120, 150])
                smile = FinancialMonteCarlo.EuropeanOptionSmile(Tm, strikes, strikes .>= S0p)
                # the flags as a BitVector (as FinancialCalibrator builds them) and as a Vector{Bool}: both host smiles
                @test smile isa FCF.HostSmile
                @test FinancialMonteCarlo.EuropeanOptionSmile(Tm, strikes, Vector{Bool}(strikes .>= S0p)) isa FCF.HostSmile
                @test FCF.mixture_broadcasts(smile.K) == (length(strikes) >= FCF.MIXTURE_BROADCAST_MIN_STRIKES)
                for model in (BlackScholesProcess(Tp(0.2)), LogNormalMixture(Tp.((0.15, 0.3)), Tp.((0.6,))), ShiftedProcess(LogNormalMixture(Tp.((0.15, 0.3)), Tp.((0.6,))), Tp(0.2)), ShiftedProcess(BlackScholesProcess(Tp(0.2)), Tp(-0.1)))
                    prices = @inferred pricer(model, undp, zrp, AnalyticMethod(), smile)
                    @test prices isa Vector{Tp}
                    price_of = FCF.strike_pricer(model, undp, zrp, Tm, Tp)
                    @test prices ≈ price_of.(strikes, smile.isCall) rtol = 50 * eps(Tp)
                end
            end
        end
        # strikes in Float32 and a Float64 model: the prices in Float64, as the kernel gives them
        smile32 = FinancialMonteCarlo.EuropeanOptionSmile(T, Float32[80, 100, 120], [false, true, true])
        @test pricer(LogNormalMixture((0.2, 0.3), (0.4,)), und, zr, AnalyticMethod(), smile32) isa Vector{Float64}
        @test pricer(BlackScholesProcess(0.2), und, zr, AnalyticMethod(), smile32) isa Vector{Float64}
    end

    # AnalyticMethod has no plan of its own: solve is pricer (D-006)
    @testset "plans: init and solve (FinancialMonteCarlo.jl#94)" begin
        strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
        flags = [false, false, true, true, true]
        smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, flags)
        surface = FinancialMonteCarlo.EuropeanOptionSurface([0.5, T], [strikes, strikes], [flags, flags])
        option = FinancialMonteCarlo.EuropeanOption(T, 95.0)
        und2, zr2 = FinancialMonteCarlo.Underlying(104.0, 0.01), ZeroRate(0.02)
        price(plan, model, payoffs) = solve(with_model(plan, model), payoffs)
        models = (BlackScholesProcess(0.2) => BlackScholesProcess(0.3), LogNormalMixture((0.2, 0.3), (0.4,)) => LogNormalMixture((0.1, 0.4), (0.6,)), ShiftedProcess(LogNormalMixture((0.2, 0.3), (0.4,)), -0.1) => ShiftedProcess(LogNormalMixture((0.1, 0.4), (0.6,)), 0.2))
        for (model, model2) in models, payoffs in (option, smile, surface)
            plan = @inferred init(AnalyticMethod(), model, und, zr)
            @test (@inferred solve(plan, payoffs)) == pricer(model, und, zr, AnalyticMethod(), payoffs)
            @test (@inferred price(plan, model2, payoffs)) == pricer(model2, und, zr, AnalyticMethod(), payoffs)
            @test solve(with_market(plan, und2, zr2), payoffs) == pricer(model, und2, zr2, AnalyticMethod(), payoffs)
        end
        plan32 = init(AnalyticMethod(), BlackScholesProcess(0.2f0), FinancialMonteCarlo.Underlying(100.0f0, 0.03f0), ZeroRate(0.01f0))
        @test solve(plan32, FinancialMonteCarlo.EuropeanOptionSmile(1.0f0, Float32.(strikes), flags)) isa Vector{Float32}
        # through the plan, in the parameters and in the market
        # x = [S0, η₁, η₂, λ₁, α, r]
        shifted = init(AnalyticMethod(), models[3][1], und, zr)
        f(x, plan, payoffs) = sum(abs2, solve(with_market(with_model(plan, ShiftedProcess(LogNormalMixture((x[2], x[3]), (x[4],)), x[5])), FinancialMonteCarlo.Underlying(x[1], d), ZeroRate(x[6])), payoffs))
        x0 = [S0, 0.2, 0.3, 0.4, -0.1, r]
        for payoffs in (option, smile)
            reference = ForwardDiff.gradient(x -> f(x, shifted, payoffs), x0)
            @test Zygote.gradient(x -> f(x, shifted, payoffs), x0)[1] ≈ reference rtol = 1e-12
            for backend in (AutoMooncake(; config = nothing), AutoEnzyme(mode = Enzyme.Reverse), AutoEnzyme(mode = Enzyme.Forward))
                @test DI.gradient(f, backend, x0, DI.Constant(shifted), DI.Constant(payoffs)) ≈ reference rtol = 1e-12
            end
        end
    end

    @testset "quote_prices: the smiles of several maturities in one broadcast" begin
        maturities, rates, dividends = [0.25, 1.0, 2.5], [0.01, 0.02, 0.025], [0.03, 0.01, 0.0]
        # few quotes (the kernel) and more than MIXTURE_BROADCAST_MIN_STRIKES (the broadcasts of the formulas), strikes below the shift too
        for Tp in (Float32, Float64), strikes in (Tp[80, 95, 110], Tp.(collect(10.0:12.0:190.0)))
            n = length(strikes)
            flags = strikes .>= 100
            K, isCall = repeat(strikes, 3), repeat(flags, 3)
            of_quotes(x) = repeat(Tp.(x), inner = n)
            for model in (BlackScholesProcess(Tp(0.2)), LogNormalMixture(Tp.((0.15, 0.3)), Tp.((0.6,))), ShiftedProcess(LogNormalMixture(Tp.((0.15, 0.3)), Tp.((0.6,))), Tp(0.2)), ShiftedProcess(BlackScholesProcess(Tp(0.2)), Tp(-0.1)))
                prices = @inferred FCF.quote_prices(model, Tp(S0), K, of_quotes(rates), of_quotes(dividends), of_quotes(maturities), isCall)
                @test prices isa Vector{Tp}
                by_maturity = reduce(vcat, [pricer(model, FinancialMonteCarlo.Underlying(Tp(S0), Tp(dividends[i])), ZeroRate(Tp(rates[i])), AnalyticMethod(), FinancialMonteCarlo.EuropeanOptionSmile(Tp(maturities[i]), strikes, flags)) for i = 1:3])
                @test prices ≈ by_maturity rtol = 50 * eps(Tp)
            end
        end
        # the derivatives, in the numbers of the model, in the spot and in the vectors
        models = (x -> BlackScholesProcess(x[1]), x -> ShiftedProcess(LogNormalMixture((x[1], x[2]), (x[3],)), x[4]))
        for strikes in ([80.0, 95.0, 110.0], collect(60.0:6.0:150.0)), model in models
            n = length(strikes)
            K, isCall = repeat(strikes, 3), repeat(strikes .>= 100, 3)
            of_quotes(x) = x[repeat(1:3, inner = n)]
            f(x) = sum(abs2, FCF.quote_prices(model(x), x[5], K .* x[6], of_quotes(x[7:9]), of_quotes(x[10:12]), of_quotes(x[13:15]), isCall))
            x0 = [0.2, 0.3, 0.4, -0.1, S0, 1.0, rates..., dividends..., maturities...]
            reference = ForwardDiff.gradient(f, x0)
            @test Zygote.gradient(f, x0)[1] ≈ reference rtol = 1e-12
            for backend in (AutoMooncake(; config = nothing), AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const), AutoEnzyme(; mode = Enzyme.Forward, function_annotation = Enzyme.Const))
                @test DI.gradient(f, backend, x0) ≈ reference rtol = 1e-12
            end
        end
        @test_throws MethodError FCF.quote_prices(VarianceGammaProcess(0.2, -0.03, 0.16), S0, [100.0], [0.01], [0.0], [1.0], [true])
    end

    # #15: the rate or the dividend yield alone threw a MethodError, hidden by the gradient of every input at once. Here every input carries derivatives
    # alone, the others plain floats: x = (spot, rate, dividend yield, maturity, factor of the strikes, parameters of the model...).
    @testset "the derivative in each input alone (#15)" begin
        short, long = [10.0, 80.0, 95.0, 110.0], [10.0; collect(60.0:3.0:159.0)]
        spreads, tenors = [0.0, 0.004, 0.01], [0.25, 1.0, 2.0]
        # every path of pricer and of quote_prices: an option (call and put), and a smile of puts and calls that takes the kernel, or the broadcasts of the
        # formulas; 10 is below the shift of the shifted models. The quotes of three maturities have a rate, a dividend yield and a maturity each.
        @test !FCF.mixture_broadcasts(repeat(short, 3)) && FCF.mixture_broadcasts(long)
        smile_prices(m, S, r, d, T, strikes, scale) = pricer(m, FinancialMonteCarlo.Underlying(S, d), ZeroRate(r), AnalyticMethod(), FinancialMonteCarlo.EuropeanOptionSmile(T, strikes .* scale, strikes .>= 100))
        option_price(m, S, r, d, T, isCall, scale) = pricer(m, FinancialMonteCarlo.Underlying(S, d), ZeroRate(r), AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(T, 105.0 * scale, isCall))
        pricer_prices(m, S, r, d, T, scale) = (option_price(m, S, r, d, T, true, scale), option_price(m, S, r, d, T, false, scale), smile_prices(m, S, r, d, T, short, scale), smile_prices(m, S, r, d, T, long, scale))
        surface_prices(m, x, strikes) = (n = length(strikes); FCF.quote_prices(m, x[1], repeat(strikes, 3) .* x[5], x[2] .+ repeat(spreads, inner = n), x[3] .+ repeat(spreads, inner = n), x[4] .* repeat(tenors, inner = n), repeat(strikes .>= 100, 3)))
        all_prices(m, x) = (pricer_prices(m, x[1], x[2], x[3], x[4], x[5])..., surface_prices(m, x, short), surface_prices(m, x, long))
        flat(prices) = reduce(vcat, map(p -> p isa AbstractVector ? p : [p], prices))
        weigh(p) = sum(p .* eachindex(p)) / length(p)
        weighted((call, put, smiles...)) = call + 2 * put + sum(map(weigh, smiles))
        replaced(x::NTuple{N, Any}, v, ::Val{i}) where {N, i} = ntuple(j -> j == i ? v : x[j], Val(N))
        replaced(x::NTuple{N, Any}, v, i::Integer) where {N} = ntuple(j -> ifelse(j == i, v, x[j]), Val(N))
        central(f, v; h = 1e-5 * max(abs(v), 1)) = (f(v + h) - f(v - h)) / 2h
        distance(a, b) = maximum(abs, a - b)
        market = (100.0, 0.02, 0.01, 1.2, 1.0)
        cases = ("Black and Scholes" => ((σ,) -> BlackScholesProcess(σ), (0.2,)), "mixture" => ((η₁, η₂, λ) -> LogNormalMixture((η₁, η₂), (λ,)), (0.15, 0.3, 0.4)), "shifted Black and Scholes" => ((σ, α) -> ShiftedProcess(BlackScholesProcess(σ), α), (0.2, 0.2)), "shifted mixture" => ((η₁, η₂, λ, α) -> ShiftedProcess(LogNormalMixture((η₁, η₂), (λ,)), α), (0.15, 0.3, 0.4, 0.2)))
        # with runtime activity: the strikes are constants next to numbers that carry derivatives
        enzyme(mode) = AutoEnzyme(; mode = Enzyme.set_runtime_activity(mode), function_annotation = Enzyme.Const)
        backends = ("Zygote" => AutoZygote(), "Mooncake" => AutoMooncake(; config = nothing), "Enzyme reverse" => enzyme(Enzyme.Reverse), "Enzyme forward" => enzyme(Enzyme.Forward))
        inputs = ("spot", "rate", "dividend yield", "maturity", "strike", "parameter 1", "parameter 2", "parameter 3", "parameter 4")
        @testset "$name, $(inputs[i])" for (name, (model, parameters)) in cases, i = 1:(5+length(parameters))
            x = (market..., parameters...)
            prices(v) = (y = replaced(x, v, Val(i)); flat(all_prices(model(y[6:end]...), y)))
            @test distance(ForwardDiff.derivative(prices, x[i]), central(prices, x[i])) <= 1e-6
        end
        # the position of the input is an argument: the numbers have one type here, so each backend compiles a model once
        @testset "$name, $backend_name" for (name, (model, parameters)) in cases, (backend_name, backend) in backends
            x = (market..., parameters...)
            price(v, i) = (y = replaced(x, v, i); weighted(all_prices(model(y[6:end]...), y)))
            preparation = DI.prepare_derivative(price, backend, x[1], DI.Constant(1))
            for i in eachindex(x)
                @test DI.derivative(price, preparation, backend, x[i], DI.Constant(i)) ≈ central(v -> price(v, i), x[i]) atol = 1e-6 rtol = 1e-8
            end
        end
        # the other number types: subtypes of Number that are neither Real nor AbstractFloat, a series among them. (seed, derivative, second derivative)
        number_types = ("DualNumbers" => (v -> DualNumbers.Dual(v, one(v)), DualNumbers.epsilon, nothing), "HyperDualNumbers" => (v -> HyperDualNumbers.Hyper(v, one(v), one(v), zero(v)), p -> p.epsilon1, p -> p.epsilon12), "TaylorSeries" => (v -> v + TaylorSeries.Taylor1(typeof(v), 2), p -> p[1], p -> 2 * p[2]))
        @testset "$name, $(inputs[i]), $type" for (name, (model, parameters)) in cases, i in (2, 3), (type, (seed, first_order, second_order)) in number_types
            x = (market..., parameters...)
            prices(v) = (y = replaced(x, v, Val(i)); flat(all_prices(model(y[6:end]...), y)))
            p = prices(seed(x[i]))
            @test distance(first_order.(p), central(prices, x[i])) <= 1e-6
            isnothing(second_order) || @test distance(second_order.(p), ForwardDiff.derivative(v -> ForwardDiff.derivative(prices, v), x[i])) <= 1e-9
        end
        # nested dual numbers: the Hessian, the levels one inside the other with the spot plain or on the other level, and ForwardDiff over Zygote
        @testset "$name, second derivatives" for (name, (model, parameters)) in cases
            m = model(parameters...)
            f(y) = weighted(all_prices(m, (100.0, y[1], y[2], 1.2, 1.0)))
            y0 = [0.02, 0.01]
            reference = reduce(hcat, [central(v -> ForwardDiff.gradient(f, [y0[1:(j-1)]; v; y0[(j+1):2]]), y0[j]) for j = 1:2])
            @test distance(ForwardDiff.hessian(f, y0), reference) <= 1e-4
            @test distance(ForwardDiff.jacobian(y -> Zygote.gradient(f, y)[1], y0), reference) <= 1e-4
            g(S, r) = weighted(all_prices(m, (S, r, 0.01, 1.2, 1.0)))
            cross = central(S -> ForwardDiff.derivative(r -> g(S, r), 0.02), 100.0)
            @test ForwardDiff.derivative(S -> ForwardDiff.derivative(r -> g(S, r), 0.02), 100.0) ≈ cross atol = 1e-5
            @test ForwardDiff.derivative(r -> ForwardDiff.derivative(S -> g(S, r), 100.0), 0.02) ≈ cross atol = 1e-5
        end
        # curves whose values carry derivatives, for the rate and for the dividend, on a plain spot
        curves = ("RateCurve" => v -> RateCurve(v, 1.0), "ImpliedCurve" => v -> ImpliedCurve(v, [0.5, 1.0]))
        @testset "$name, $curve_name of the $input" for (name, (model, parameters)) in cases, (curve_name, curve) in curves, input in ("rate", "dividend yield")
            m = model(parameters...)
            prices(v) = input == "rate" ? pricer_prices(m, 100.0, curve(v), 0.01, 0.8, 1.0) : pricer_prices(m, 100.0, 0.02, curve(v), 0.8, 1.0)
            f(v) = weighted(prices(v))
            v0 = [0.01, 0.03]
            alone(j, v) = [v0[1:(j-1)]; v; v0[(j+1):2]]
            reference = reduce(hcat, [central(v -> flat(prices(alone(j, v))), v0[j]) for j = 1:2])
            @test distance(ForwardDiff.jacobian(v -> flat(prices(v)), v0), reference) <= 1e-6
            for (_, (seed, first_order, _)) in number_types
                @test distance(first_order.(flat(prices([seed(v0[1]), v0[2]]))), reference[:, 1]) <= 1e-6
            end
            gradient = [central(v -> f(alone(j, v)), v0[j]) for j = 1:2]
            # every backend on one model: what depends on the model is tested above
            for (_, backend) in (name == "shifted mixture" ? backends : backends[1:1])
                @test distance(DI.gradient(f, backend, v0), gradient) <= 1e-6
            end
        end
        # a Float32 model keeps Float32 with a rate in Float64, and the prices are inferred, plain and with derivatives
        @testset "$name, number types" for (name, (model, parameters)) in cases
            m, m32 = model(parameters...), model(Float32.(parameters)...)
            on(S, d) = FinancialMonteCarlo.Underlying(S, d)
            dual(v) = ForwardDiff.Dual(v, one(v))
            curve64 = RateCurve((0.01, 0.03), 1.0)
            for (T, K) in ((1.2f0, 105.0f0), (1.2f0, Float32.(short)), (1.2f0, Float32.(long)))
                payoff(T, K::Number) = FinancialMonteCarlo.EuropeanOption(T, K, false)
                payoff(T, K) = FinancialMonteCarlo.EuropeanOptionSmile(T, K, K .>= 100)
                opt32, opt = payoff(T, K), payoff(Float64(T), Float64.(K))
                number(p) = p isa AbstractArray ? eltype(p) : typeof(p)
                priced(m, und, rate, opt) = @inferred pricer(m, und, ZeroRate(rate), AnalyticMethod(), opt)
                @test number(priced(m, on(100.0, 0.01), 0.02, opt)) == Float64
                for rate in (0.02f0, 0.02, curve64), dividend in (0.01f0, 0.01, curve64)
                    @test number(priced(m32, on(100.0f0, dividend), rate, opt32)) == Float32
                end
                # a dual rate alone keeps its own precision, there is no Float32 dual number to convert it to; on a dual spot it takes that of the spot
                D(V) = ForwardDiff.Dual{Nothing, V, 1}
                @test number(priced(m, on(100.0, 0.01), dual(0.02), opt)) == D(Float64)
                @test number(priced(m, on(100.0, dual(0.01)), 0.02, opt)) == D(Float64)
                @test number(priced(m32, on(100.0f0, 0.01f0), dual(0.02f0), opt32)) == D(Float32)
                @test number(priced(m32, on(100.0f0, 0.01f0), dual(0.02), opt32)) == D(Float64)
                @test number(priced(m32, on(dual(100.0f0), 0.01f0), dual(0.02), opt32)) == D(Float32)
            end
            # quote_prices: the types and the numbers of pricer, whose smile of one maturity is a vector of quotes with the same rate
            for (Tp, strikes, seed_r, seed_d) in ((Float64, short, dual, identity), (Float64, long, identity, dual), (Float32, short, dual, identity), (Float32, long, identity, dual))
                mp, n = Tp == Float32 ? m32 : m, length(strikes)
                spot, rate, dividend, maturity, K = Tp(100), seed_r(Tp(0.02)), seed_d(Tp(0.01)), Tp(1.2), Tp.(strikes)
                quotes = @inferred FCF.quote_prices(mp, spot, K, fill(rate, n), fill(dividend, n), fill(maturity, n), K .>= 100)
                prices = pricer(mp, on(spot, dividend), ZeroRate(rate), AnalyticMethod(), FinancialMonteCarlo.EuropeanOptionSmile(maturity, K, K .>= 100))
                @test eltype(quotes) == eltype(prices) == ForwardDiff.Dual{Nothing, Tp, 1}
                @test distance(ForwardDiff.value.(quotes), ForwardDiff.value.(prices)) <= 500 * eps(Tp)
                @test distance(ForwardDiff.partials.(quotes, 1), ForwardDiff.partials.(prices, 1)) <= 500 * eps(Tp)
            end
        end
    end

    # Surfaces and binaries, for the models below: x = the parameters of the model
    model_cases = ("Black and Scholes" => (x -> BlackScholesProcess(x[1]), [0.2]), "mixture" => (x -> LogNormalMixture((x[1], x[2]), (x[3],)), [0.15, 0.3, 0.4]), "shifted Black and Scholes" => (x -> ShiftedProcess(BlackScholesProcess(x[1]), x[2]), [0.2, 0.2]), "shifted mixture" => (x -> ShiftedProcess(LogNormalMixture((x[1], x[2]), (x[3],)), x[4]), [0.15, 0.3, 0.4, 0.2]))
    all_backends = ("Zygote" => AutoZygote(), "Mooncake" => AutoMooncake(; config = nothing), "Enzyme reverse" => AutoEnzyme(; mode = Enzyme.Reverse), "Enzyme forward" => AutoEnzyme(; mode = Enzyme.Forward))
    central_gradient(f, x; h = 1e-5) = [(step = h * max(abs(x[i]), 1); up = copy(x); down = copy(x); up[i] += step; down[i] -= step; (f(up) - f(down)) / 2step) for i in eachindex(x)]
    largest_error(a, b) = maximum(abs, a - b)

    @testset "a surface in one broadcast (#23)" begin
        maturities = [0.25, 1.0, 2.5]
        # a smile of its own at each maturity; 10 is below the shift of the shifted models. Few quotes take the kernel, many the broadcasts of the formulas
        few = [[80.0, 95.0, 110.0], [10.0, 100.0], [70.0, 90.0, 110.0, 150.0]]
        many = [collect(60.0:5.0:150.0), collect(10.0:12.0:190.0), [100.0]]
        surface_of(Tp, strikes) = FinancialMonteCarlo.EuropeanOptionSurface(Tp.(maturities), [Tp.(K) for K in strikes], [K .>= 100 for K in strikes])
        by_maturity(model, und, rate, surface) = reduce(vcat, [pricer(model, und, rate, AnalyticMethod(), smile) for smile in FinancialMonteCarlo.smiles(surface)])
        curves(Tp) = (Tp(0.02), RateCurve(Tp.((0.01, 0.03, 0.02)), Tp(2)), ImpliedCurve(Tp[0.01, 0.02, 0.025], Tp.(maturities)))
        @testset "$name, $Tp" for (name, (model_of, x)) in model_cases, Tp in (Float64, Float32)
            model = model_of(Tp.(x))
            for strikes in (few, many), rate in curves(Tp), dividend in curves(Tp)
                surface, und_, rate_ = surface_of(Tp, strikes), FinancialMonteCarlo.Underlying(Tp(S0), dividend), ZeroRate(rate)
                prices = @inferred pricer(model, und_, rate_, AnalyticMethod(), surface)
                @test prices isa Vector{Tp}
                @test largest_error(prices, by_maturity(model, und_, rate_, surface)) <= 50 * eps(Tp(S0))
                # on a plan, moved to this model and to this market from others
                plan = init(AnalyticMethod(), model_of(Tp.(x) .* Tp(1.1)), FinancialMonteCarlo.Underlying(Tp(90), Tp(0)), ZeroRate(Tp(0.05)))
                @test (@inferred solve(with_market(with_model(plan, model), und_, rate_), surface)) == prices
            end
        end
        # the derivatives in the model, the spot, the rates and the dividends, those of a curve too. Enzyme without runtime activity
        @testset "$name, derivatives, $curve_name" for (name, (model_of, x)) in model_cases, (curve_name, curve) in ("ImpliedCurve" => v -> ImpliedCurve(v, (0.25, 1.0, 2.5)), "constant" => v -> v[1])
            n = length(x)
            total(y, surface) = sum(abs2, pricer(model_of(y), FinancialMonteCarlo.Underlying(y[n+1], curve((y[n+2], y[n+3], y[n+4]))), ZeroRate(curve((y[n+5], y[n+6], y[n+7]))), AnalyticMethod(), surface)) / 100
            y0 = [x; S0; 0.01; 0.02; 0.015; 0.01; 0.02; 0.025]
            for strikes in (few, many)
                surface = surface_of(Float64, strikes)
                reference = central_gradient(y -> total(y, surface), y0)
                @test largest_error(ForwardDiff.gradient(y -> total(y, surface), y0), reference) <= 1e-6 * maximum(abs, reference)
                for (_, backend) in all_backends
                    @test largest_error(DI.gradient(total, backend, y0, DI.Constant(surface)), reference) <= 1e-6 * maximum(abs, reference)
                end
            end
        end
        # Zygote's gradient is inferred, for few quotes and for many: a choice of the formula that Zygote sees made it dynamic (#27)
        @testset "$name, Zygote inferred" for (name, (model_of, x)) in model_cases, strikes in (few, many)
            surface = surface_of(Float64, strikes)
            total(y) = sum(abs2, pricer(model_of(y), und, zr, AnalyticMethod(), surface))
            gradient = (@inferred Zygote.gradient(total, x))[1]
            reference = ForwardDiff.gradient(total, x)
            @test largest_error(gradient, reference) <= 1e-12 * maximum(abs, reference)
        end
        # Zygote in the surface: its maturities, where the rates and the dividends of the curves have one of their own (#25), and its strikes
        flags = [K .>= 100 for K in few]
        @testset "$name, Zygote in the surface" for (name, (model_of, x)) in model_cases, rate in curves(Float64), dividend in curves(Float64)
            total(surface) = sum(abs2, pricer(model_of(x), FinancialMonteCarlo.Underlying(S0, dividend), ZeroRate(rate), AnalyticMethod(), surface)) / 100
            at(T, strikes) = total(FinancialMonteCarlo.EuropeanOptionSurface(T, [strikes[1:3], strikes[4:5], strikes[6:9]], flags))
            inside = [0.3, 0.9, 2.2] # away from the nodes of the curves, where the integral has a kink
            surface = FinancialMonteCarlo.EuropeanOptionSurface(inside, few, flags)
            derivative, strikes = DI.gradient(total, AutoZygote(), surface), reduce(vcat, few)
            in_maturities, in_strikes = central_gradient(T -> at(T, strikes), inside), central_gradient(K -> at(inside, K), strikes)
            @test largest_error(derivative.T, in_maturities) <= 1e-6 * maximum(abs, in_maturities)
            @test largest_error(reduce(vcat, derivative.K), in_strikes) <= 1e-6 * maximum(abs, in_strikes)
        end
        # the last two maturities of another surface, on its storage, which holds the quotes of the first one too
        whole = surface_of(Float64, few)
        last_two(A) = VectorOfArrays(fused(A), A.elem_ptr[2:4], A.kernel_size[2:3])
        part = FinancialMonteCarlo.EuropeanOptionSurface(maturities[2:3], last_two(whole.K), last_two(whole.isCall))
        @test length(fused(part.K)) > sum(length, part.K)
        @test largest_error(pricer(BlackScholesProcess(0.2), und, zr, AnalyticMethod(), part), pricer(BlackScholesProcess(0.2), und, zr, AnalyticMethod(), whole)[4:end]) <= 50 * eps(S0)
        alone = FinancialMonteCarlo.EuropeanOptionSurface(maturities[2:3], few[2:3], flags[2:3])
        in_volatility_and_spot(surface, backend) = DI.gradient(x -> sum(abs2, pricer(BlackScholesProcess(x[1]), FinancialMonteCarlo.Underlying(x[2], 0.01), zr, AnalyticMethod(), surface)), backend, [0.2, S0])
        @testset "part of a storage, $name" for (name, backend) in all_backends
            reference = in_volatility_and_spot(alone, AutoForwardDiff())
            @test largest_error(in_volatility_and_spot(part, backend), reference) <= 1e-12 * maximum(abs, reference)
        end
        @test_throws MethodError pricer(VarianceGammaProcess(0.2, -0.03, 0.16), und, zr, AnalyticMethod(), surface_of(Float64, few))
    end

    @testset "cash-or-nothing options (#14)" begin
        rate, dividend, tenor = 0.02, 0.01, 1.2
        und_, rate_ = FinancialMonteCarlo.Underlying(S0, dividend), ZeroRate(rate)
        price(model, opt) = pricer(model, und_, rate_, AnalyticMethod(), opt)
        # 5 is below the shift of the shifted models
        strikes = [5.0, 80.0, 100.0, 130.0]
        binary(K, isCall) = FinancialMonteCarlo.BinaryEuropeanOption(tenor, K, isCall)
        smile_of(isCall) = FinancialMonteCarlo.BinaryEuropeanOptionSmile(tenor, strikes, fill(isCall, length(strikes)))
        @test price(BlackScholesProcess(0.2), binary(105.0, true)) == blsbin(S0, 105.0, rate, tenor, 0.2, dividend, true)
        @testset "$name" for (name, (model_of, x)) in model_cases
            model = model_of(x)
            calls, puts = (@inferred price(model, smile_of(true))), (@inferred price(model, smile_of(false)))
            # minus and plus the derivative of the vanilla price in the strike, and the parity: one of the two pays
            for (binaries, isCall) in ((calls, true), (puts, false))
                slope = [ForwardDiff.derivative(k -> price(model, FinancialMonteCarlo.EuropeanOption(tenor, k, isCall)), K) for K in strikes]
                @test largest_error(binaries, isCall ? -slope : slope) <= 1e-12
                @test largest_error([(@inferred price(model, binary(K, isCall))) for K in strikes], binaries) <= 1e-15
            end
            @test largest_error(calls + puts, fill(exp(-rate * tenor), length(strikes))) <= 1e-14
            # Float32 in, Float32 out
            model32, und32, rate32 = model_of(Float32.(x)), FinancialMonteCarlo.Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0)
            prices32 = @inferred pricer(model32, und32, rate32, AnalyticMethod(), FinancialMonteCarlo.BinaryEuropeanOptionSmile(1.2f0, Float32.(strikes), fill(true, 4)))
            @test prices32 isa Vector{Float32}
            @test largest_error(prices32, calls) <= 1e-6
            @test (@inferred pricer(model32, und32, rate32, AnalyticMethod(), FinancialMonteCarlo.BinaryEuropeanOption(1.2f0, 105.0f0))) isa Float32
            # a surface, a maturity at a time, and a plan
            surface = FinancialMonteCarlo.BinaryEuropeanOptionSurface([smile_of(true), FinancialMonteCarlo.BinaryEuropeanOptionSmile(2.0, strikes, fill(false, 4))])
            plan = init(AnalyticMethod(), model, und_, rate_)
            @test solve(plan, surface) == [calls; price(model, FinancialMonteCarlo.BinaryEuropeanOptionSmile(2.0, strikes, fill(false, 4)))]
        end
        # the derivatives in the model, the spot, the dividend, the rate and the maturity: of an option and of a smile of calls and puts
        @testset "$name, derivatives" for (name, (model_of, x)) in model_cases
            n = length(x)
            flags = [true, false, true, false]
            function total(y, strikes, flags)
                model, und_y, rate_y = model_of(y), FinancialMonteCarlo.Underlying(y[n+1], y[n+2]), ZeroRate(y[n+3])
                smile = FinancialMonteCarlo.BinaryEuropeanOptionSmile(y[n+4], strikes, flags)
                return sum(abs2, pricer(model, und_y, rate_y, AnalyticMethod(), smile)) + pricer(model, und_y, rate_y, AnalyticMethod(), FinancialMonteCarlo.BinaryEuropeanOption(y[n+4], 105.0))
            end
            y0 = [x; S0; dividend; rate; tenor]
            reference = central_gradient(y -> total(y, strikes, flags), y0)
            @test largest_error(ForwardDiff.gradient(y -> total(y, strikes, flags), y0), reference) <= 1e-8
            for (_, backend) in all_backends
                @test largest_error(DI.gradient(total, backend, y0, DI.Constant(strikes), DI.Constant(flags)), reference) <= 1e-8
            end
        end
    end

    @testset "a model without closed form" begin
        smile = FinancialMonteCarlo.EuropeanOptionSmile(T, [100.0], [true])
        @test_throws MethodError pricer(VarianceGammaProcess(0.2, -0.03, 0.16), und, zr, AnalyticMethod(), smile)
    end
end
