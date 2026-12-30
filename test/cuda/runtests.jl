# Local GPU tests (they need a CUDA device, not run by CI): julia --project=test/cuda test/cuda/runtests.jl, with CUDA in
# that environment. The closed form in CudaMode against the host, and its derivatives on the device.
using Test
using CUDA
using FinancialClosedForms
using FinancialMonteCarlo
using ForwardDiff
using Zygote
using Mooncake
using Enzyme

CUDA.allowscalar(false)

@testset "FinancialClosedForms on the GPU" begin
    und = FinancialMonteCarlo.Underlying(100.0, 0.02)
    zr = ZeroRate(0.01)
    strikes = collect(60.0:5.0:160.0)
    host = FinancialMonteCarlo.EuropeanOptionSmile(1.5, strikes, strikes .>= 100)
    device = FinancialMonteCarlo.EuropeanOptionSmile(1.5, CuArray(strikes), CuArray(strikes .>= 100))
    models = ("bs" => x -> BlackScholesProcess(x[1]), "slnm" => x -> ShiftedProcess(LogNormalMixture((x[1], x[2], x[3]), (x[4], x[5])), x[6]))
    x0s = ("bs" => [0.2], "slnm" => [0.2, 0.25, 0.3, 0.2, 0.3, -0.1])
    @testset "$name" for ((name, model), (_, x0)) in zip(models, x0s)
        # the mode of the method decides where the prices are: CudaMode keeps device strikes there and moves host strikes
        # there; the default SerialMode brings device strikes to the host
        cuda = AnalyticMethod(; mode = FinancialMonteCarlo.CudaMode())
        on_host = pricer(model(x0), und, zr, AnalyticMethod(), host)
        on_device = pricer(model(x0), und, zr, cuda, device)
        @test on_device isa CuVector{Float64}
        @test Array(on_device) ≈ on_host rtol = 1e-12
        @test Array(pricer(model(x0), und, zr, cuda, host)) ≈ on_host rtol = 1e-12
        @test pricer(model(x0), und, zr, AnalyticMethod(), device) ≈ on_host rtol = 1e-12
        f_host(x) = sum(pricer(model(x), und, zr, AnalyticMethod(), host))
        f_device(x) = sum(pricer(model(x), und, zr, cuda, device))
        reference = ForwardDiff.gradient(f_host, x0)
        @test Zygote.gradient(f_device, x0)[1] ≈ reference rtol = 1e-10
        # Mooncake and Enzyme reverse through the dual-number rules of the device extensions (#7, D-005)
        cache = Mooncake.prepare_gradient_cache(f_device, x0)
        @test Mooncake.value_and_gradient!!(cache, f_device, x0)[2][2] ≈ reference rtol = 1e-10
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f_device), x0)[1] ≈ reference rtol = 1e-10
    end
    # an input that alone carries derivatives, the others plain floats (#15). Without Enzyme, which the tests of the CPU cover: it takes minutes to compile each
    # of these on the device, where constant arrays next to an active number need the runtime activity.
    @testset "one input alone, $name, $input" for ((name, model), (_, x0)) in zip(models, x0s), (input, i) in ("spot" => 1, "rate" => 2, "dividend" => 3, "maturity" => 4)
        point = [100.0, 0.01, 0.02, 1.5]
        cuda = AnalyticMethod(; mode = FinancialMonteCarlo.CudaMode())
        function total(v, method, K, isCall)
            S0, r, d, T = ntuple(j -> j == i ? v : point[j], 4)
            return sum(pricer(model(x0), FinancialMonteCarlo.Underlying(S0, d), ZeroRate(r), method, FinancialMonteCarlo.EuropeanOptionSmile(T, K, isCall)))
        end
        f_device(v) = total(v, cuda, device.K, device.isCall)
        reference = ForwardDiff.derivative(v -> total(v, AnalyticMethod(), strikes, strikes .>= 100), point[i])
        @test ForwardDiff.derivative(f_device, point[i]) ≈ reference rtol = 1e-10
        @test Zygote.gradient(f_device, point[i])[1] ≈ reference rtol = 1e-10
        cache = Mooncake.prepare_gradient_cache(f_device, point[i])
        @test Mooncake.value_and_gradient!!(cache, f_device, point[i])[2][2] ≈ reference rtol = 1e-10
    end
    # the quotes of several maturities in one kernel
    @testset "quote_prices, $name" for ((name, model), (_, x0)) in zip(models, x0s)
        K, isCall, n = repeat(strikes, 2), repeat(strikes .>= 100, 2), length(strikes)
        r, d, T = repeat([0.01, 0.02], inner = n), repeat([0.02, 0.0], inner = n), repeat([0.5, 1.5], inner = n)
        market, device_market = (K, r, d, T, isCall), map(CuArray, (K, r, d, T, isCall))
        on_device = FinancialClosedForms.quote_prices(model(x0), 100.0, device_market...)
        @test on_device isa CuVector{Float64}
        @test Array(on_device) ≈ FinancialClosedForms.quote_prices(model(x0), 100.0, market...) rtol = 1e-12
        # in the numbers of the model and in the spot
        prices(x, (K, r, d, T, isCall)) = FinancialClosedForms.quote_prices(model(x), x[end], K, r, d, T, isCall)
        f(x, market) = sum(abs2, prices(x, market))
        x1 = [x0; 100.0]
        reference = ForwardDiff.gradient(x -> f(x, market), x1)
        f_device(x) = f(x, device_market)
        @test ForwardDiff.gradient(f_device, x1) ≈ reference rtol = 1e-10
        @test Zygote.gradient(f_device, x1)[1] ≈ reference rtol = 1e-10
        cache = Mooncake.prepare_gradient_cache(f_device, x1)
        @test Mooncake.value_and_gradient!!(cache, f_device, x1)[2][2] ≈ reference rtol = 1e-10
        # a plain sum: Enzyme has a rule for it on the device, and none for sum(abs2, prices)
        reference = ForwardDiff.gradient(x -> sum(prices(x, market)), x1)
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(x -> sum(prices(x, device_market))), x1)[1] ≈ reference rtol = 1e-10
    end
    # the surface of a plan in one kernel, vanilla quotes with a curve of rates (#23)
    @testset "a surface, $name" for ((name, model), (_, x0)) in zip(models, x0s)
        Ks = [strikes, strikes[4:end]]
        surface = FinancialMonteCarlo.EuropeanOptionSurface([0.5, 1.5], Ks, [K .>= 100 for K in Ks])
        cuda = AnalyticMethod(; mode = FinancialMonteCarlo.CudaMode())
        curves = FinancialMonteCarlo.Underlying(100.0, FinancialMonteCarlo.ImpliedCurve([0.01, 0.02], [0.5, 1.5])), ZeroRate(FinancialMonteCarlo.ImpliedCurve([0.02, 0.01], [0.5, 1.5]))
        on_device = pricer(model(x0), curves..., cuda, surface)
        @test on_device isa CuVector{Float64}
        @test Array(on_device) ≈ pricer(model(x0), curves..., AnalyticMethod(), surface) rtol = 1e-12
        reference = ForwardDiff.gradient(x -> sum(pricer(model(x), curves..., AnalyticMethod(), surface)), x0)
        f_device(x) = sum(pricer(model(x), curves..., cuda, surface))
        @test ForwardDiff.gradient(f_device, x0) ≈ reference rtol = 1e-10
        @test Zygote.gradient(f_device, x0)[1] ≈ reference rtol = 1e-10
        cache = Mooncake.prepare_gradient_cache(f_device, x0)
        @test Mooncake.value_and_gradient!!(cache, f_device, x0)[2][2] ≈ reference rtol = 1e-10
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f_device), x0)[1] ≈ reference rtol = 1e-10
    end
    # the surface in the numbers of the market too: the arrays that move to the device inside the call carry derivatives
    @testset "a surface in the volatility, the spot, a rate and a dividend" begin
        Ks = [strikes, strikes[4:end]]
        surface = FinancialMonteCarlo.EuropeanOptionSurface([0.5, 1.5], Ks, [K .>= 100 for K in Ks])
        curve(first_rate) = FinancialMonteCarlo.ImpliedCurve((first_rate, 0.02), (0.5, 1.5))
        total(x, method) = sum(pricer(BlackScholesProcess(x[1]), FinancialMonteCarlo.Underlying(x[2], curve(x[4])), ZeroRate(curve(x[3])), method, surface))
        f_device(x) = total(x, AnalyticMethod(; mode = FinancialMonteCarlo.CudaMode()))
        x1 = [0.2, 100.0, 0.01, 0.015]
        reference = ForwardDiff.gradient(x -> total(x, AnalyticMethod()), x1)
        @test ForwardDiff.gradient(f_device, x1) ≈ reference rtol = 1e-10
        @test Zygote.gradient(f_device, x1)[1] ≈ reference rtol = 1e-10
        cache = Mooncake.prepare_gradient_cache(f_device, x1)
        @test Mooncake.value_and_gradient!!(cache, f_device, x1)[2][2] ≈ reference rtol = 1e-10
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f_device), x1)[1] ≈ reference rtol = 1e-10
    end
    # cash-or-nothing options (#14)
    @testset "binary options, $name" for ((name, model), (_, x0)) in zip(models, x0s)
        smile(K, isCall) = FinancialMonteCarlo.OptionSmile{FinancialMonteCarlo.BinaryEuropeanOption}(1.5, K, isCall)
        binary_host, binary_device = smile(strikes, strikes .>= 100), smile(CuArray(strikes), CuArray(strikes .>= 100))
        cuda = AnalyticMethod(; mode = FinancialMonteCarlo.CudaMode())
        on_device = pricer(model(x0), und, zr, cuda, binary_device)
        @test on_device isa CuVector{Float64}
        @test Array(on_device) ≈ pricer(model(x0), und, zr, AnalyticMethod(), binary_host) rtol = 1e-12
        reference = ForwardDiff.gradient(x -> sum(pricer(model(x), und, zr, AnalyticMethod(), binary_host)), x0)
        f_device(x) = sum(pricer(model(x), und, zr, cuda, binary_device))
        @test ForwardDiff.gradient(f_device, x0) ≈ reference rtol = 1e-10
        @test Zygote.gradient(f_device, x0)[1] ≈ reference rtol = 1e-10
        cache = Mooncake.prepare_gradient_cache(f_device, x0)
        @test Mooncake.value_and_gradient!!(cache, f_device, x0)[2][2] ≈ reference rtol = 1e-10
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f_device), x0)[1] ≈ reference rtol = 1e-10
    end
end
