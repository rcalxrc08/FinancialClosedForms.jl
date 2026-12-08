# Local GPU tests (they need a CUDA device, not run by CI): julia --project=test/cuda test/cuda/runtests.jl, with CUDA in
# that environment. The closed form in CudaMode against the host, and its derivatives on the device.
using Test
using CUDA
using FinancialClosedForms
using FinancialMonteCarlo
using ForwardDiff
using Zygote
using Mooncake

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
        on_host = pricer(model(x0), und, zr, AnalyticMethod(), host)
        on_device = pricer(model(x0), und, zr, AnalyticMethod(), device)
        @test on_device isa CuVector{Float64}
        @test Array(on_device) ≈ on_host rtol = 1e-12
        # CudaMode moves host strikes to the device
        @test Array(pricer(model(x0), und, zr, AnalyticMethod(; mode = FinancialMonteCarlo.CudaMode()), host)) ≈ on_host rtol = 1e-12
        f_host(x) = sum(pricer(model(x), und, zr, AnalyticMethod(), host))
        f_device(x) = sum(pricer(model(x), und, zr, AnalyticMethod(), device))
        reference = ForwardDiff.gradient(f_host, x0)
        @test Zygote.gradient(f_device, x0)[1] ≈ reference rtol = 1e-10
        # Mooncake through the stateless rule of FinancialClosedFormsCUDAMooncakeExt
        cache = Mooncake.prepare_gradient_cache(f_device, x0)
        @test Mooncake.value_and_gradient!!(cache, f_device, x0)[2][2] ≈ reference rtol = 1e-10
    end
end
