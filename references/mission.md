# Mission

_Why the package exists and how to tell whether it succeeds._ (Layer 3 reference: stable, changes only with an entry in
`decisions.md`.)

## Purpose

Exact prices of European options for the models that have a closed form, behind the same `pricer` interface as the
numerical methods of FinancialMonteCarlo (Monte Carlo), FinancialFFT (Fourier) and VibratoMonteCarlo, so that a caller
switches between a closed form and a numerical method by the method only. FinancialCalibrator calibrates with it; the
numerical packages can test against it.

## Goals

- `pricer(model, und, zero_rate, AnalyticMethod(), opt)` for a `EuropeanOption` or a `EuropeanOptionSmile`, one
  broadcast of an isbits kernel over the strikes.
- Generic number types (Float32 in, Float32 out; dual numbers; traced Reactant numbers).
- Differentiable by ForwardDiff, Zygote, Mooncake and Enzyme, on the host and on the GPU (`CudaMode`).
- The closed forms come from FinancialToolbox.

## Non-goals

- Semi-analytic prices that need a numerical integral (Heston): FinancialFFT.
- Calibration, market data: FinancialCalibrator.

## Success criteria

- Black and Scholes equal to `blsprice` to 1e-12; mixtures equal to the weighted `blsprice` on the shifted spot and
  strike to 1e-12; FinancialMonteCarlo's Monte Carlo of the same model within its error.
- Zygote gradients inferred, every backend equal to ForwardDiff to 1e-12 on the host, 1e-10 on the device.
