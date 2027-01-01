# Derivatives, Float32 and GPUs

A price takes microseconds, so most of the choices on this page count only inside a calibration or with thousands of options.

## Which differentiation package

- **The parameters of the model**: ForwardDiff. There are few of them, and it is the fastest
- **Many inputs, such as the strikes or the points of a curve**: Mooncake or Enzyme in reverse mode
- **Code that already uses Zygote**: Zygote works too, and is slower

![Time of a smile of 100 options and of its gradient in the parameters and the spot, with three packages](assets/figures/gradient-light.svg)![Time of a smile of 100 options and of its gradient in the parameters and the spot, with three packages](assets/figures/gradient-dark.svg)

```@example performance
Main.DocumentationFigures.measured_note()  # hide
```

With ForwardDiff, write the prices as a function of a vector of parameters:

```julia
using FinancialClosedForms, FinancialMonteCarlo, ForwardDiff
model = ShiftedProcess(LogNormalMixture((0.12, 0.35), (0.6,)), -0.3)
und, rate = Underlying(100.0, 0.01), ZeroRate(0.02)
option = EuropeanOption(1.0, 110.0)
price(x) = pricer(with_parameters(model, x), und, rate, AnalyticMethod(), option)
x = FinancialMonteCarlo.parameter_vector(get_parameters(model))
ForwardDiff.gradient(price, x)
```

## Price many strikes together

Pass a smile or a surface, not one option at a time. A thousand options in one call take 100 to 400 times as long as one, not a thousand times:

![Time of a smile against its number of options, for two models in Float64 and Float32](assets/figures/smile-light.svg)![Time of a smile against its number of options, for two models in Float64 and Float32](assets/figures/smile-dark.svg)

`Float32` inputs give `Float32` prices, and long smiles are then two to three times faster.

## Use a GPU

Choose the mode in the method, or put the strikes in an array of the GPU. All the strikes are priced in one step:

```julia
using CUDA
pricer(model, und, rate, AnalyticMethod(; mode = CudaMode()), smile)
```

ForwardDiff, Zygote, Mooncake and Enzyme differentiate it there too. For a few hundred options the CPU is faster.
