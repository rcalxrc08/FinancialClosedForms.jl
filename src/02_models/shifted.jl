# Shifted models, ShiftedProcess(model, α) of FinancialMonteCarlo: S_T = A_T + α F, with F = S0 e^{(r-d)T} the forward of
# S and A_T the model started from A0 = (1 - α) S0. For a lognormal mixture this is the shifted lognormal mixture of
# Brigo and Mercurio; for Black and Scholes the displaced diffusion, a mixture of one component. Both are priced by the
# mixture kernel (lognormal_mixture.jl), which handles the strikes below the shift. FinancialMonteCarlo's Monte Carlo
# simulates the Brigo–Mercurio local volatility, whose European prices are these closed forms.
const LognormalMixtureModel = Union{BlackScholesProcess, LogNormalMixture}

mixture_volatilities(model::BlackScholesProcess) = (model.σ,)
mixture_component_weights(model::BlackScholesProcess) = (one(model.σ),)
mixture_volatilities(model::ShiftedProcess{<:LognormalMixtureModel}) = mixture_volatilities(model.model)
mixture_component_weights(model::ShiftedProcess{<:LognormalMixtureModel}) = mixture_component_weights(model.model)

# A DomainError thrown from a function of its own, out of the inlined code
@noinline throw_domain_error(value, msg) = throw(DomainError(value, msg))
# a validation, not a derivative (FinancialCalibrator#39): @non_differentiable, called without an @ignore_derivatives
# closure (FinancialCalibrator#43)
check_shift(α) = α < 1 ? nothing : throw_domain_error(α, "the shift must be below 1, A0 = (1 - α) S0 is the spot of the mixture")
ChainRulesCore.@non_differentiable check_shift(::Any)

function analytic_kernel(model::ShiftedProcess{<:LognormalMixtureModel}, S0, r, d, T)
    α = model.α
    check_shift(α)
    F = S0 * exp((r - d) * T)
    return LognormalMixtureKernel((1 - α) * F, α * F, mixture_volatilities(model), mixture_component_weights(model), r, T)
end
