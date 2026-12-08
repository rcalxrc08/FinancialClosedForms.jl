# Reactant (XLA): the closed-form prices compile with the parameters traced (FinancialToolbox ≥ 0.8.3 for a traced
# call/put flag, FinancialMonteCarlo's Reactant extension for the models). A traced number has no value while Reactant
# traces: the check of the shift would branch on it, which XLA cannot compile, so it is skipped (as FinancialToolbox and
# FinancialMonteCarlo do for their checks).
module FinancialClosedFormsReactantExt

using Reactant: TracedRNumber
import FinancialClosedForms: check_shift

check_shift(::TracedRNumber) = nothing

end # module
