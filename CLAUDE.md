# CLAUDE.md

**FinancialClosedForms.jl** prices European options, vanilla and cash-or-nothing (one option, a smile, a surface) of models with a closed form through
FinancialMonteCarlo's `pricer(model, und, zero_rate, AnalyticMethod(), opt)`: Black and Scholes, lognormal mixtures and
their shifted versions (displaced diffusion, the shifted lognormal mixture of Brigo and Mercurio). Generic in the number
type, differentiable by every AD backend, on the GPU in `CudaMode`. Moved out of FinancialCalibrator (its #19), which
depends on it; registered in the private LocalRegistry (`rcalxrc08/LocalRegistry`), not in General. Goals and
non-goals: `references/mission.md`; why things are the way they are: `references/decisions.md`.

This workspace follows the Interpretable Context Methodology (layered context, arXiv:2603.16021): load only what the
task needs.

| Layer | Where | What |
|:--|:--|:--|
| 0 | this file | identity, map, rules that hold everywhere |
| 1 | `CONTEXT.md` | which stage or folder a task belongs to, shared references |
| 2 | `src/0N_*/CONTEXT.md`, `ext/`, `test/`, `benchmark/`, `docs/` | a contract per stage: inputs, process, outputs, runtime checks |
| 3 | `references/*.md` | stable facts, decisions and measurements, loaded when a contract lists them |
| 4 | `state/STATUS.md` | what is in flight: current focus, open issues, known problems |

Startup: read `state/STATUS.md`, then route the task through `CONTEXT.md`. Runtime truth comes from a Kaimon session
for this project (`kaimon.toml` pins the Julia); each contract's Verify table lists the checks to run after a change.

Map: `src/FinancialClosedForms.jl` includes `01_method` (`AnalyticMethod`, the generic `pricer`) → `02_models`
(`analytic_kernel` and the kernel of each model: `black_scholes.jl`, `lognormal_mixture.jl`,
`shifted.jl`, and `binary.jl` for the cash-or-nothing payoffs) → `03_quotes` (a surface in one broadcast); `ext/` the Mooncake rule on CUDA and the Reactant
check; `test/` the suite (`test/cuda/` local GPU tests); `benchmark/` the BenchmarkTools suite; `docs/` the Documenter site (rcalxrc08.github.io/FinancialClosedForms.jl).

Rules for every change (details in `references/conventions.md` and `references/autodiff.md`):

- Closed forms come from FinancialToolbox (`blkprice`, `blsprice`), never written by hand.
- No `Float64` literals or buffers: Float32 in, Float32 out. The kernel is an isbits callable `(K, isCall) -> price`
  (a GPU broadcast captures it), straight code for Zygote: no branch on the flag (`Bool *` selects), no tuple `map`, no
  `oftype`; validations are named functions marked `@non_differentiable`.
- `@muladd`/`muladd` for every `a * b + c`; reuse the author's packages and established libraries.
- Format with `.JuliaFormatter.toml`; update the CONTEXT.md, references and `state/STATUS.md` a change touches in the
  same commit (a new rule also gets an entry in `references/decisions.md`); default branch `master`; push to `origin`.
- Releases: bump `Project.toml` and `CITATION.cff` together, register in LocalRegistry, then tag `vX.Y.Z` and create
  the GitHub release (no TagBot there).
