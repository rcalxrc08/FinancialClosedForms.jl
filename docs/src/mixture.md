```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Theory</span> Prices, dynamics and smile</p>
```

# The lognormal mixture

```@raw html
<p class="fc-page-lede">Why the price of a shifted lognormal mixture is a sum of Black prices, why no static arbitrage is possible, which diffusion has these prices, and what each parameter does to the smile. Each result is checked
with the package when this site is built.</p>
</div>
```

The model is that of [Brigo and Mercurio](#References). In FinancialMonteCarlo it is `ShiftedProcess(LogNormalMixture(η, λ), α)`.

## The model

!!! definition "The shifted lognormal mixture"
    With volatilities ``\eta_1, \dots, \eta_n > 0``, weights ``w_1, \dots, w_n > 0`` of sum one and a shift ``\alpha < 1``, the spot is

    ```math
    S_t = \alpha F_t + A_t, \qquad F_t = S_0 e^{(r - d) t}, \qquad A_0 = (1 - \alpha) S_0,
    ```

    where the law of ``A_T`` is a mixture of lognormal laws with the same mean ``(1 - \alpha) F_T``: its density is ``p(T, a) = \sum_j w_j\, p_j(T, a)``, with ``p_j`` the density of

    ```math
    A^j_T = (1 - \alpha) F_T \exp\!\left(-\tfrac12 \eta_j^2 T + \eta_j \sqrt{T}\, Z\right), \qquad Z \sim \mathcal N(0, 1).
    ```

The free weights are ``\lambda_j = w_j`` for ``j < n``, and ``w_n = 1 - \sum_{j<n} \lambda_j``. With ``\alpha = 0`` it is `LogNormalMixture(η, λ)`; with ``n = 1`` it is the displaced diffusion, `ShiftedProcess(BlackScholesProcess(σ), α)`.
The spot stays above ``\alpha F_t``: with a negative shift it can fall below zero, with a small probability when the shift is small.

## The price

!!! theorem "A mixture of Black prices"
    With ``\kappa = K - \alpha F_T``, a European option of strike ``K`` costs

    ```math
    C(T, K) = \sum_{j=1}^n w_j\, C_{\text{black}}\!\left((1 - \alpha) F_T,\, \kappa,\, r,\, T,\, \eta_j\right) \qquad (\kappa > 0),
    ```

    and the same for a put. For ``\kappa \le 0`` the call is ``e^{-rT}(F_T - K)`` and the put is zero.

!!! details "Proof"
    ``(S_T - K)^+ = (A_T - \kappa)^+``, and the expectation under a mixture is the mixture of the expectations:

    ```math
    C(T, K) = e^{-rT} \int_0^\infty (a - \kappa)^+ \sum_j w_j\, p_j(T, a)\, da = \sum_j w_j\, e^{-rT}\, \mathbb E\!\left[(A^j_T - \kappa)^+\right].
    ```

    ``A^j_T`` is lognormal with mean ``(1 - \alpha) F_T`` and log-variance ``\eta_j^2 T``, so each term is Black's formula. For ``\kappa \le 0`` the call is always exercised, since ``A_T > 0``:
    ``e^{-rT}\, \mathbb E[A_T - \kappa] = e^{-rT}\left((1 - \alpha) F_T - K + \alpha F_T\right) = e^{-rT}(F_T - K)``.

One price costs ``n`` Black formulas, and its derivatives in the parameters are as simple. In the weights they are differences of Black prices; in ``\eta_j`` a vega, times ``w_j``.

## No static arbitrage

Prices of calls on one maturity are free of arbitrage when they are convex in the strike, with a slope between ``-e^{-rT}`` and zero, and across maturities when the prices on the normalized strike ``k = K / F_T`` do not decrease with ``T``.

!!! theorem "Free of static arbitrage, for all parameters"
    The risk-neutral density of ``S_T`` at ``K`` is ``p(T, K - \alpha F_T) \ge 0``, of integral one and mean ``F_T``, and ``e^{rT} C(T, k F_T) / F_T`` does not decrease with ``T``.

!!! details "Proof"
    Breeden and Litzenberger: differentiating ``C = e^{-rT} \int (s - K)^+ p_{S_T}(s)\, ds`` twice in the strike,

    ```math
    e^{rT} \partial_K C = -\,\mathbb P(S_T > K) \le 0, \qquad e^{rT} \partial_K^2 C = p_{S_T}(K) \ge 0 .
    ```

    The density of ``S_T = \alpha F_T + A_T`` is that of ``A_T`` at ``K - \alpha F_T``: a mixture of densities, which is a density, of mean ``\alpha F_T + (1 - \alpha) F_T = F_T``. In the maturity, ``S_T / F_T = \alpha + (1 - \alpha) M_T``, where
    ``M_T`` is ``\exp(-\eta_j^2 T / 2 + \eta_j \sqrt T Z)`` with probability ``w_j``. For each ``j`` the expectation of a convex function of that exponential does not decrease with ``T`` (it is a martingale, by Jensen's inequality), and so
    neither does the weighted sum.

No constraint is needed on the parameters beyond their signs, which is what makes the model convenient in a calibration.

Here the closed form of the package is traced with a symbolic strike by [Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl), checked against `pricer`, differentiated twice exactly, and compared with the mixture of the
lognormal densities, for volatilities 15% and 35%, weights 0.6 and 0.4, ``\alpha = -0.2``, ``r = 2\%``, ``d = 1\%``, ``T = 1``:

```@eval
Main.DocumentationFormulas.breeden_litzenberger_check()
```

## A diffusion with these prices

The definition gives the law of ``A_T`` at each ``T``, not the paths. Several processes have these laws. The simplest one draws ``j`` at time zero with probability ``w_j`` and keeps ``\eta_j`` forever; there the volatility is known just after time
zero, which no market shows. Brigo and Mercurio found the diffusion.

!!! theorem "Brigo–Mercurio"
    The solution of ``dA_t = (r - d) A_t\, dt + \sigma(t, A_t)\, A_t\, dW_t`` with

    ```math
    \sigma^2(t, a) = \frac{\sum_j w_j\, \eta_j^2\, p_j(t, a)}{\sum_j w_j\, p_j(t, a)}
    ```

    has the density ``p(t, a) = \sum_j w_j\, p_j(t, a)`` at every ``t``.

!!! details "Proof"
    Each ``p_j`` is the density of a geometric Brownian motion of volatility ``\eta_j``, and solves its Fokker–Planck equation

    ```math
    \partial_t p_j = -\partial_a\!\left((r - d)\, a\, p_j\right) + \tfrac12 \partial_a^2\!\left(\eta_j^2 a^2 p_j\right).
    ```

    The equation is linear. The weighted sum gives, with ``\sum_j w_j \eta_j^2 p_j = \sigma^2 p``,

    ```math
    \partial_t p = -\partial_a\!\left((r - d)\, a\, p\right) + \tfrac12 \partial_a^2\!\left(\sigma^2(t, a)\, a^2 p\right),
    ```

    the Fokker–Planck equation of the diffusion. ``\sigma^2`` is an average of the ``\eta_j^2``, so it is bounded and bounded away from zero. Brigo and Mercurio show that the equation has a unique strong solution when the
    volatilities of the components agree in a short initial interval, and that the solution has this density.

The same local volatility comes out of Dupire's formula, which recovers it from the prices. Without rates and dividends,

```math
\sigma^2(T, K) = \frac{2\, \partial_T C}{K^2\, \partial_K^2 C},
```

and a Black price satisfies ``\partial_T C_j = \tfrac12 \eta_j^2 K^2\, \partial_K^2 C_j`` with ``\partial_K^2 C_j = p_j(T, K)``: summing over ``j`` gives the average of the theorem.

FinancialMonteCarlo simulates this diffusion, so its Monte Carlo prices of European options converge to the closed form, and a model calibrated with the closed form prices path-dependent options consistently. Here Dupire's formula,
applied with exact derivatives to the closed form of the package, is compared with the local volatility that the simulation uses, for volatilities 15% and 35% and weights 0.6 and 0.4:

```@eval
Main.DocumentationFormulas.dupire_check()
```

## What each parameter does to the smile

The implied volatility has no closed form, but near the money and for a small ``\eta^2 T`` it has an expansion that says what the parameters do. Let ``x = \log(K / F_T)`` and

```math
m = \sum_j w_j\, \eta_j , \qquad q = \sum_j \frac{w_j}{\eta_j} .
```

!!! theorem "Level, skew and curvature at the money"
    As ``T \to 0`` the implied volatility ``\sigma(T, x)`` has at ``x = 0``

    ```math
    \sigma \to (1 - \alpha)\, m, \qquad
    \partial_x \sigma \to \frac{\alpha\, m}{2}, \qquad
    T\, \partial_x^2 \sigma \to \frac{1}{1 - \alpha} \left(q - \frac1m\right) \ge 0 .
    ```

!!! details "Proof"
    Let ``y = K / F_T - 1 = x + O(x^2)``, ``z = y / \sqrt T`` be fixed, ``s_j = (1 - \alpha)\, \eta_j``, and ``b(u) = \mathbb E[(Z - u)^+] = \varphi(u) - u\,(1 - \Phi(u))``. Then

    ```math
    \frac{S^j_T}{F_T} - 1 = s_j \sqrt T\, Z + \frac{s_j \eta_j}{2}\, T\, (Z^2 - 1) + O(T^{3/2}) .
    ```

    Since ``\mathbb E[(Z^2 - 1) 1_{Z > u}] = u\, \varphi(u)``, the price divided by ``e^{-rT} F_T`` of the mixture is

    ```math
    \sqrt T \sum_j w_j\, s_j\, b\!\left(\frac{z}{s_j}\right) + \frac{T}{2}\, z \sum_j w_j\, \eta_j\, \varphi\!\left(\frac{z}{s_j}\right) + O(T^{3/2}) ,
    ```

    and Black's price of volatility ``\sigma`` is the case of one component, ``s = \eta = \sigma``. Write ``\sigma = \Sigma_0(z) + \sqrt T\, \Sigma_1(z) + \dots`` and compare.

    *First order:* ``\Sigma_0\, b(z / \Sigma_0) = \sum_j w_j\, s_j\, b(z / s_j)``. The derivatives of ``\sigma\, b(z / \sigma)`` are ``\varphi(z / \sigma)`` in ``\sigma``, ``-(1 - \Phi(z / \sigma))`` in ``z`` and
    ``\varphi(z / \sigma) / \sigma`` twice in ``z``. At ``z = 0`` this gives ``\Sigma_0 = \sum_j w_j s_j = (1 - \alpha)\, m``, then ``\Sigma_0' = 0``, then

    ```math
    \frac{1}{\Sigma_0} + \Sigma_0'' = \sum_j \frac{w_j}{s_j} = \frac{q}{1 - \alpha}.
    ```

    At ``x = 0``, where ``\Sigma_0' = 0``, a second derivative in ``x`` is ``1 / T`` times one in ``z``: the curvature. It is not negative, since ``q\, m \ge 1`` (Cauchy–Schwarz).

    *Second order,* for ``z \to 0``: ``\varphi(0)\, \Sigma_1 + \tfrac12 z\, \varphi(0)\, \Sigma_0 = \tfrac12 z\, \varphi(0)\, m``, so ``\Sigma_1 = \tfrac12 z\, (m - (1 - \alpha)\, m) = \tfrac12 z\, \alpha\, m``, and ``\sqrt T\, \Sigma_1 = \tfrac12 \alpha\, m\, y``: the slope.

So the parameters have separate roles:

- the **mean volatility** ``m``, with the shift, sets the level at the money;
- the **shift** gives the skew: a negative ``\alpha`` a smile that falls with the strike, as on an index, and no shift no skew;
- the **spread of the volatilities** gives the convexity, which is zero only when they are all equal.

The limits are close to the implied volatilities well beyond small maturities. Here `blsimpv` inverts the closed-form prices, with volatilities 12% and 35%, weights 0.6 and 0.4:

```@eval
Main.DocumentationFormulas.smile_expansion_check()
```

## The limit of the model: the term structure

The last formula also says what the model cannot do. The curvature of the smile decays as ``1 / T``, the skew does not depend on ``T``, and neither does the level: three facts that no choice of constant parameters changes. A market
where the convexity decays more slowly, or where the skew is steeper at short maturities, is not reproduced at all maturities by one set of parameters. The model fits a few close maturities, or one at a time, better than a whole surface.

The local volatility has a consequence of its own. As ``t`` grows the ``p_j`` spread and ``\sigma(t, a)`` flattens around each level, so the smile that the model predicts for a future date is flatter than today's. It matters for forward
starting and cliquet options, not for the European quotes of the calibration.

[FinancialCalibrator.jl](https://rcalxrc08.github.io/FinancialCalibrator.jl/) calibrates the model with `AnalyticMethod()`: the loss has no numerical noise, so the optimizer reaches a stationary point to machine precision.

## References

- D. Brigo and F. Mercurio, *Lognormal-Mixture Dynamics and Calibration to Market Volatility Smiles*, International Journal of Theoretical and Applied Finance 5(4), 427–446, 2002.
- D. Brigo, F. Mercurio and F. Rapisarda, *Smile at the Uncertainty*, Risk 17(5), 97–101, 2004.
- D. T. Breeden and R. H. Litzenberger, *Prices of State-Contingent Claims Implicit in Option Prices*, Journal of Business 51(4), 621–651, 1978.
- B. Dupire, *Pricing with a Smile*, Risk 7(1), 18–20, 1994.
- F. Black, *The Pricing of Commodity Contracts*, Journal of Financial Economics 3, 167–179, 1976.
