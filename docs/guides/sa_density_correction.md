# Conservative Catris–Aupoix density correction

In Cauchy, set `equation.rans.model` to `"SA"` and
`equation.rans.saDensityCorrection` to `"CatrisAupoixCons"`. The default
`"None"` uses the existing SA equations. Set `equation.rans.sa.useFt2`
to `false` for the published no-`ft2` variant. The density correction
works with the existing SA RANS and DES length selections.

Let $\rho$ be density, $\mu$ molecular dynamic viscosity,
$\tilde\nu$ the SA working kinematic viscosity, $\sigma=2/3$, and
$c_{b2}=0.622$. For nonnegative $\tilde\nu$, the positive diffusion
flux and nonlinear diffusion source of the conservative $\rho\tilde\nu$
equation are

$$
\boldsymbol F_d =
\frac{(\mu+\rho\tilde\nu)\nabla\tilde\nu +
      \tfrac12\tilde\nu^2\nabla\rho}{\sigma},
\qquad
S_d = \frac{c_{b2}}{\sigma}
      \left|\nabla(\sqrt\rho\,\tilde\nu)\right|^2 .
$$

Cauchy divides these terms by the configured SA reference viscosity
because its stored variable is $\rho\tilde\nu/\mu_{\mathrm{ref}}$.
The new source replaces the original nonlinear diffusion and its
density-gradient term. Advection uses conservative form, corresponding
to $\beta=0$ in the TMR expression. Negative iterates use the existing
SA-neg recovery branch. Eddy viscosity, the DES length, the production
and destruction formulas, and the frozen destruction diagonal retain
their existing conventions. The CPU and CUDA point operators use the
same implementation.

[TMR, SA-noft2-Catris and conservative variant](https://tmbwg.github.io/turbmodels/spalart.html#saCatris)
