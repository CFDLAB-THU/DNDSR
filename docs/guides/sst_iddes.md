# SST-IDDES in Cauchy

Select `equation.rans.model = "KOmegaSST"`, `sstHybridMode = "IDDES"` and
`desScale = 1` for the simplified SST-IDDES length of Gritskevich et al.
(2012), Appendix 2. The default `F2Shielded` selector retains the existing
SST source. The separate `desMode` field selects the SA hybrid formulation.
Select `sstHybridMode = "WMLES"` to retain the geometric WMLES branch
alone, with $f_R=\min(2\exp[-9\alpha^2],1)$.

For the SST blend function $F_1$, wall distance $d_w$, and maximum cell
length $h_{\max}$, the hybrid length is

$$
\begin{aligned}
\ell_R &= \frac{\sqrt{k}}{0.09\omega}, &
\Delta &= \min\{0.15\max(d_w,h_{\max}),h_{\max}\}, \\
\ell_L &= s (0.78F_1 + 0.61(1-F_1))\Delta, &
\ell_I &= f_R\ell_R + (1-f_R)\ell_L.
\end{aligned}
$$

Here $s$ is `desScale`. The shielding uses
$r_{dt}=\nu_t/(0.41^2d_w^2\|\nabla\mathbf{u}\|_F)$,
$\alpha=0.25-d_w/h_{\max}$, and
$f_R=\max\{\tanh[(20r_{dt})^3],\min(2\exp[-9\alpha^2],1)\}$.
The code guards the denominator for a vanishing velocity gradient.
The elevation function is zero as in the simplified form. The destruction
of $\rho k$ is $\rho k^{3/2}/\ell_I$. The solver uses the same length in
the frozen $k$ destruction diagonal and uses $f_R$ for optional
DES-dependent flux dissipation.

Cauchy uses its existing principal-axis cell extent for $h_{\max}$. The
paper uses maximum edge length. The implementation reuses Cauchy's
SST-2003m production, existing viscosity cap and wall conditions. This
control applies to Cauchy's shared CPU and CUDA source paths.
[Gritskevich et al., Appendix 2](https://doi.org/10.1007/s10494-011-9378-4)
