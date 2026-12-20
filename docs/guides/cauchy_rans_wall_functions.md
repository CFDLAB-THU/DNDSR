# Cauchy RANS wall functions

Set `wallFunction` on each `noSlipWall` zone that needs a smooth-wall equilibrium treatment. The default is `resolved`. For example, a cooled body and a separately resolved support can share one compressible SA or SST domain.

```json
{
  "defaults": {
    "boundaries": {
      "2": {"kind": "noSlipWall", "thermal": "isothermal", "temperature": 280, "wallFunction": "nicholsNelson"},
      "3": {"kind": "noSlipWall"}
    }
  }
}
```

Temperatures, velocities, density, and viscosity use the equation's code units. The example assumes 280 is the intended wall temperature in those units. Use `wallFunction: "allmarasKnopp"` for ACM or for a low-Mach perfect gas. The equation's `rans.model` selects the SA or SST formula.

| Selection | Equations | Wall shear and heat | Treatment of the first cell |
|---|---|---|---|
| `resolved` | Existing supported equations | Use the reconstructed viscous flux | Existing model and configured resolved-wall treatment |
| `nicholsNelson` | Perfect-gas SA or SST | Compressible Spalding–White velocity law with Crocco–Busemann temperature relation | Infer eddy viscosity from the velocity-law derivative. Match SA working viscosity, or both SST $k$ and $\omega$. |
| `allmarasKnopp` | ACM or low-Mach perfect-gas SA or SST | Use the Allmaras analytic velocity law for SA and Knopp's blended law for SST. An isothermal perfect gas uses Kader's temperature law. ACM has no energy equation. | Evolve SA and SST $k$ with their zero physical wall values. Match first-cell $\omega$ for SST. |

### What the wall condition changes

The wall samples the adjacent **cell mean**. With outward unit normal $n$ and cell and face coordinates $x_1,x_f$, the matching height is $h=|(x_1-x_f)\cdot n|$. The velocity supplied to the law is the magnitude of the tangential part of $u_1-u_w$. This is a local first-cell calculation. It does not require a ray search or additional wall-normal stations. Higher-order reconstruction continues to operate in the bulk.

The law returns a friction velocity $u_\tau$ and a shear magnitude $\rho_w u_\tau^2$. The modeled wall applies that shear in the direction of the relative tangential velocity as **outward momentum flux**. For compressible flow it also applies heat into the wall as outward energy flux, with wall-motion work when appropriate. A positive heating rate therefore enters the fluid residual with a negative sign. At an adiabatic stationary wall the modeled heat flux is zero. Check that the flux used by any analysis is the saved conservative boundary flux, with its documented sign convention.

On a modeled compressible wall the convective flux uses the physical wall state on both sides. This removes the numerical shear and energy diffusion that a dissipative Riemann solver could otherwise add across the mirrored no-slip jump. ACM keeps its continuity flux and uses wall velocity for tangential momentum transport. The conserved energy flux includes mechanical work if the wall moves. Cauchy's boundary CSV reports the negative outward conservative flux, so on a stationary impermeable wall the heat into the wall is the negative of the reported energy flux.

For a resolved thermal comparison, set `numerics.noRsOnWall` to `true` on the resolved control and check the wall mass flux. A dissipative Riemann flux between isothermal ghost and interior states can transport mass and total energy numerically. In that case the saved energy flux alone does not measure conductive heating.

First-cell turbulence targets use face-center geometry. For a cell touching several eligible wall faces, the nearest in normal distance supplies the target. Zone ID and then face-center coordinates break ties. A prescribed scalar is excluded from the implicit transport defect and its convergence norm. The solver sets the target when it prepares a trial or stage state and when it applies a nonlinear correction. RHS and time-stage rate evaluations read the resulting owned means and may refresh the halos. The implicit preconditioner omits derivatives of the wall-law inversion.

During a selected nonlinear correction or pMG sweep, the wall law may write only its prescribed components that are also selected. A momentum-only correction leaves SA, $k$ and $\omega$ frozen. The whole-state projection at trial initialization and finalization is a separate operation. With split storage the flow block supplies read-only input to the projection.

### How the point laws are evaluated

**Nichols–Nelson.** Assume constant pressure between cell and wall, so $\rho_w=\rho_1 T_1/T_w$. Use the configured viscosity model at each temperature. Write $U=|(u_1-u_w)_t|$, $s=U/u_\tau$, $r=Pr^{1/3}$ and $A=rU^2/(2c_pT_w)$. For an adiabatic wall set $T_w=T_1+rU^2/(2c_p)$. With $x$ the fraction of matching velocity, the temperature profile is $T/T_w=1+(T_1/T_w-1+A)x-Ax^2$. Its White transformation has the finite form

$$
J=\int_0^1 \sqrt{T_w/T(x)}\,dx
=\frac{2}{\sqrt A}\tan^{-1}\!\left(\frac{\sqrt A}{1+\sqrt{T_1/T_w}}\right).
$$

Use its continuous limit at $A=0$. Solve $sY(s)=Uh/\nu_w$ with $z=0.4s$ and

$$
Y(s)=s+e^{-2.2}\left[e^{zJ}-1-z-z^2/2-z^3/6\right].
$$

The signed isothermal heating rate is $q_w=\rho_w c_p(u_\tau/s)[T_1-T_w+rU^2/(2c_p)]/Pr$. At stagnation use the molecular conduction limit. For the turbulence target, differentiate the White curve with the local compressibility and heat-transfer parameters held fixed. Its exponential term acquires a factor $\sqrt{T_w/T_1}$. A negative inferred eddy viscosity is clipped to zero. For SA, invert $\chi f_{v1}(\chi)=\nu_{t,1}/\nu_1$. For SST, use the root-sum-square of the viscous and log-layer frequencies and $k_1=\omega_1\nu_{t,1}$. [Nichols and Nelson](https://doi.org/10.2514/1.3539)

**Allmaras/Knopp.** Solve $y^+ U^+(y^+)=Uh/\nu_w$ then $u_\tau=y^+\nu_w/h$. For SA the closed-form profile integrates $dU^+/dy^+=[1+\chi f_{v1}(\chi)]^{-1}$ with $\chi=0.41y^+$ and $c_{v1}=7.1$. For SST use Knopp's equations 15–18 for velocity and 20–22 for $\omega$. The viscous frequency is $6\nu_w/(0.075h^2)$. Both low-speed laws assume a smooth wall. The compressible low-Mach option uses the molecular Prandtl number in Kader's $T^+(y^+,Pr)$ and $q_w=\rho_w c_p u_\tau (T_1-T_w)/T^+$. Kader's law is a separate thermal closure. [Allmaras, Johnson and Spalart, §4](https://www.iccfd.org/iccfd7/assets/pdf/papers/ICCFD7-1902_paper.pdf) · [Knopp et al.](https://doi.org/10.1016/j.jcp.2006.05.003) · [Kader temperature law](https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/pdf/Ansys_CFX-Solver_Theory_Guide.pdf#page=164)

### Applicability

Use the first **cell-center** height $h$ to compute $y_1^+=h u_\tau/\nu_w$. For Nichols–Nelson, Nichols recommends a target near 50 and a maximum of 100. For the Allmaras/Knopp profiles the physical upper limit is the outer edge of the local logarithmic layer, which varies with the flow. Alrutz and Knopp recommend refining to $y_1^+=5$–$10$ near stagnation, in developing flow or in a strong adverse pressure gradient, and $1$–$5$ in separated flow. These are mesh guidelines. Cauchy evaluates the selected law without imposing a $y^+$ cutoff. [Nichols, chapter 10, application hints](https://www.nasa.gov/wp-content/uploads/2025/09/turbulence-guide-v4-01.pdf#page=197) · [Alrutz and Knopp, section 2](https://num.math.uni-goettingen.de/bail/documents/proceedings/alrutz.pdf)

These equilibrium closures assume a smooth turbulent boundary layer with approximately constant shear and pressure through the matching height. Low Mach alone does not guarantee weak property variation across a heated or cooled layer. Use the compressible law when recovery heating is material. Stagnation, separation, transition, roughness, shock interaction and strong pressure gradients require independent validation. The molecular stagnation limit is a numerical limit of this local closure, not a stagnation-point heating correlation.
