# Static-solid cell-mean body forcing

The optional `DomainSettings.bodyForcing` capability consumes Geom's Cartesian
solid classification through the existing Cauchy volume-source operation.
Unstructured geometry keeps its no-hole path and rejects enabling this
capability. This is a numerical-library facility; the Cartesian Domain frontend
retains its admission gate until the remaining solver capabilities are ready.

`enabled` defaults to false. `relaxationTime` is a finite positive time in code
units with a representable reciprocal. `wallVelocity` is one finite three-vector
in solver coordinates, common to the domain's bodies. A nonzero target changes
the velocity relaxation, not the mesh pose. These parameters belong to Cauchy;
Geom retains the body/zone association and the static classification.

For an active `ForcingBand` cell, set `k=1/relaxationTime`; ordinary fluid cells
have `k=0`. Hole cells return before any physical-state or source-record read.
Only the cell mean is used, even with P1/P3 reconstruction. The residual receives
the integrated source `V*S(U_mean)`, with V computed by the metric provider.
No fractional volume, subcell wall flux, extra chi field or per-cell metric
cache is introduced. Staircase physical boundary fluxes remain active.

For ACM, the source is `-k*(u-wallVelocity)` in its three velocity equations and
zero in pressure. For compressible flow, with momentum m and `u=m/rho`, it is

```
S_rho = 0
S_m   = -k*(m-rho*wallVelocity)
S_E   = u dot S_m
```

Other equation blocks receive no body-force contribution. In particular this
law does not invent a turbulence or composition source. Existing constitutive
source admission and wall-distance requirements remain independent.

The host/device point law supplies the positive flow-block derivative. The
prepared RHS derivative record stores **`-V*dS/dU`** in logical row-major order
without temporal scaling. Matrix assembly maps that record into its selected
block layout and applies the existing residual scale. The `rhsQuadrature` mode
names the shared record facility: its body-force contribution is still the
exact cell-mean derivative. For forcing-only cases it can be used with P0/P1 as
well as modal reconstruction, and allocates no quadrature or modal source bank.
Centered assembly uses the same derivative law. ACM4 preserves these source
terms when it builds the temporal and face-flux blocks.

The nonzero compressible derivative entries are

```
dS_m/drho = k*wallVelocity       dS_m/dm = -k*I
dS_E/drho = k*|u|^2             dS_E/dm = k*(wallVelocity-2*u)
dS_E/dE   = 0
```

The continuous source ODE preserves density and internal-energy density:
`u(t)=wallVelocity+exp(-k*t)*(u(0)-wallVelocity)` and total energy changes by
the corresponding kinetic-energy difference. A discrete momentum/energy step
does not automatically inherit this property. For `z=k*dt` and initial slip v,
forward Euler changes internal-energy density by `-rho*z^2*|v|^2/2`; backward
Euler changes it by `rho*z^2*|v|^2/(2*(1+z)^2)`; endpoint trapezoidal changes it by
`-rho*z^3*|v|^2/(4*(1+z/2)^2)`. These identities distinguish the mechanical law
from its time-integration error. In particular, stable implicit velocity
relaxation does not prove exact thermal closure. The full Domain temporal,
stiffness and wall-flow qualification remains required before solver release.
The existing auxiliary-cell reduction includes the source rate in the spectral
sum, `sum_faces(A*lambda) + V*rotationBound + V*k`. Face spectral radii remain
unchanged. CFL selection consumes `CFL*V/sum`, and pseudo-time uses
`sum/(CFL*V*smoothScale)` through their existing operators. The reduction borrows
Geom's solid records from the same retained FV publication; it creates no rate
array, metric cache, communication or separate source step. Inactive cells
return before reading face operands or solid records and publish zero sums.
When forcing is disabled, no extra arithmetic is added to the baseline sum.
Nonfinite sums retain the existing invalid-CFL/pseudo-time diagnostic behavior
rather than being capped to a finite rate.

The thermal step limiter sees the full residual, but high/low residual blending
cannot remove a source common to both. Explicit source-only forward Euler needs
`k*dt<=2` for linear stability and `k*dt<=1` for monotone relaxation, with a
separate pressure/thermal bound. The added rate does not change a requested
fixed physical time step, select an integrator or introduce source splitting.
Full time-driver convergence, thermal-error and rejection qualification remains
a Cartesian Domain admission requirement.

`VolumeSourceGeometryRead` pins typed cell metrics, optional constitutive
quadrature/sampling, and the existing Geom solid records through execution.
Dispatch happens beneath `SubmitVolumeSource`; there is one source schedule,
one implicit stage equation and one physical-time controller. General metric
kernel descriptors do not carry the source-only solid records.
