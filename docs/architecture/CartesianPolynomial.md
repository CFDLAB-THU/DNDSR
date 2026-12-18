# Cartesian polynomial arithmetic

`CFV/Math/CartesianTaylorBasis.hpp` supplies a plan-wide arithmetic adapter
for the canonical total-degree Taylor ordering, degrees 1–3 in 2D/3D. It is
a numerical building block; its presence does not enable a Cartesian Cauchy
domain or a complete Cartesian FV/VR plan.

The cell-local coordinate is `xi = inverse(Q)*(x-c)/(h/2)`. Reconstruction
coefficients remain in this root frame and equation vector components remain
in their physical frame. `MakeCartesianTaylorBasis` validates the root axes
and prepares the shared derivative transformation once. The represented
inverse handles the small departure of rounded orthogonal axes from exact
orthogonality. Identity-root operators select the `IdentityFrame=true`
specialization once, bypassing rotation in both point and derivative loops.
Both specializations subtract the cell center in geometry precision before
converting to the selected numerical scalar. In particular, a float operator
does not lose a small represented displacement by first rounding two large
world coordinates to float.

The ordinary mean of `xi^alpha` is zero when any exponent is odd and otherwise
the product of `1/(alpha[k]+1)`. Reconstruction values subtract that mean;
derivatives do not. A separate `RadialMoment` accessor evaluates the affine
radial-weighted mean. Its caller must establish positive mean radius and
nonnegative radius throughout the cell, including an axis-touching cell.
This accessor alone does not admit an axisymmetric solver configuration.

The adapter stores only a fixed shared mode/transform table. Cell centers,
half-sides, moments and point evaluations have no persistent per-cell payload.
Callers validate finite represented points and positive half-side before the
hot loop, retain the shared table through device execution, and pass borrowed
views. The adapter neither selects quadrature nor owns topology, communication,
solution state or solver scheduling.

Maintained CPU tests use independent world-polynomial expansion for every
derivative and tensor quadrature for ordinary/radial moments. They include
translated, small-scale, rotated and reflected cells. The CUDA test evaluates
the same mathematical oracle on a nondefault stream with one shared device
table. Full FV/VR and Cauchy validation remains a separate acceptance scope.
