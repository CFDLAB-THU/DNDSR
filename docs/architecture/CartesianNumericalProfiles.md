# Cartesian numerical profiles

Cartesian and unstructured domains use the same Cauchy execution, reconstruction,
flux/source, auxiliary, and implicit scheduling. Mesh-dependent kernels receive
a concrete typed geometry view. Physical-model restrictions, arithmetic options,
and CUDA launch restrictions follow the existing unstructured backend; selecting
Cartesian geometry must not silently select a simpler numerical method.

The current domain contract is stationary and single-domain. No interpolating
Cartesian–unstructured interface is implied. CPU mixtures and chemical workers
continue through the common equation source path. The CUDA baseline admits
ACM/perfect-gas flow and their supported RANS models; it does not admit a Cantera
mixture backend. Cauchy does not currently expose an axisymmetric equation/source
profile for either mesh. Standalone radial CFV metrics therefore do not imply an
axisymmetric Cauchy solver.

## Wall-distance source

The wall is the physical patch set exposed by the active Cartesian topology,
filtered by the configured no-slip zones. This includes root boundary faces and
the staircase faces adjoining solid cells. It is the represented numerical wall,
not the original analytic or CGNS surface. Replaying the tree, solid records,
and resolved boundary zones reconstructs the same wall source; redistribution
rebuilds it on the destination ownership.

Each selected owned patch contributes one segment in 2D or two triangles in 3D
to `BoundaryGeometry::FromOwnedPatchUnion`. That ingress permits open unions
and supports nearest queries only: requesting closed-body classification fails
collectively. It must not be used to infer an interior from a subset of walls.

Preparation deduplicates local cell and face corners, queries their nearest wall
distances through `PreparedBoundaryQueries`, then interpolates these scalar
samples with positive bilinear/trilinear weights. No continuous distance is
implicitly available at arbitrary quadrature points. The nearest witness has
the query service's represented-geometry error; interpolation introduces the
usual cell-size error for a Lipschitz distance field. Corners on a coarse/fine
transition are evaluated at their own represented locations. The samples are
not a new globally continuous hanging-node finite-element field.

Periodic roots query the adjacent periodic images. Query radii expand from the
local patch size to the root diameter, with a number of rounds bounded by tree
height plus a constant. Rank-local storage is proportional to local corners and
owned wall patches plus rank metadata and bounded request batches. Distant-wall
searches can contact many ranks; there is no claimed constant-cost nearest-wall
search without extra geometry locality assumptions. The source is prepared for
the static mesh, not rebuilt during a nonlinear iteration.

Quadrature buffers use a uniform arithmetic row layout, with no per-cell prefix
array. Cell-center sampling, first-layer replacement and half-maximum-nodal
distance retain their unstructured policies. A missing selected wall uses the
established finite far-wall sentinel. First-layer resolved-wall consumers still
require a positive distance. These optional physics samples are distinct from
the forbidden per-cell CFV metric/basis/inverse caches.

## Pseudo-time smoothing

`nIterCellSmoothScale` retains the existing Euler pseudo-time rule. Start with
`h_i = volume_i / sum(face_area)` on active cells, then apply the same neighbor
min-filter for the configured number of passes, exchanging the input halo
between passes. The final factor is smoothed `h_i / initial h_i`. Solid cells
have identity factor and are excluded as fluid neighbors.

The solver owns the optional scalar factor and two temporary scalar fields used
during preparation. Zero passes keeps the factor empty. Neither the Cartesian
mesh nor CFV stores a new cell-size field, and the reconstruction basis stays
centered with h/2 scaling. CPU and CUDA execute the same recurrence.

## CUDA numerical dispatch

The existing thread and CTA-segment RHS kernels are templated on the geometry
publication. Their staging, field layouts, face reductions, optional double
buffering and row hoisting are shared. Reduced arithmetic uses the existing
polynomial, dissipation and flux kernels, with the same build/model restrictions:
for example reduced dissipation requires the Roe family, double buffering
requires FP64 CTA segments, and row hoisting requires FP64 thread mapping.
An unavailable or incompatible selector remains an error.

Volume sources use the same generated model/component/dimension/order kernels.
The Cartesian launch projection carries only the fields and arithmetic geometry
needed by those kernels; it does not upload a fresh descriptor or expand metrics
per source pass. RANS cell length is the maximum world-coordinate extent of the
box, computed from root axes and its key level, matching the unstructured
max-extent physics input for a rotated box.

Maintained tests pair real active unstructured boxes with Cartesian cells for
residuals, RANS sources/Jacobians and auxiliary viscosity, and compare CPU workers
and available CUDA profiles. Separate recurrence tests exercise pseudo-time
smoothing at 0/1/15 passes, adaptive topology and solid holes. These tests are
operator evidence; they do not replace vortex convergence and cylinder-flow
validation of the complete solver.
