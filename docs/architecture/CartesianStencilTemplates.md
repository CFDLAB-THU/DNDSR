# Cartesian stencil keys and symmetry maps

`CFV/Math/CartesianStencilTemplate.hpp` supplies checked geometry keys and
signed Taylor-mode permutations for shared reconstruction template preparation.
It does not implement reconstruction matrices, inverse/rank decisions, a device
template bank or a solver path. The shared FV/VR owner remains responsible for
those numerical operations and for its configuration identity.

## Exact local geometry

`CartesianStencilSignature<dim>` is a bounded value containing at most
`2*d*2^(d-1)` face records. Construct it transiently from the existing Geom
incidence; it introduces no per-cell key or template-ID array. `FromFaces`
validates and sorts records into geometric order. Equality compares records,
not struct padding, so the struct's raw bytes are not a serialization format.

Each record contains its normal axis/sign, whole or half-size patch, patch
center, relative neighbor level and center, boundary role, finite BC class and
a self-image flag.
Coordinates are **twice** the cell reference coordinate `xi=(x-c)/(h/2)`:

| Neighbor | Relative level | Patch center tangent | Neighbor center normal | Neighbor center tangent |
|---|---:|---|---|---|
| Same size | 0 | 0 | +/-4 | 0 |
| Finer | +1 | +/-1 | +/-3 | Equal to patch center |
| Coarser | -1 | 0 | +/-6 | +/-2 |

Patch normal coordinates are always +/-2. Tangential coordinates retain every
fine patch and the coarser neighbor's offset; reducing the key to relative
levels alone would lose this information. `FaceFromKeys` derives these integers
from `DyadicNodeKey` and `FaceKey`, validating alignment, bounded support and
parent levels without floating-point coordinates. Its intermediate integers
fit the existing Geom maximum tree heights. Absolute level, cell IDs, SFC,
partition, physical root scale and orientation do not enter this geometric key.

Every cell side must have one full patch or exactly `2^(d-1)` distinct half
patches. Missing, duplicated and overlapping patches fail. Relative levels
outside the face 2:1 contract fail. Validation establishes these local rules;
it does not prove a hypothetical signature is globally realizable in a balanced
tree, nor establish a wider node/radius stencil. Production records come from
Geom's admitted tree publication. A bank may eliminate unrealizable signatures
during its separate enumeration.

Roles are `Interior`, `DomainBoundary`, and `PhysicalSolid`. Interior requires
class zero; both physical roles require a class in the configured range
`1..N`, with `N <= 255`. A solid face retains the actual inactive neighbor
geometry, with no interpolation receiver. Domain boundaries have no neighbor
and occupy a full root side. The key adapter rejects unpaired interior faces.
`FaceFromImages` accepts separate signed integer shifts for the neighbor and
patch, in units of the root extent. Production obtains these from the retained
Geom parent-slot/image contract. `FaceFromKeys` remains the nonperiodic adapter;
an unshifted opposite-root key is not an ordinary adjacent cell. Image arithmetic
never creates an out-of-root `DyadicNodeKey` or changes the tree hierarchy.

The self flag distinguishes a periodic image sharing the receiver's material
coefficient row. It is allowed only for a whole, same-level interior patch.
The shared bank assembles its effective diagonal as `A - sum(B_self)` before
rank truncation or inversion, including matrix-only and diagnostics-only
profiles. Self coupling/mean entries are zero, and sweeps/raw linear actions
do not apply those off-diagonal terms again. Secondary polynomial/WBAP maps
still evaluate the translated image of the material polynomial. A self flag
survives signed-axis canonicalization; it is part of key equality and encoding.

The BC class describes an operator class, not a source zone ID or prescribed
value. The owner maps its bounded zone/operator palette to classes and includes
that mapping and numerical functional settings in the bank identity. Time-varying
boundary values remain inputs. A geometric key alone is not a complete matrix
cache key: degree, quadrature, rank cutoff and any scale-dependent parameters
must remain in bank configuration or its finite level key.

## Symmetry and coefficients

`CartesianAxisSymmetry<dim>` represents `y[a]=sign[a]*x[source[a]]`. `All()`
enumerates all 8 square or 48 cube signed-axis permutations in deterministic
order; `Inverse()` is exact. `CanonicalizeCartesianStencil` chooses the
lexicographically least transformed signature and returns its original-to-
canonical map. A nontrivial stencil stabilizer can give multiple equivalent
maps; the first group element wins deterministically.

Canonicalization is CPU bank setup **per distinct raw key**, not 48 searches
per cell in a numerical kernel. The shared bank retains the mapping
from raw keys to canonical entries and transformations. Deriving a raw key
does not require a geometric search or per-cell template storage.

`MakeCartesianTaylorModeMap` uses the existing canonical Taylor order for
degrees 1–3, including constant mode zero. For `y=Q*x`, the returned permutation
and signs satisfy `p_original(x)=p_canonical(y)`. `ToCanonical` and `ToOriginal`
are inverse bounded array operations, available to CPU/device consumers.
The same signs apply to ordinary cube zero-mean modes: odd moments vanish,
and even moments are invariant under signed-axis permutations. Physical vector
components and a root-to-world derivative transform are separate operations.

The full symmetry group assumes the scalar operator/BC classes transform
covariantly with their face normals. A world-fixed anisotropic functional or
direction-dependent class needs a restricted symmetry set or a different bank
configuration; this helper does not certify covariance. Axisymmetric radial
measure is outside the ordinary-cube mean argument.

The maintained CPU test independently transforms absolute integer cell and
face keys, compares all group actions and canonical keys, and checks polynomial
and zero-mean equality mode by mode in 2D/3D. It covers level/patch/BC distinctions,
root-pose independence and rejected malformed keys. Device annotations on the
bounded arithmetic are not a CUDA execution receipt; device bank integration
and numerical template acceptance require their additional tests.

Periodic qualification must additionally check independently formed image
coordinates and `A - B_self` operators, both raw slots of a one-cell periodic
root, split seams, and cached/uncached basis evaluation. A periodic topology or
successful template construction alone is not a solver-accuracy result.
