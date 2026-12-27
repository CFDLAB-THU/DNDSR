# Cartesian finite-volume gradients

`CFV::GradientPlan` prepares GG, least-squares (LS), and corrected Green–Gauss
(GGMP) operators through the common finite-volume plan. The overload taking
`FiniteVolumePlan` selects the concrete backend; the existing overload taking
an `UnstructuredMesh` remains available. Evaluation, physical/modal conversion,
Barth limiting, WBAP, placement and queued submission use the existing public
entrypoints. They do not introduce a separate solver schedule.

The Cartesian profile uses Euclidean, nonperiodic two- or three-dimensional
cells with complete face-neighbor closure and face 2:1 balance. The FV owner
retains an explicit all-active or physical-solid activity publication. Active
cells see solid interfaces as physical boundaries. Stationary holes have no
[numerical row](CartesianDomain.md#numerical-rows-and-material-leaves).
Stage-inactive interval rows are skipped. Periodic, axisymmetric and
Cauchy solver integration remain separate profiles.

## Shared operators and arithmetic geometry

Each cell derives a bounded signature from its conforming face patches,
neighbor-level differences and boundary-sample inclusion. Setup prepares one
normalized operator per encountered signature. Owned cells with the same
signature share that table; they retain no per-cell weights, inverse matrix,
metric array or template ID. Raw signatures preserve the represented root
frame; preparation does not assume that its binary rotation matrix is exactly
orthogonal. Cell/face coordinates and normals remain arithmetic geometry.

CFV and the Cauchy limiter share `CartesianFaceDisplacement`. For the
selected parent side, map the reference patch center through the root axes
and scale by half the parent side length. The normal component in root
coordinates is ±h/2. Tangential components are zero on a whole side and
±h/4 on a split coarse side. This calculation avoids subtracting large world
coordinates to obtain a small difference. The explicit side distinguishes
the two periodic images when a cell neighbors itself. With radial weighting
the displacement is relative to the volume barycenter, including the
radius-weighted shift from the box center.

The normalized weights scale as `1/h`, where `h` is the cell side. Relative
SVD filtering is performed on the normalized system. LS requires full retained
rank equal to spatial dimension; GGMP permits its truncated pseudoinverse.
The physical scale and final weights must remain representable. An
unrepresentable operator is rejected during preparation rather than being
hidden by normalization.

`StorageReport()` distinguishes shared signature/weight tables from boundary
addressing and work selections. These are payload/allocation counts, not whole
process memory. Runtime fields, caller workspaces, retained geometry, setup
maps and Eigen temporaries have separate ownership. Repeating cells of an
existing class must not grow the shared numerical tables.

Uncorrected GG retains its baseline discrete formula. It need not recover an
affine field exactly on every coarse/fine configuration. Such a result must be
compared with independently assembled GG weights, rather than with an
inapplicable affine-exactness claim.

## Boundary conventions

Gradient boundary packets contain one physical face-center value per owned
boundary incidence, independently of the FV quadrature degree. Cartesian
packet addressing retains compact face, active-cell and original-slot IDs;
query coordinates and outward normals are generated from geometry. Physical
solid boundaries may have their active cell in canonical parent slot one.
The raw solid neighbor still supplies patch level/geometry, while the numerical
neighbor is absent. Obtain host-only boundary queries before device placement.

`extrapolatedZones` excludes prescribed samples from **LS only**. Excluded faces
remain in the public packet layout, but LS neither reads their values nor
includes them in its fit. GG and GGMP still consume those prescribed samples.
This policy is independent of the FV plan's WBAP mirror zones. A finite shared
zone-policy table handles both root and physical-solid boundary labels.

Barth bounds use neighboring means. Boundary faces still contribute evaluation
locations, but prescribed boundary values do not enlarge those bounds. WBAP
uses physical-gradient vectors and the existing scalar or characteristic
formulas. Spatial reflection and reflection of selected equation-vector
components are separate operations. Characteristic matrices remain explicitly
supplied numerical inputs, with the existing frozen/queued validation rules.
On Cartesian meshes, only faces consumed by an owned active limiter incidence
(an active neighbor or configured mirror) enter characteristic validation.

## Modal conversion and execution

For root matrix `Q` and `s=h/2`, conversion to linear root-modal coefficients is
`a=s Q^T g`; conversion back to physical gradients is `g=Q^{-T} a/s`. The
represented inverse is used, not an assumed transpose. An identity frame
bypasses the transform. Component-subset updates preserve other components;
conversion into coefficients clears higher modes only for the selected
components. Ghost extraction writes only ghost rows after their coefficient
exchange is complete.
Both conversion directions preserve inactive owned and ghost output rows.

Conversion reads reconstruction shape/space metadata only. That metadata may
remain on the host while gradient geometry and input/output fields are on
CUDA; requiring reconstruction payload placement would change the existing
conversion contract without serving a numerical dependency.
The numerical domain identity still includes the activity publication, so
matching row counts alone cannot substitute another solid mask.

Typed geometry dispatch happens before numerical loops and launches. Core
evaluation reads owned input only. Complete the halo before dependent or full
evaluation and complete both split phases before consuming their result.
Queued operations retain geometry, shared tables and operands through actual
completion; releasing the caller's plan does not release in-flight storage.

The Cartesian CUDA implementation accepts general adaptive face counts and
component widths rather than inheriting the stored path's specialized widths.
Limiter scratch belongs to a bounded set of workspace workers, scaled by
component width, not to every mesh cell. Serialize use of a workspace across
streams or join it explicitly. The existing validation/status contract governs
publication of results after a failed limiter operation.

The stored unstructured implementation remains a distinct checked payload.
Its existing capabilities and specialized CUDA paths are preserved; adding a
Cartesian operator does not imply that every backend supports every profile.
