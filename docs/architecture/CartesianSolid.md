# Static Cartesian solid masks and physical wall faces

`Geom/Cartesian/CartesianSolid.hpp` prepares a detached `CartesianSolidMask`
from a `CartesianCellSpace`. It requires no foreground mesh, overset manager,
donor domain or numerical orchestrator. Preparation is a matching collective
on the tree's communication context; classification callbacks are local.

## Bodies and certificates

`SolidBodyCertificate` contains a nonnegative body ID, positive physical BC
zone, version, conservative support box, exact control definition and local
classification/validation callbacks. `SolidBodyCertificate::Analytic` captures
an immutable [analytical region](AnalyticSizing.md). General providers must
prepare complete support for owned whole-cell queries and the configured
fluid probes before preparation. They may retain distributed surface snapshots
behind their callbacks, but missing local facets cannot mean exterior.

The small body catalog is replicated metadata. IDs, zones, versions, support
bounds, definitions, guard settings and probes are agreed collectively. Catalog
order does not matter. Analytical definitions include every represented frame
and shape parameter; two shapes with equal support bounds remain distinct.
A general provider's definition/version must identify its mathematical body,
not its rank-local storage layout. The service does not infer callback semantics
from a function pointer or serialize a complete global wall surface.

For each owned leaf, `RootQueryGeometry` provides a conservative world AABB.
Only a whole-box `Inside` certificate creates a hole. `Uncertain` leaves remain
active in the forcing band. Uncovered leaves stay active fluid. Any Inside
certificate takes precedence over Uncertain; the smallest body ID wins within
each class. This gives deterministic BC/body ownership for overlapping bodies.
It is conservative when a union covers a cell that no single body certifies.

`SolidCellRecord` stores body ID, BC zone and `Fluid`, `ForcingBand` or `Hole`.
Its geometric `Chi()` is one only for an active forcing-band cell and zero for
holes and ordinary fluid. Physical forcing strength and thermal treatment belong
to the numerical source operator. `CellActivity` retains the material cell
indices; neither classification nor this publication reorders the tree.

## Guarding publication

Before publishing activity or preparing wall faces, the service verifies
certificate support consistency, required fluid probes, and configured maximum
hole/minimum active volume fractions. Fluid probes must lie within the root,
be certified outside every selected body, and belong to no proposed hole.
Every callback rank must have prepared these small probe queries as well as
its owned cell queries. A crossing or ambiguous probe is rejected explicitly.

The reduction uses exact integer dyadic volume units, not adaptive leaf counts.
The complete root has `2^(dimension*height)` units; a level-L leaf contributes
`2^(dimension*(height-L))`. Counts and units reduce as fixed-size scalar arrays.
Thresholds are compared in integer units after exact binary scaling, avoiding
partition-dependent summed floating volume at the guard boundary. Reported
physical volumes use the Cartesian numerical measure convention, root side to
the dimension times the normalized fraction; unrepresentable root measure is
rejected. Active volume includes the approximate forcing band.

Limits default to admitting any hole fraction and zero minimum active fraction;
the caller can impose tighter case-specific bounds. Large legitimate bodies
and bodies reaching the root boundary are not rejected by an implicit exterior
assumption. A failed guard stops preparation with a diagnostic; the successful
publication exposes volume units and body/zone records. No flood-fill truncation or arbitrary reactivation hides a failed
check. Previously returned immutable masks remain usable.

## Shared face projection and lifetime

Body/zone records use a typed Runtime element schema and the ordinary
EntityField owned-to-ghost transfer. The existing `TreeOverset::ActiveCellFaces`
topology projector then exchanges the activity mask and traverses faces once.
Its optional `InactiveBoundaryPolicy` defaults to the historical overset rule.
The solid service selects `PhysicalSolid`, supplying a local callback over
prepared neighbor records. The policy kind/identity are agreed collectively.

Active-to-hole faces retain their orientation and parent incidence but become
physical walls for the inactive neighbor's deterministic body. Uniform-BC
analytical bodies use the stored cell/default zone. A body with multiple BC
patches supplies `faceZone` and `faceZoneDefinition`: the local prepared resolver
receives the selected body ID, conservative physical face bounds and exact
represented face center, and selects a positive zone on every active-hole face.
Its presence and control definition are agreed collectively. The resolver must
implement its declared proximity/witness rule and deterministic tie handling;
a default zone cannot silently stand in for mixed BC patches. Query support is
prepared before this call, and no per-face communication occurs. They have
no ordinary numerical neighbor and produce no interpolation receiver. Root
physical boundaries retain their original zones. Keeping the projector in its
current TreeOverset namespace is reuse of geometry topology machinery; it does
not introduce an overset-domain requirement or a second face walk.

The publication retains its Cartesian geometry/order, source validations,
activity, typed records and active-face projection. `ValidateFor` rejects other
geometry or cell order. Read leases retain local records through use. Storage
is proportional to owned/ghost cells and local incidences plus small catalog
and rank metadata; no global cell buffer is gathered on every rank.

`CartesianSolidMask`, `CellActivity` and `ActiveCellFaces` support explicit
`Placed(device, context)` followed by `AcquireRead(context)`. Placement copies
only compact metadata through Runtime Arrays and preserves logical publication
identity, cell order and mask generation. It neither places the Cartesian mesh
again nor runs classification. Same-device placement shares storage. CPU
`CellActivity::Flags()` remains available for setup; a device placement requires
its read view and does not perform an implicit copy back.

`CartesianSolidMaskView` contains local/ghost typed records, owned activity and
the active-face projection. Its `Record`, `IsActive` and `Chi` accessors, and
the face incidence accessors, run on CPU or CUDA. Holes have `chi=0`; only the
forcing band has `chi=1`. Device descriptors contain no callbacks or geometry
search machinery. Host acquisition still runs retained source validators,
which must be local readiness/version checks without MPI or geometric search;
their cost is proportional to the bounded body catalog. An already acquired
view retains its immutable data if a later source validation fails.

Reads pin numbering and Runtime buffers through the acquisition stream or an
explicit joined `Complete(completion)`. Completion seals further view access;
`Wait()` and destruction keep metadata alive until completion. A retained read
survives release of the public owner. `HostView()` rejects device placement,
and acquisition rejects a mismatched context. Geometry/order mismatch and stale
source validation remain host entry checks, never per-cell device operations.
The maintained `CartesianSolidPlacement` CPU/CUDA tests cover fluid, band and
hole records, physical-solid BC faces, empty ranks, identity preservation,
failed setup/retry, stale source entry and retained completion lifetimes.

This interface covers host preparation and analytical sources. A bare-CGNS
closed-surface certificate provider, its distributed support preparation,
its patch-aware face resolver and forcing-band patch association, per-body
unresolved-feature diagnostics require separate facilities. Metadata placement
does not establish numerical wall-operator parity. The mask does not yet
provide solver forcing, cut-cell geometry, interpolation BCs or moving-body
state initialization.
