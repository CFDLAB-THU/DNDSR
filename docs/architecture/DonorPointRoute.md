# Distributed donor points for surface and volume interfaces

`Geom::DistributedDonorPointRoute` is the geometry/ownership seam consumed by
`CFV::DistributedInterfaceSamplingPlan`. A route describes one donor domain
and one immutable geometry, time and sampling layout. It contains no solution
values and performs no reconstruction. TreeOverset volume matching does not
need a fabricated `BoundaryPatch`.

Each receiver match records its query ID, actual coupling-rank donor owner,
owned cell row, persistent cell ID, receiver world point and donor physical
reference point. The donor point is not an element parameter coordinate.
Surface matches retain projection semantics; volume matches require the
producer's active-cell containment certificate and explicit coordinate error.
The route checks metadata/ownership, not geometry of an arbitrary supplied match.

## Preparation and lifetime

`Prepare` takes the coupling context, optional local donor `EntitySpace`,
matches in receiver order, retained geometry publication, local validation
callback, owned-cell ID lookup and `DonorRouteIdentity{domain,epoch,time,layout}`.
All coupling ranks enter matching phases, including query-only nonmembers and
empty donor owners. Callbacks must not communicate or mutate publications.
The producer must select the agreed logical donor domain and translate source
owners into coupling ranks.

Preparation rejects incomplete supplied matches, invalid ranks/rows/IDs, duplicate local
query IDs, nonfinite points and invalid error descriptors. A Runtime sparse
exchange sends selected rows, IDs and reference points to actual owners. Each
destination verifies ownership and persistent ID before publishing pinned
donor-query arrays and a reversed return route. No global entity data is
gathered. Storage scales with local receiver queries, locally served queries
and rank metadata. Query uniqueness uses a local sorted set.
The producer must separately account for every required receiver in its face
layout. Omission of a receiver cannot be discovered from the remaining matches.

`Validate` checks the retained source and donor descriptor. `ValidateFor`
also requires the exact source publication and domain/epoch/time/layout key.
A matching row count or reused numerical epoch is insufficient. The context
getter lets callers enter collective preflight before geometry validation can
fail on one rank. Changing time or layout requires another immutable route.

## Surface compatibility

`FromSurface` adapts `DistributedInterfacePointMap`. The latter now retains
the original receiver query as `geometry.queryPoint`, as well as projected
world and donor reference points. It transfers the actual cell's persistent
ID separately from the original boundary element ID. Geometry owners and
actual cell owners may differ.

The adapter preserves projection/pose semantics and retains the old map for
validation. It does not reinterpret an offset surface query as volume
containment. Its coordinate-error descriptor is absent rather than declaring
an unproved zero projection error. Existing CFV surface constructors, including
optional donors on reversed/noncontiguous subcommunicators, remain available.

## CFV consumption

Sampling constructors accept a common route alongside metrics and optional
variational reconstruction. They verify exact donor entity order and
participation, then reuse the prepared donor arrays/return route. Constant,
physical-gradient and variational inputs remain distinct schemas. Repeated
nonlinear evaluation changes field values, not geometry routes.

`GeometryIdentity` and `ValidateGeometryFor` expose time/layout checking to the
controller. Query positions use the donor's retained physical reference frame,
matching its metric centers and reconstruction. Equation/component-frame
rotation, geometric conservation, stencil conditioning and conservative flux
coupling remain numerical responsibilities. A coordinate-error bound does not
prove the CFD interpolation error.

Volume routes require CPU operation; device placement is rejected. The existing
surface path retains its previous placement behavior. No device overset is added.

Tests verify interior volume sampling without a surface patch, reference/world
frame separation, repeated returns, persistent IDs, required coordinate errors,
time/layout/publication rejection and immutable buffers. Existing surface,
reversed subgroup, query-only rank and Cauchy interface-iteration tests exercise
compatibility. Complete active facial receiver construction and the TreeOverset
volume locator remain separate consumers; this class alone is not an assembler.
