# Static Cartesian solid replay and active components

`Geom::Cartesian::CartesianSolidSnapshot<dim>` captures the geometry state
needed to restart or redistribute a static staircase solid mask without its
original analytic or CGNS classifier. It is separate from the native tree
archive: the existing `CartesianTreeMesh` v2 layout and v1 reader compatibility
are unchanged.

## Captured geometry and publication

Call `Capture(space, mask, balance)` on the geometry controller. Capture checks
the source mask, host placement and declared tree balance, and retains:

| Owned array | Meaning |
| --- | --- |
| `Keys()` | uint32 anchors and level, in the current owned row order; may share the immutable tree allocation |
| `Records()` | Typed `SolidCellRecord`: body ID, default zone and Fluid/ForcingBand/Hole kind |
| `FaceZones()` | Variable row of physical active-hole patch records `(boxSide, subface, zone)` |
| Internal binary holes | Derived from the captured record kind for native tree output |

The small metadata records root frame/side, logical height, periodic axes, root
boundary zones, tree construction ordering/generation/balance and solid
generation. Face routes use geometric side and dyadic subface, never rank-local
face IDs. They preserve variable patch labels and either-parent or periodic-seam
boundaries. Label resolution has already used the inactive body's material
geometry; replay never invokes a body callback again.

`Replay(space)` validates physical metadata and exact owned keys, then calls the
same record halo and `ActiveCellFaces` publication path as initial solid setup.
Every physical active-hole route must occur exactly once, with a positive zone;
missing, duplicate and unused routes are rejected. Fluid records require the
unset body and zone zero; other admitted kinds require a nonnegative body and a
positive default zone. Invalid enum values are rejected before use. Ghost
records and active faces are rebuilt from authoritative owned rows.

Physical identity is independent of tree construction generation and SFC choice.
The caller must explicitly align rows before replaying a pure order/ownership
change. `Routed(route, target)` transfers keys, records, ragged zones and binary
holes through typed Runtime payload plans, checks the exact target keys and
physical metadata, and updates tree construction metadata while preserving
solid generation. Missing/duplicated transfers cannot match a valid complete
target tree. There is no implicit AMR projection or geometric reclassification.
An unchanged repartition with no returned route can reuse the existing snapshot.

All preparation is detached. A failed validation, transfer or replay does not
replace the caller's existing mesh or mask publication. Setup is collective on
the admitted domain context, including ranks with zero owned cells. The returned
mask has fresh immutable publication identities and ordinary host/device
placement support. Snapshot reads and migration are CPU setup operations.

## Serialization and asynchronous output

`WriteArchive(ioContext, serializer, name)` writes solid snapshot schema v1.
Runtime Array serialization uses explicit member schemas for `SolidCellRecord`
and `SolidFaceZoneRecord`; it does not store native struct padding or depend on
host byte order. Keys and face-zone rows are separate typed datasets. The
per-rank serializer requires matching rank files/partitions; collective HDF5 can
read a different owned partition using the same row selection for all arrays.

`WriteTreeArchive(ioContext, serializer, name)` emits the native tree v2 layout
from captured keys/holes and metadata. The live tree writer and snapshot writer
share metadata encoding and the captured-row writer. The live writer still does
its normal controller-time balance validation. The snapshot writer performs no
topology, balance discovery, halo, CGNS search or source-mask validation.

Both snapshot writes require an explicit I/O context congruent with the captured
row distribution. `MPI_Comm_compare` is a local congruence check; all archive
agreement and I/O use the supplied context, never the original mesh communicator.
This supports an existing background writer without adding a second output
schedule. The snapshot owns the arrays and retains its context through writing;
the caller owns serializer/thread lifetime and the ordinary MPI thread contract.

Read the native tree with its existing archive reader, decode the solid snapshot
with `ReadArchive`, select identical row partitions, and call `Replay` against the
resulting cell space. Decoding validates typed rows and metadata; complete
physical-route validation occurs at replay against the authoritative tree.
No exact smooth-body surface or general wall-distance provider is reconstructed
from these staircase records.

## Connected active regions

`FindActiveComponents(space, mask, ownedAnchors, maximumRounds)` is a Geom-only,
collective host setup helper. It computes face connectivity of active material
cells. Forcing-band cells are active; holes are absent. Periodic neighbors are
ordinary graph edges, including self and repeated incidences. Optional binary
owned anchor flags are OR-reduced within each connected component; hole flags
are ignored. Geom does not assign pressure or boundary-condition meaning to an
anchor.

Owned union-find with path compression and union by rank first collapses local
components. A single ordinary cell halo exchanges component IDs. Remote IDs are
deduplicated into a temporary component EntitySpace; subsequent ordinary halos
exchange only minimum component labels and anchor bits on this collapsed graph.
Each round applies minimum and OR, then performs scalar convergence agreement.

Let `C` be the sum of owned local-component counts. After `r` rounds, labels and
anchor bits have propagated at least `r` graph edges. Every connected component
has diameter at most `C-1`; one final unchanged round therefore proves completion
within `C` rounds. A caller's smaller nonzero cap can reject collectively. No
partially converged count is published. The globally minimal initial label in
each component identifies its sole counting row. An entirely inactive domain
returns zero counts and zero rounds.

The summary contains global connected/anchored-component counts,
`globalLocalComponents`, rounds, and local component, boundary-incidence and
unique remote-component counts. Boundary incidences count raw active cross-rank
incidences before edge deduplication. No per-cell component label cache survives
the call. A numerical consumer decides which component configurations it can
support; this geometry helper does not silently select a pressure gauge.

## Cost and storage

For rank `p`, let `N_p` be owned cells, `E_p` their face incidences, `C_p` local
components, `H_p` requested/served cell-halo rows, `K_p` requested/served collapsed
component rows, and `B_p` unique component edges to remote components. Storage is
`O(N_p + E_p + H_p + C_p + K_p + P)`, never a rank-local global-cell array.
Initial union-find costs `O((N_p + E_p) alpha(N_p))`; sorting remote IDs/edges costs
`O(E_p log E_p)` in the worst case. Each propagation round costs
`O(B_p + K_p)` local work/payload plus scalar collective agreement and the ordinary
halo protocol. The round bound is explicit, **not** asserted constant from mesh
regularity alone. The user cap makes an unacceptable setup diameter fail clearly.

Solid capture/replay stores local keys/records and bounded-per-cell face routes,
with ordinary record/activity halos and small metadata agreements. Unique-key
validation currently uses an ordered local set, so it costs `O(N_p log N_p)`;
face-route validation is linear because 2:1 faces have bounded side/subface
choices. Archive writes reuse already validated immutable rows, without repeating
the key scan. Migration sends typed owned rows on the supplied route. None of
these facilities adds per-cell numerical metric, basis, matrix or template-ID
storage.
