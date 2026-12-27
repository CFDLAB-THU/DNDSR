---
name: cauchy-domain-operator
description: Write or review DNDSR Cauchy domain operators and the CFV or Geom routines they use. Apply to numerical updates, setup, observers, motion and migration that must coordinate nonblocking work across multiple domains, including FG/BG and disjoint rank groups.
---

# Write a domain operator for Cauchy

**Keep each domain operation rank-local. Submit all independent domains before the first cross-rank wait.** Trace the actual production caller through setup, repeated use and rebuild. A synchronous helper with a single-mesh API can serialize the ranks even when called from a controller.

Start with [Cauchy execution](../../../docs/architecture/CauchyIteration.md). Identify the input epoch, independent producers, first consumer of each remote result, and the owner retaining each buffer until that consumer finishes. Put these responsibilities in the API comments.

## Decide where the operation belongs

| Layer | Local operation | Responsible controller |
|---|---|---|
| Cauchy | Compute a stage contribution, packet, status or partial norm. Apply an already agreed decision. | Use the existing stage, spatial, nonlinear, linear or observation controller. Keep the same orchestration for CPU, CUDA and Python entry points. |
| CFV | Assemble a cell or face operator from available geometry, describe imports, fill local rows or apply a numerical kernel. | Expose a batch preparation entry across mesh kinds. Supply compiled routes and local results to the Cauchy controller for repeated execution. |
| Geom | Enumerate local entities, requests or replies. Consume a completed round into candidate mesh state. | Put distributed protocols in typed Geom providers. The Cauchy controller supplies all slots and drives the batch. Preserve the standalone API as a one-slot adapter. |

## Enforce the boundary

1. Mark local entry points with [`DNDS_LOCAL_OPERATOR`](../../../src/DNDS/Core/CommunicationAnnotations.hpp). The contract includes constructors, nested helpers, deferred work, destruction and error paths. A local method returns values, buffers or unsubmitted descriptions. Leave MPI, NCCL, binding, transfer initiation, progress, global validation and waiting for remote results to the controller. Returning a future after starting communication in a domain still violates this rule.
2. Use references for required synchronous borrows and `OptionalRef<T>` for optional ones. Use `std::optional<T>` for a value that may be absent. Retain backing arrays, mesh access scopes, leases, epochs and request state through asynchronous consumption. Avoid capturing stack references in queued work.
3. Use the supplied control communicator and canonical domain/stage slots. A nonmember has no local domain. A member with zero owned rows still participates and may serve peers. A control-only rank follows common decisions without entering an unrelated payload communicator. Translate mesh peer numbers through the published membership, including permuted groups.
4. Across **all** ready slots, prepare locally, agree on required admission, post, perform independent local work if useful, then join at the first dependency. A single packed control reduction may block at a common decision. A per-domain start followed immediately by a wait serializes ranks even with a nonblocking API. Check consecutive calls such as Cartesian then unstructured as well as loops.
5. Handle errors at the same phase boundary on all affected ranks. `MPI::LocalStage` includes an agreement. Wrap a complete local traversal once at controller level. Drain outstanding work on rejection, retain the old epoch until successful publication, and test retry.

Serial CPU visits and host observations of independent local work are allowed. Trace what a fence actually waits for. In particular, a local stream prefix can depend on an earlier remote transfer. An engine-wide drain can wait on unrelated domains.

## Cauchy numerical updates

Borrow the simulation's [RankExecution](../../../src/Cauchy/Core/RankExecution.hpp). Use [Runtime::LocalCompute](../../../src/DNDS/Runtime/Execution/LocalCompute.hpp) for local queued kernels. The controller owns compute-to-communication dependencies, provider selection, completion and shutdown. Preserve each domain's own fields, routes and time/stage identity.

- For a new scalar decision follow [MeasureExplicit and ApplyExplicit](../../../src/Cauchy/Core/Domain_ExplicitStage.cpp) and [StageCoordinator](../../../src/Cauchy/Core/StageCoordinator.cpp). Produce each local statistic first. Combine all like operations, then apply the decisions. Preserve separate domain results unless the physical decision really is shared.
- For residual sums follow [SpatialBatch::Combine](../../../src/Cauchy/Discretization/SpatialBatch.cpp) and [PackedSums](../../../src/Cauchy/Core/PackedSums.hpp). Use identity values plus presence counts. Never conflate an absent slot with a zero norm. Every control rank enters `PackedSums::CombineBatch`. A CPU control-only rank supplies an empty list and a CUDA control-only rank passes a null table.
- For implicit corrections follow [LinearBatch](../../../src/Cauchy/Implicit/LinearBatch.hpp). Keep one solver and exchange schedule per level for every rank placement. Compare new scheduling controls in [ImplicitScheduleMismatch](../../../src/Cauchy/Config/SimulationConfig.cpp), including inherited coarse controls. Keep independent matrices and convergence slots in `perDomain`. Test that a mismatched schedule fails before placement and that a converged slot can remain held.
- For halos or donor data, compile stable schedules during setup. [SpatialPreparation](../../../src/Cauchy/Discretization/FiniteVolume_WorkspaceFactory.cpp) submits grouped field descriptions to `Runtime::FixedBindingBatch::Prepare`. At runtime submit all ready producers, post their exchanges together, then consume the correct epoch. Refresh numerical values every required iteration. Keep packet producers and consumers alive through completion. Respect backend stream ordering and the configured preflight policy.

## CFV preparation

Follow [FiniteVolumePreparation::BuildImpl](../../../src/Cauchy/Discretization/FiniteVolume.cpp) through [BuildMixed](../../../src/CFV/Prepare/FiniteVolumePlan.cpp) and [BuildOperators](../../../src/CFV/Prepare/FiniteVolumePlan_Reconstruction.cpp). Register independent FG and BG work together. Keep mesh-specific arithmetic and data layouts inside each provider. Only put a phase boundary where a later operation needs the returned data.

[InverseSummaries::Round](../../../src/CFV/Detail/InverseSummaries.hpp) demonstrates a packed diagnostic. The batch owns stable buffers. The round posts sum and maximum together, waits for both, then selects the minimum reported cell ID among ties using the global maximum. The unstructured plan reports original IDs. The Cartesian plan reports the current numerical global row, which can change after migration. Do not resize, move, read or recycle an in-place reduction buffer while its request is outstanding. Destructor cleanup is a safety net. A temporary round destroyed inside the member loop would impose a wait there.

## Geom setup and migration

Read [mesh connectivity](../../../docs/architecture/MeshConnectivity.md) before changing ownership or ghost closure. Keep persistent IDs separate from local row numbers. When migrating, reuse existing transition routes via [PreparedGeometryRedistribution::PrepareBatch](../../../src/Cauchy/Geometry/GeometryRedistribution.cpp) and `PrepareParentRows`. For unknown source owners, [BuildIdRows](../../../src/Geom/Setup/IdRowBatch.hpp) resolves IDs through a distributed directory. Direct sparse requests need a known destination peer.

For an independent recut see [MixedMeshTransition](../../../src/Geom/Cartesian/CartesianRecut.cpp). For fitted placement see [UnifiedMigration](../../../src/Geom/TreeOverset/NativeMigration.cpp). Keep posted tree transfers alive across native work, including the failure path. Exercise the [MPI ordering and retry probe](../../../test/cpp/Cauchy/CartesianTreeMigrationCases.cpp) and update the required call sequences in [check_host.py](../../../scripts/diagnostics/runtime_check/check_host.py) when changing a provider. Confirm each branch and virtual override manually.

For a fixed sequence use [MeshGroup](../../../src/Geom/Setup/MeshGroup.hpp) and [MeshPhase](../../../src/Geom/Setup/MeshPhases.hpp). For example, with a lane that prepares remote keys, answers incoming queries and consumes replies, the controller can use this typed sequence.

```cpp
namespace Setup = DNDS::Geom::Setup;
template <class Lane>
void ResolveQueries(Setup::MeshGroup<Lane> &batch)
{
    using Exchange = Setup::MeshRecords<Lane>;
    using Ask = Setup::MeshPhase<&Lane::PrepareKeys, Exchange>;
    using Reply = Setup::MeshPhase<&Lane::Answer, Exchange, &Lane::Consume>;
    Setup::RunMeshPhases<Ask, Reply>(batch);
}
```

Include [MeshRecords.hpp](../../../src/Geom/Setup/MeshRecords.hpp). With the default record, each lane derives from `MeshMember`, supplies `Describe()`, and owns `std::vector<MeshRecord> outgoing, received`. In `Answer`, the received peer is the sender in mesh rank order. Form the replies and clear consumed records before the next receive appends to the vector. Clear reused state on an empty round too. For ordinary row pulls reuse [RunMeshPulls](../../../src/Geom/Setup/MeshPulls.hpp).

The generic driver invokes local methods across members, then `Provider::Submit(batch)` once, then the pending round's `Wait()`. A provider can combine records or start independent requests. Its submission must actually initiate the payload. For a data-dependent march, repeat the typed round at the controller with a common continuation decision. A rank with an empty frontier may receive the next request. See [BuildWallRayBatch](../../../src/Cauchy/Boundary/WallRaySearch.cpp). A loop over callbacks such as `PrepareGroups` provides ordered invocation and failure handling only. Calling a blocking single-mesh routine in each callback still serializes work.

## Verify a change

1. Run the [Clang communication and pointer checks](../../../scripts/diagnostics/runtime_check/README.md) against the active build. Include translation units defining the caller, callbacks and provider. Check matched roots and unknown edges. Use `--forbid-loop-waits` for exact driver names with a known domain axis, `--loop-owner` for discovery and `--phase-owner` for consecutive sibling calls. Extend the host check for a new enforced boundary. A clean selected scan cannot establish order through opaque calls or missing definitions.
2. Add an MPI ordering probe on the production path. Give two ranks membership in both domains with complementary work, then test disjoint or overlapping groups, empty owners and reversed rank order as applicable. Check every independent post occurs before the first dependent wait, or verify one combined operation. Include a rejected batch and a successful retry. See [mixed FV admission](../../../test/cpp/Cauchy/test_Multidomain.cpp) and [wall routes](../../../test/cpp/Cauchy/test_WallDistanceSamples.cpp).
3. Compare numerical results with the standalone or previous path. Exercise the changed backend and update or migration path. Report ordering evidence separately from timing. Name any external provider that still waits, its scope and the dependency that requires it. A third-party setup or file operation must stay explicit at the outer boundary. Do not reuse a synchronous setup exception inside a repeated update.
