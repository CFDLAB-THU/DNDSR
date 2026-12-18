# Cauchy output contract

Cauchy constructs one `OutputCoordinator` before stepping. It owns the
immutable `OutputPlan`, progress controllers, logger, append cursors and
observer lifetime; the executable retains only timestep selection, retry and
accepted-step control. The plan owns cadence inheritance, deterministic names,
exact physical-time targets and the schemas advertised by manifests. Numerical
operators publish typed progress; they do not open files or select output
cadence.

## Artifact bundle

For prefix `run`, domain `D`, accepted step `S` and exact physical time `T`, the
frontend writes:

```text
run-resolved.json
run-run-manifest.json
run-D<domain>-history.csv
run-D<domain>-history_1.csv ...
run-events-rank<global-rank>.log         # rank 0 and domain progress writers
run-D<domain>-S<step>.vtkhdf
run-D<domain>-T<round-trip-time>.vtkhdf
run-D<domain>-S<step>_bnd.vtkhdf
run-D<domain>-S<step>_<stage>_<iteration>.vtkhdf
run-D0-S<step>_<stage>_<iteration>.h5  # latest iterate by default, single domain
run-S<step>.h5                 # multi-domain simulation archive
run-D0-S<step>.h5              # single-domain archive
run-S<step>-manifest.json
run-summary.json
```

`-final` replaces the step/time token for the final checkpoint and
visualization. Set `output.finalSnapshot=false` to suppress those final field
files while retaining the run summary, logs, and allocation reports. Scheduled
snapshots have independent controls. A snapshot manifest records the accepted step and time plus
checkpoint, volume and boundary paths. The run manifest records the
detailed-history schema, status enumeration and logical component names once,
so CSV rows remain compact numeric data.

The canonical numerical history remains one combined segmented `DNDS::CsvLog`
stream per domain with a typed schema. It contains nonlinear iterations,
stage ends and physical-step rows. Force integrations remain the additional
`force_x`, `force_y`, `force_z` columns on step rows, summed over
`output.forceZones`. Values use `output.historyPrecision` (default 10 digits
after the decimal, as in Euler), independently of the shorter CLI display.
The event log is not a numerical data substitute.

Segments repeat the same header. `stage=-1,iteration=-1` denotes an accepted
step; `iteration=-1` with a nonnegative stage denotes a stage end. Empty cells
mean that a quantity does not apply, never false zero. Console messages and
CSV rows use the same `ProgressOutputController` reports.

`min_<component>` and `max_<component>` cover every logical component of
the owned cell means, including RANS and species. Nonlinear rows use the
state at the residual observation, DITR uses its endpoint, and step rows
use the accepted state. The extrema are reduced over each domain only at
history observation points. The history observer runs after the domain convergence
decision and before the observed state can be updated. The bounds scan waits
on its compute stream and reduces its extrema on the domain communicator.
CUDA copies just the reduced values to the host.
Use `output.historyStateBounds=false` to retain the previous CSV header when
appending to a history produced before these columns were added.

The current force query integrates the last completed RHS wall momentum flux,
including numerical pressure and viscous/RANS traction, in mesh axes with sign
`pressure*n - traction`. It can select individual wall zones, but the frontend
currently writes only their configured aggregate. **Deferred:** add Euler-style
per-BC selection and segmented integration files for force/moment and mass,
energy or species flows. Reuse frozen quadrature outputs and extend reduction
payloads as needed; output writers must not repeat BC/EOS arithmetic. This
extension is annotated at the force API and history emission point.

Each domain's communicator root writes its history and console progress.
In dislocated placement this can be a nonzero world rank, so the output
coordinator explicitly enables its local console sink. World rank zero also
retains its operational logger. No residual gathering or new collective is
needed for printing. Either the step or implicit console interval can enable
the sink; their individual cadences still control which records are printed.
Monitoring must read all numbered CSV segments, not only the initial file.
Iteration `wall` records observation time, not attempt start or flush time.
Captured rows are emitted at each existing quiescent nonlinear boundary even
if internal checkpoints/visualizations are disabled. This local publication
adds no collective; production sink exceptions propagate to the abort handler.

## Boundary visualization

The boundary mesh contains all external patches from the volume mesh, with
periodic seams omitted. Each boundary element takes its ordinary `CellData`
fields directly from its adjacent volume cell. `bnd_zone_id` stores the original
integer zone. The parallel `bnd_zone_ids` and `bnd_zone_names` arrays in
`FieldData` give the zone dictionary. `norm` is the outward normal scaled by
the RHS quadrature measure. The extracted boundary mesh keeps the ownership of
its source boundary records. If those owners differ from the adjacent cell
owners, a cached sparse route moves only the prepared boundary rows before I/O.

When Geom has published nodal wall distances, each boundary face also carries
`wall_distance_cell_center` in solver length units. It is the adjacent volume
element’s scalar nodal wall distances interpolated at its order-one quadrature
point. It precedes any turbulence-model floor or first-layer substitution.
Multiply by the reference length for physical units.

With `output.boundaryFacialFluxes=true`, the observation RHS produces
`flux_<component>_facial` and the three-component `force_tangential`.
Both are negative outward flux densities averaged over the RHS quadrature.
Tangential projection is done before averaging, including on curved faces.
In ACM the pressure field's flux is the continuity flux. An observation with
no compatible completed RHS omits the flux and force fields. Snapshot
manifests identify the boundary file and, when available, the observation
time and flux convention. The writer consumes prepared host fields and
works identically in synchronous and asynchronous modes.

An accepted snapshot uses the last finest spatial RHS of the committed
attempt or an idle recomputation on the current accepted means. An active
trial can supply fluxes to an internal snapshot only. Discard and restart
retire the observation. A subsequent write reservation on the accepted means
also invalidates their association with the previous flux. Output never
evaluates another RHS to recover missing data.

The volume and boundary state keep the saved state time. Boundary VTKHDF
`FieldData` records `flux_evaluation_time`, `flux_trial`, `flux_stage`,
`flux_coupled_stage` and `flux_iteration` when a Domain exports fluxes.
Stage indices are zero-based. An iteration of -1 denotes a rate outside the
nonlinear loop. For example, SSPRK3 saves the state at $t+\Delta t$ with
stage 2 fluxes evaluated at $t+\Delta t/2$. The manifest's
`facialFluxes.observationTime` records this evaluation time.

## Controls

The main controls are:

```text
output.checkpointInterval
output.visualizationInterval            # -1 inherits checkpoint cadence
output.checkpointTimeInterval
output.visualizationTimeInterval        # -1 inherits checkpoint time cadence
output.endpointSnapRelativeTolerance
output.consoleInterval
output.consoleColor                      # auto, always, never
output.consoleBold                       # auto, always, never (independent)
output.eventLog                          # true by default
output.historyInterval
output.historySegmentRows
output.historyPrecision
output.historyStateBounds
output.boundaryFacialFluxes              # false by default
output.implicit.consoleInterval
output.implicit.historyInterval
output.diagnostics.{perRank,level,maxBytes,rotatedFiles}
```

The deprecated `output.interval` spelling is accepted only when the new
checkpoint spelling is absent. `spdlog` provides synchronous rank-zero console
and optional rotating per-rank operational diagnostics. It is not used for
scientific CSV, MPI aggregation, checkpoints or recovery.

By default the same centralized CLI messages also go to a rotating plain-text
`prefix-events-rank<R>.log` for world rank zero and each domain's progress
writer. `output.diagnostics.perRank` additionally enables diagnostic files on
every rank. Both file sinks use timestamped plain text and the configured
diagnostics level/rotation limits; formatting adds ANSI codes only in the
terminal sink. Files flush on ordinary info messages for live monitoring.
No `tee` is required; Slurm stdout capture can remain a separate duplicate.
Messages printed directly by external libraries or early mesh ingress are not
intercepted by this logger.

`--color always --bold always` forces readable styled progress even through a
pipe. `--color never --bold never` disables all terminal styling. Both flags
override their named `output` settings, after ordinary `-k`/`-v` overrides.
Auto styling uses terminal capability detection; numerical files stay plain.

Each physical-step summary includes stage/cap counts, nonlinear/linear update
counts, retries and its own elapsed step time, in addition to total run wall
time. The step timer starts at the first attempt and includes retries and
iteration progress; it excludes timestep selection, subsequent accepted-state
diagnostics and file output. It is the domain-root host elapsed time, not a
new collective maximum or GPU event measurement. Existing CSV `wall` remains
the cumulative elapsed observation time; its schema and append cursor remain
unchanged. The new CLI timer introduces no device fence or timing reduction.

## Temporal statistics

Statistics are off by default. This example records an exponentially weighted
window beginning at physical time 3 with a decay time of 0.5 solver time units.

```json
{
  "output": {
    "statistics": {
      "enabled": true,
      "method": "exponential",
      "timeScale": 0.5,
      "startTime": 3.0,
      "weighting": "favre",
      "volume": true,
      "boundary": true
    }
  }
}
```

Choose a positive finite `timeScale` when using the default exponential method.
Use `"method": "cumulative"` for an ordinary time integral over a statistically
steady interval. That method needs no decay time. Both support an optional
`endTime`. The default window starts at zero and has no end. Steady solves
have no physical sampling clock and reject enabled statistics.

Choose the recorded quantities with `volume` and `boundary`. Both default to
`true`. An enabled recorder requires at least one of them.

| `volume` | `boundary` | Recorded quantities |
|---|---|---|
| true | true | Cell moments, boundary flux moments and boundary parent pressure |
| true | false | Cell moments only |
| false | true | Boundary fluxes, shear and, for compressible flow, wall-energy moments only |

For a surface heating study, set `volume` to `false`. The recorder then skips
volume field evaluation, device-to-host cell transfers and cell moment storage.
Its volume clock stays at zero and the returned cell field list is empty.
Face statistics use ordinary time weighting regardless of the `weighting`
setting. The recorder requests the required fluxes even when
`output.boundaryFacialFluxes` is off. Instantaneous visualization fields
remain available.

The recorder takes one right-endpoint sample per accepted step. It excludes
rejected attempts, nonlinear corrections and intermediate stages. Only the
portion of the physical step inside the window contributes. For covered
duration $h$, exponential weights decay by $a=\exp(-h/\tau)$ and the new
sample contributes $b=1-a$. Cumulative mode uses $a=1$ and $b=h$. For each
weighting family the new mass is $W'=aW+bw$ with $w=1$ for ordinary means
and $w=\rho$ for Favre means. Centered moments update in FP64 and normalize
by actual accumulated weight, including during startup.

* Compressible output includes `mean_rho`, `mean_p`, `favre_u/v/w` (three
  scalar fields), `favre_T`, and the six components `xx, xy, xz, yy, yz, zz`
  of `favre_cov_*` and `rho_favre_cov_*`. The latter are
  $\overline{\rho u_i''u_j''}$ with positive covariance sign. Selecting
  `"weighting": "reynolds"` gives `mean_u/v/w`, `mean_T`, `reynolds_cov_*`
  and $\overline{\rho u_i'u_j'}$ about the ordinary velocity means.
  ACM always reports ordinary velocity, pressure and velocity covariance.
* Each owned boundary face has independent ordinary means. They include
  `mean_flux_<component>_facial`, signed `mean_shear_x/y/z` and
  `mean_shear_magnitude`. Recording both cells and faces also provides
  `mean_parent_p` from the accepted parent cell. Compressible output
  adds `mean_energy_into_wall` and `var_energy_into_wall`. Energy into the wall
  is negative outward numerical energy flux per area. Interpret this as heat
  transfer only at a stationary impermeable wall with no other energy exchange.
* The face sample uses the last finest RHS of the successful attempt. This is
  an approximation for multistage integrators. For example, the last SSPRK3
  evaluation is at the midpoint. Missing flux samples contribute no weight or
  covered time. Exponential decay continues across gaps. Set `boundary` to
  false for cell statistics alone.

By default, accepted-step VTKHDF adds named fields alongside instantaneous
values after the first sample. Set `output.statistics.includeInVisualization`
to `false` to omit these fields and their metadata from both volume and
boundary VTKHDF. This leaves the recorder and checkpoint moments intact.
You can change this setting across restarts without resetting the window.
When included, the boundary file's `statistics_json` field records the
policy, accepted step, volume and boundary coverage, weights and last flux
producer. The trial ID is local to a solver lifetime. In C++,
`Domain::ReadStatistics()` returns a detached frame, or an empty optional
when disabled. An unsampled window has empty field lists. Call
`Domain::ResetStatistics()` collectively between steps to clear the history.

Accepted and exact internal checkpoints carry the completed moments. Resume
requires a matching policy. Changes to `volume` or `boundary` require
`resetOnRestart: true` to start a fresh window when archived moments exist.
Checkpoints written before the `volume` selector assume `volume: true`.
Means-only loads, latest-iterate initial conditions and older checkpoints
without moments also start fresh. Restart and redistribution map rows by
persistent cell ID and faces by parent, zone and center. Both unstructured
and Cartesian tree meshes must remain fixed. Reordering and repartitioning
are supported. Tree adaptation and hole-mask changes invalidate the recording.
Ghost cells never contribute and inactive cell outputs are NaN.

Single-threaded CPU execution updates the recorder on the caller. CPU runs
with host workers or multiple distributed OpenMP threads and all
CUDA engines send a detached sample to one ordered host worker per domain.
Device copies finish before the worker reads them. One pending or running
sample is allowed, so the next capture waits when needed. MPI stays on the
controller. Reads, output and migration drain the recorder before copying.
This worker is independent of the asynchronous file writer.

## Exact-time stepping

Positive time cadences and `time.tEnd` are mandatory endpoints. Event times are
computed from an integer ordinal and interval. With proposed step `dt`, current
time `t`, target `target` and configured relative tolerance `r`, Cauchy snaps
when

```text
target - t <= dt + r*dt.
```

The submitted step uses exactly `target-t`; after acceptance the clock is set
to `target`, rather than incremented. If an unsnapped `t+dt` cannot advance the
floating-point clock, the frontend fails explicitly. Step- and time-based
triggers at the same accepted state are coalesced into one snapshot bundle.

## Requested snapshot locations

Set `output.checkpointSnapshots` and `output.visualizationSnapshots` to
request additional snapshots independently of the periodic schedules. For
example, this saves a checkpoint and visualization after nonlinear update 4
of stage 0 in step 12, and a visualization when step 12 is accepted.

```json
{
  "output": {
    "checkpointSnapshots": [{"step": 12, "stage": 0, "iteration": 4}],
    "visualizationSnapshots": [
      {"step": 12, "stage": 0, "iteration": 4},
      {"step": 12, "stage": -1, "iteration": -1}
    ]
  }
}
```

Steps and completed nonlinear updates are one-based. Implicit stage indices
are zero-based and follow the existing progress and snapshot labels. Set
both `stage` and `iteration` to `-1` to select an accepted
step. Locations that the solve never reaches produce no files. Coincident
requests and periodic triggers at the same boundary use the same output
bundle. Internal requests use the existing quiescent writers and require an
implicit solve. Internal checkpoints require a single domain. The
configured locations are used on restart with the restored step and
nonlinear counters.

## Internal-iteration boundary

Console `res` prints the raw norms used by the selected implicit residual
policy in equation order, grouped by equation block. An ACM SST case shows
`res flow4 [...] kOmega [...]`. Steady-mode progress displays `dt=inf`
because there is no physical-time term. CSV retains the configured numeric
step size. `conv [target_ratio, relative_converged]` prints the
largest ratio to the configured acceptance threshold, including applicable
algebraic constraints, followed by the largest current/reference norm ratio
over the selected equation components. The reference follows the configured
initial or running-maximum policy. A zero residual with zero reference
contributes zero. Color-enabled output shows the convergence pair in orange.

Iteration and stage progress are fully represented in the detailed history and
console. When console reporting is enabled, a scheduled dump emits its
iteration or step row before staging or writing the snapshot. The nonlinear
console index counts completed corrections. With a before-update residual
policy, the norm on that row is the one used to compute the correction.
CSV keeps the residual observation index. A positive
`output.implicit.visualizationInterval` writes the current
trial at a quiescent nonlinear observation boundary. The compute stream packs primary fields directly from the trial. Boundary
fluxes come from the last published finest spatial evaluation; requesting
output does not advance reconstruction. Only packed output fields pass to
the file writer. Each per-domain product has an
`internal-snapshot.v1` manifest whose `restartScope` is `visualization_only`
when no checkpoint is written at that boundary.

A positive `output.implicit.checkpointInterval` schedules nonlinear checkpoints.
The default applies to scheduled, explicitly selected, live and graceful-stop
iteration dumps. A `latest_iterate` archive saves the current cell averages and
persistent cell IDs. A steady solve writes the latest correction at its steady
clock. A transient solve writes the current iterate at the stage time, including
the endpoint after a coupled DITR iteration. On restart this field becomes a new
initial condition at that time. The completed physical-step count is preserved.
The next step starts with fresh time integration, reconstruction, nonlinear
history and output cursors. The ordinary accepted-step checkpoint policy applies
at completed physical steps.

Set `output.implicit.exactCheckpoint` to `true` to resume the interrupted
stage and nonlinear iteration. An `exact_internal` archive stores the accepted
rollback state, trial, active controller and method history. It also retains
the modal and limited-VR publications required by the configured reconstruction.
Warm and final modal coefficients sharing one buffer are stored once.

Active time payload schema 3 reuses the accepted field as the method initial
state unless a Strang source half-step or first-cell wall projection may
have changed it. In those cases all ranks save the actual method initial
field, including ranks with no modeled wall faces. Older files that omitted
this field can only recover the accepted means. BDF2 reuses the saved
accepted history. BDF and DIRK rebuild their equation sources from the method
coefficients and saved fields. DIRK saves earlier stage rates and the current
rate when the terminal observation has published it. DITR retains its intermediate state,
three rates and method parameters. Its next iteration rebuilds the residual
scratch. The reader also accepts schema 2 archives with their full payload.
Exact resume requires matching mathematical method parameters.

`--restart <checkpoint.h5> --restart-mode meansOnly` starts a fresh solve
directly from stored cell means. Internal steady checkpoints supply the active
trial means. A transient `latest_iterate` supplies its stage field and clock.
Accepted-step and exact internal transient checkpoints supply the last
accepted means and clock. The completed step count is preserved. Reconstruction,
time history, nonlinear progress, and output cursors start fresh. Numerical
settings may change, including the VR boundary target and the SA DES branch.
Equation-component meanings, reference units, frame and the persistent-ID mesh
envelope must match; this mode does not convert fields or units.
For a floating ACM pressure gauge, the new requested target is applied if
supplied. With no requested target, the imported field sets the gauge.
The same mode is available as `CheckpointLoadMode::MeansOnly` in C++ and
`CheckpointLoadMode.MeansOnly` in Python.

#### Selecting restart configuration

Configuration selection is separate from the choice to restore exact history
or import means. The managed `restart` section defaults to `fromConfig`: new
resolved input controls take effect, including defaults for fields omitted
from the new input. `fromCheckpoint` selects saved controls, while
`checkConsistency` requires equality after declared defaults and historical
aliases are normalized. Missing optional output flags therefore do not make
an otherwise compatible checkpoint unusable.

Saved configurations are normalized before policy selection. In early archives,
an absent `numerics.riemann.useStencil` means `false`, and an absent
`numerics.positivityReconstruction` means `Segment`. These historical meanings
are restored before filling other defaults; explicit saved values are preserved.
New input still uses today's defaults (`true` and `Euler`, respectively).
An explicit `checkConsistency` compares the selected control even if its feature
is inactive. The default `fromConfig` permits changing these controls when
importing an accepted state; it does not relax exact internal-stage compatibility.

```json
"restart": {
  "defaultPolicy": "fromConfig",
  "policies": {
    "/domains/0/settings/implicit": "fromCheckpoint",
    "/domains/0/settings/implicit/pseudoCFL": "fromConfig",
    "/domains/0/settings/equation/rans": "checkConsistency"
  }
}
```

Overrides use resolved JSON pointers and inherit to descendants; the longest
matching prefix wins. Unknown policy names and pointers that select no control
are errors. These policies cover time/output controls and domain settings.
Mesh input, rank placement, execution backend, output prefix and HTTP endpoint
connection stay with the current input. Restart identity validation still
checks the actual mesh and field layout. Output settings are not physical
operator compatibility requirements.
When continuing the same output prefix, CSV cursors are preserved while future
dump times are recalculated from the selected cadence and current accepted
time. Changing the history segment size must still accommodate the saved CSV
cursor. Arrays are selected as whole setting values, not by element index.

The CLI selects controls before constructing the simulation. Use
`--check-config --restart FILE` to inspect this effective configuration without
mesh construction. C++ frontends selecting checkpoint controls must call
`Simulation::ResolveRestartConfiguration(config, path, comm)` before constructing
`Simulation`; a late `ReadCheckpoint` rejects unselected checkpoint controls.
The default `fromConfig` requires no such selection for an already constructed
simulation. The live-steering whitelist and its safe application boundaries
remain separate from this startup policy.

Exact internal-stage resume continues to require compatible saved operator
buffers, time-method signature and reconstruction. A new-config choice cannot
reinterpret those buffers; use `--restart-mode meansOnly` for an intentional
model or reconstruction change. Dynamic checkpoint state (stage progress,
running residual references, etc.) is distinct from configuration selection.

SSPRK3 has no internal nonlinear boundary. Multidomain simulations allow
per-domain internal visualization but require an accepted step for checkpoints.
Other local or remote domains can be at a different iteration when a domain
callback runs. For [fitted overset restart](../guides/cauchy_multidomain.md#solution-restart-shape)
keep the simulation manifest and its geometry and solution parts together.

[Moving immersed walls](CartesianImmersedWall.md#output-and-restart) require
an accepted step for both checkpoints and visualization. Trial masks and
the candidate tree are provisional. Startup and live steering enforce the
same restriction. Internal history and console diagnostics remain available.

An internal observer is a domain-quiescent callback, not a simulation-wide
barrier. It flushes and broadcasts only that domain's CSV cursor on the domain
communicator. It must not enter simulation-control collectives: dislocated
domains may reach different nonlinear iteration counts. Accepted-step and final
snapshots are coordinated by `OutputCoordinator` after `Simulation::Advance`
and may therefore capture all domain cursors with simulation-wide collectives.

### Graceful stop and live queries

The C++ `RunControl` API exposes `EnqueueStop()`, `CurrentConfiguration()`,
and `CurrentHistory(limit)`. Enqueue coalesces repeated requests and does no
MPI or I/O. The queries return host-side copies and can run on a control
thread. Configuration is the resolved input for the current run. History
retains the newest 256 CSV records written on the current process across its
local domain roots, including the recorded nonlinear, stage-end, and
accepted-step rows. The response identifies the process rank, retained count,
capacity, domain index, and typed column values. The ring starts empty on
restart and grows with new rows. CSV file rotation and checkpoint history
cursors are independent of the ring.

The POSIX CLI blocks SIGUSR1 before MPI starts worker threads and polls for
the signal on the solver thread. Any rank can receive it. A collective vote
turns the request into a checkpoint and clean exit. A transient run writes
an accepted-step checkpoint. A steady run with one domain spanning the
simulation communicator writes an internal checkpoint using the selected scope at the next
coordinated nonlinear boundary. Steady runs with other placements use the
accepted-step boundary. A request already pending between steps checkpoints
the accepted state immediately. The forced checkpoint is independent of
the output cadence and `output.finalSnapshot`. The summary records
`graceful-stop`, the boundary, and the closed checkpoint path.

For a Slurm job launched as a solver step, `#SBATCH --signal=USR1@300`
requests a warning before the time limit. For an interactive request,
`scancel --signal=USR1 <jobid>.<stepid>` targets the step. Confirm signal
forwarding with the launcher and allow time to reach the boundary, drain
queued writes, and close the checkpoint.

A future optional HTTP listener can use the bundled Boost.Asio and Beast
headers from the CLI on rank zero. Its handlers can query the copied
configuration and recent rows or enqueue commands. The listener must not
drive MPI or access live fields. Rank-zero history covers its local domain
roots. Simulation-wide history would require publication from the other
roots through a solver-managed exchange.

For HTTP controls, use a per-run random bearer key read from a private
file. The listener should reject mutations without a valid
`Authorization: Bearer <key>` header and compare the supplied key in
constant time. Bind to loopback by default and reach it through SSH
forwarding. Keep the key out of resolved configuration, checkpoints, URLs,
and event logs. A control request can return a request ID when enqueued.
Its completion should be reported only after the solver applies the
command or finishes the checkpoint.

Checkpoint controller metadata includes exact-time event ordinals, resolved
cadence and typed CSV segment cursors. Continuing with the same output prefix
validates and appends at those cursors without duplicating the initial/accepted
row. Choosing a new prefix starts a new output bundle from the restored
numerical state.

## Asynchronous accepted-step output

`output.asynchronous` defaults to `false`. When enabled, `OutputCoordinator`
uses one file writer for accepted-step and internal nonlinear output. One
batch includes every requested checkpoint and visualization for that emission.
The controller waits for the preceding batch to finish writing its files and
publishing its manifest before starting the next capture.

CPU capture copies mutable fields. CUDA capture prepares volume and boundary
fields and transfers the requested checkpoint, history, and visualization data
to reusable pinned host slots on the domain compute stream. Submission
finishes these transfers before returning. The solver can then overwrite the
source fields, including on an unrelated stream. The writer uses the frozen
host values for HDF5, boundary sampling and file-order redistribution on the
domain I/O communicator. Computation can proceed during the write. The next
dump reuses the same slots after that write completes.

Set `DNDS_CAUCHY_OUTPUT_PROFILE=1` to emit process-local timings in seconds for controller capture, D2H, file writes, queue-full waits and drains. The `bytes` value on `pinned_reserve` is the current total reserved pinned payload in bytes. Its maximum is the controller's pinned high-water mark. The file timers cover HDF5 writes and close. The `write_batch` interval ends after manifest publication. Compare `start_ns` and `end_ns` within one process to check capture/write ordering. The D2H timers include the host wait for the copy. Controller and worker times can overlap.
The `checkpoint_read` phase covers loading and applying a restart after the
simulation has been constructed; it excludes mesh construction and the
pre-setup configuration-selection read.

Set `DNDS_VTKHDF_PROFILE=1` for finer writer-phase wall and process CPU timings:
mesh preparation, shared mesh hashing/writes, field packing, dataset writes,
and close. These local diagnostics add no MPI synchronization. Process CPU
time can include other threads; it is not a device timer or a storage-bandwidth
measurement. Geom writes contiguous, uncompressed VTKHDF datasets by default.
When chunking is requested, each chunk is clamped to the dataset extent
(at least one row for empty chunked datasets). A 65,536-row chunk contains
512 KiB for a scalar double array.

Chunking and gzip are independently configurable for each file type:

| File type | Chunk size | Deflate level | Defaults |
|---|---|---|---|
| Visualization | `output.hdfChunkSize` | `output.hdfDeflateLevel` | 0 / 0 |
| Checkpoint | `output.checkpointHdfChunkSize` | `output.checkpointHdfDeflateLevel` | 0 / 0 |
| Partitioned mesh archive | `defaults.mesh.hdfChunkSize` | `defaults.mesh.hdfDeflateLevel` | 65536 / 5 |

Domain overrides may replace the mesh settings. A zero chunk size means
contiguous storage and requires deflate zero; compression levels 1–9 require
positive chunks. For compatibility, specifying only a positive visualization
deflate level selects 65,536 rows per chunk. An explicit zero chunk size
with a positive deflate level is rejected. Chunked uncompressed storage is also supported. Checkpoint
and mesh Runtime payloads use byte-array datasets, so 65536 stored elements
means 64 KiB there. A checkpoint that embeds a mesh uses the checkpoint
writer's settings for the entire file. Reading automatically recognizes the
saved layout and compression; these controls only affect new writes.

The current backend is parallel HDF5 and **requires MPI_THREAD_MULTIPLE**.
FUNNELED/SERIALIZED configurations reject this option explicitly. Dedicated
congruent control/domain communicators are duplicated once at service setup
and shared by requests, separating I/O collectives from solver collectives.
SerializerH5 file sessions and Geom VTKHDF transactions share a process-local
recursive lock, including builds with HDF5 thread safety disabled. This lock
does not order distributed collectives and does not cover external raw
HDF5/CGNS calls; callers must respect the drain boundary.

Each domain writes a collective volume and boundary file for a visualization. The worker
publishes completion manifests only after every required file has closed
successfully across its ranks/domains. Exceptions from collective file paths
trigger an independent abort, with no collective exception recovery. Final output and shutdown drain the writer before reporting files as complete.



### Sharing the visualization mesh

With `output.visualizationSharedMesh=true` (default), volume and boundary
snapshots keep cell and point fields in each `.vtkhdf` file. Standard relative
HDF5 external links resolve Points, Offsets, Connectivity and Types. Mesh files
named `dnds-vtk-points-*.h5` and `dnds-vtk-topology-*.h5` live next to the
snapshots. Copy these companions when moving a series. New coordinates generate
a new points file while unchanged file-order topology remains shared. A
repartition can change file order and therefore generate new companions.
Set the switch to false when exporting self-contained snapshots.
