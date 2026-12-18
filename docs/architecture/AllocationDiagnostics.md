# Runtime allocation diagnostics

The Cauchy frontend enables tracking before mesh construction by default.
Reports share a `memory/` subdirectory next to the other output files.
For example, the output prefix `out/run` writes `out/memory/run-memory-R0-final.txt`.
With the default `output.diagnostics.allocationWarmupSteps=-5`, the fifth
completed nonlinear update writes `memory/prefix-memory-R<rank>-S<step>_<stage>_<iteration>.txt`.
The count starts with the current run and carries across stages and steps.
On ranks with multiple local domains, the first domain that reaches the count triggers the report.
Use `-N` to select a different update count, including `-1` for the first update.
This captures lazy reconstruction and linear-solver workspaces during long steady solves.
Explicit stepping writes the working-set report at the first accepted step.
Zero selects output initialization and positive values select an accepted step,
using `memory/prefix-memory-R<rank>-S<step>.txt`. Final output also writes
`memory/prefix-memory-R<rank>-final.txt`. Set `output.diagnostics.allocations=false`
to disable these files. Automatic reports use existing host output boundaries without a
new collective. These are process-local totals, so colocated domains share the
same accounting. Injected meshes allocated before enabling tracking are not
retroactively discovered; enable tracking before constructing them.

To capture the live working set, select **Memory** in the hub's **On-Demand
Snapshot** controls and choose **Iteration End** or **Step End**. Clear the two
field-output checkboxes for a memory-only request. The equivalent authenticated
solver request is `POST /api/v1/snapshot` with
`{"memory":true,"applyAt":"iteration"}`. Each rank writes its own report with
the boundary token and a `-live<request-id>.txt` suffix. Tracking must be
enabled at startup. A live request leaves the automatic report schedule intact.

For polynomial reconstruction, `Cauchy/reconstruction/warm` holds the
iterative coefficient guess and `Cauchy/reconstruction/workspace` holds
the sweep temporary and prepared boundary values. A separate observation
workspace can have the same labels. `<domain>/reconstructionBackup`
preserves the accepted coefficient guess while a trial step is in progress.

With native AmgX storage, `Cauchy/linear/offDiagonal/values` and
`Cauchy/linear/nativeAmgxValues` label the same finest-level allocation.
It contains off-diagonal blocks followed by diagonal blocks. AmgX borrows
those values. Automatic, final, and on-demand reports append an
`AmgX memory accounting:` JSON record when the rank has a live AmgX provider.
There is one allocator report per rank, with a separate entry for each live
hierarchy. The record lists owned and borrowed numeric capacities, pattern,
inverse, transfer, and workspace capacities by level. Borrowed values are
already counted in the Runtime allocation registry. The hierarchy capacities
and the allocator counters are overlapping views of provider memory.

With Runtime allocation diagnostics enabled, Cauchy defaults
`AMGX_TRACK_ALLOCATIONS` to `1` before the first AmgX resource. An explicit
`AMGX_TRACK_ALLOCATIONS=0` leaves the allocator request counts unavailable.
The report separates live allocation requests from unused capacity in AmgX's
device and pinned host pools. Device-pool used bytes overlap live requests and
include allocator padding. CUDA's default pool counters are process-wide.
`DNDS_AMGX_FLOW_DIAGNOSTICS=1` still enables a separate log of provider setup,
refresh, and apply. Snapshot queries add no device synchronization.

Enable `Runtime::AllocationDiagnostics::Enable()` before solver setup. The
process-local registry observes subsequent Buffer allocations/imports; it does
not discover earlier allocations retrospectively. Disabling it clears records,
not storage. Neither enabling nor taking a snapshot calls MPI or synchronizes
CUDA. Allocation and final-release hooks are outside numerical element access.

```cpp
Runtime::AllocationDiagnostics::Enable();
Runtime::Array<real> state(Runtime::RowLayout::Dense(nOwned, 5));
state.SetName("D0/U/owned", DNDS_ALLOCATION_SITE());
// After warm-up and at a controller observation boundary:
Runtime::AllocationDiagnostics::Snapshot().Dump(std::cout);
```

`Array::Name` is an optional logical-storage label shared by aliases, including
Python aliases. Naming does not change values, shape or generations. Diagnostic
records keep all observed names for an allocation identity and count its
capacity once. Put `DNDS_ALLOCATION_SITE()` at the caller to capture its file,
function and line. The first use of each site registers immutable host strings
under the registry lock, even with tracking disabled. The registry retains
them through static teardown. Subsequent calls reuse the site by const
reference. An explicit `AllocationSite` owns its input strings and treats
null inputs as empty. The first nonempty site identifies the allocation.
Rebuild host callers together after this change to the naming ABI.

Explicit `Array::To`
and `Clone` preserve a nonempty source label on the new allocation. Callers
can then assign a new role; recorded aliases still count the capacity once.
Other builders must name their newly allocated arrays explicitly.

For a provenance audit, set `DNDS_RUNTIME_ALLOCATION_STACKS=1` before enabling
tracking, or call `AllocationDiagnostics::CaptureStacks(true)`. Each subsequent
allocation records its creation stack, including unnamed allocations. Dumps
emit `allocation_stack identity=...` blocks and the process ID on Unix hosts.
Stack capture is off by default and incurs symbolization/setup overhead: do
not use a stack-enabled run as a performance measurement. It changes no kernel
arithmetic or allocation capacity. Creation paths identify where storage was
produced; they are not a complete enumeration of current sharing handles.
Use them together with the owning module's retained fields/read scopes to
attribute live allocations. Disabling tracking clears stacks and resets capture.

This registry does not call NVML, inspect other PIDs, or query whole-device
usage. Its records are created only by this process's Runtime Buffer lifecycle
hooks. A separate `nvidia-smi` reading can include other processes; a Runtime
report cannot, even when its arrays have no diagnostic name.

Records do not retain allocations. The activity callback captures only a weak
BufferState reference and reports current readers/writers and queued uses at
snapshot time. A submitted operation or a read scope can retain an allocation;
the diagnostics cannot. Snapshots are observations, not consistent distributed
checkpoints or access permissions. Labels and activity never authorize use.

Reported bytes are **declared addressable allocation capacities**, including
Array layout padding, not RSS or allocator pool reservation. CUDA alignment
over-allocation, provider-private AMG/NCCL storage, allocator caches and physical
page residency may add memory outside these capacities. An ordered release can
drop logical ownership before the device executes its queued free; this snapshot
does not instrument cudaFreeAsync completion or claim those bytes have already
returned to the pool. Pending read/write counts cover retained Runtime uses.
The solver-level warm-up report labels provider-private memory as unknown.
Array totals are never a substitute for independent device-memory measurements.

For AmgX, set `DNDS_AMGX_FLOW_DIAGNOSTICS=1` to log the separate per-level
matrix, pattern, inverse, transfer and workspace counts at provider setup and
apply. Set `AMGX_TRACK_ALLOCATIONS=1` before resource creation to also obtain
allocator live and peak requested bytes. The allocator and per-level readings
overlap. A borrowed level-zero matrix is counted under its DNDS Array name,
and pool reservation is an independent capacity measure. These readings belong
beside the Runtime snapshot when comparing total memory.

Python exposes `Runtime.enable_allocation_diagnostics()`,
`Runtime.allocation_snapshot()` and `array.name`. Snapshots expose allocation
identity, device, capacity, labels, source site and activity; they contain no
payload and can outlive the original Arrays safely.

## Offline allocation explorer

The maintained converter is `scripts/diagnostics/allocation_explorer.py`.
It produces a standalone HTML file with all snapshot data, styles and scripts
embedded. It needs neither a server, network connection nor this application.
The rectangular explorer renders one hierarchy level at a time, with a path
bar, immediate hover/focus previews, keyboard navigation and exact identity
details. Small entries are also accessible through the child list. The same
export supports host/CUDA placement and setup comparisons without counting
shared aliases twice.

An **AmgX retained** tile supplements the Runtime capacity when provider
counters are present. Its children show live device requests, unused private
device pool capacity, and the used and unused pinned host pool. If request
tracking is disabled, known used device pool capacity gives a lower bound.
The detailed hierarchy panel still shows the borrowed fine matrix and other
overlapping counters separately.

Keep solver traces, compressed snapshot archives and generated HTML in the
study/plan evidence repository, outside DNDSR's tracked source tree. DNDSR
contains only the converter, its UI assets, tests and this guide. For example,
from the implementation checkout, substituting actual evidence paths:

```sh
python3 scripts/diagnostics/allocation_explorer.py \
  --input 'baseline=/path/to/evidence/baseline-memory.txt.gz' \
  --input 'compact=/path/to/evidence/compact-memory.txt.gz' \
  --json /path/to/evidence/allocations.json.gz \
  --output /path/to/evidence/explorer.html

# Regenerate from the exact archived identity records alone:
python3 scripts/diagnostics/allocation_explorer.py \
  --data /path/to/evidence/allocations.json.gz \
  --output /path/to/evidence/explorer.html
```

Both plain text and gzip-compressed snapshot dumps are accepted. `--json`
selects gzip when its output ends in `.gz`. Separate ranks and snapshots remain
separate accounting scopes. A conflicting repeated identity is rejected;
missing bytes relative to the registry total are visibly reported. Optional
creation stacks remain in the archived text; the compact JSON keeps names,
sites, capacity, device/provider and activity rather than duplicating stacks.

Parser/export checks require only Python's standard library:

```sh
python3 -m unittest discover -s scripts/tests -p test_allocation_explorer.py -v
```

The browser interaction check uses installed Node (with WebSocket support)
and Chrome, never downloads a browser, and writes its screenshots and receipt
only to a caller-selected evidence directory:

```sh
node scripts/diagnostics/test_allocation_explorer.mjs \
  /path/to/evidence/explorer.html /path/to/evidence/browser-checks
```
