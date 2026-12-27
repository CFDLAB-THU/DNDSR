# DNDSR diagnostics

The [Runtime checker](runtime_check/README.md) and the
[CUDA aggregate copy checker](cuda_copy_check/README.md) use Clang to inspect
source code. The optional [PTX weak-data scanner and Compute Sanitizer runner](cuda_check/README.md)
check built CUDA binaries and execution. Each tool can run independently.

## Runtime allocation explorer

`allocation_explorer.py` converts process-local Runtime allocation snapshots
into a self-contained, offline HTML tree map. It uses Python's standard library;
the generated file embeds its data and the adjacent CSS/JavaScript assets.
There are no network requests or external browser dependencies.

```sh
python3 scripts/diagnostics/allocation_explorer.py \
  --input 'baseline=/path/to/archive/baseline.txt.gz' \
  --input 'compact=/path/to/archive/compact.txt.gz' \
  --json /path/to/archive/allocations.json.gz \
  --output /path/to/archive/explorer.html

python3 scripts/diagnostics/allocation_explorer.py \
  --data /path/to/archive/allocations.json.gz \
  --output /path/to/archive/explorer.html
```

The rectangular map shows only the immediate children of the selected group.
Click a rectangle or a child-list entry to descend; use Up, the path bar,
Left Arrow or Escape to return. Hover/focus previews the exact byte count and
path. Setup and placement controls preserve a matching navigation path when
possible. Allocation leaves expose aliases, identity, device/provider, creation
site and pending access counts. The map accounts for registered Runtime
capacity and explicit AmgX counters. Driver storage, unrelated processes and
unobserved provider allocations are outside its scope.

Keep actual traces, compressed archives, generated HTML, screenshots and browser
receipts in the plan or experiment evidence archive. Do not add them here.
The converter never reads GPU payloads and never modifies its inputs. Names
and source paths are treated as text, including when embedded in HTML.
IDs are deduplicated within one process/snapshot; an inconsistent duplicate is
rejected, and a registry-sum mismatch remains visible. No small allocations
are silently dropped to fit the HTML embedding budget.

Cauchy snapshots with AmgX show an **AmgX retained** tile at the root. Open it
to see live device requests, unused private device pool capacity and pinned
host pool capacity. With request tracking disabled, the tile uses known used
device pool bytes as a lower bound. The separate allocator and hierarchy panel
shows overlapping breakdowns, including the CUDA default pool counters. The
borrowed fine matrix is counted once in Runtime, and provider counters have no
Runtime allocation IDs.

The three UI assets (`explorer.js`, `explorer.css`, `standalone-tooltips.js`)
originate from the improved Plan 61-3 explorer. This directory is the maintained
implementation; historical plan evidence remains reproducible and unchanged.

Run the four parser/export tests with:

```sh
python3 -m unittest discover -s scripts/tests -p test_allocation_explorer.py -v
```

The optional browser check requires already installed Chrome and a Node version
with `WebSocket`. It compares at least two snapshots containing a common `CFV`
group on `cuda:0`, as in the actual full/compact solver evidence. It does not
download tools. All generated screenshots/receipts go to the explicit second
argument; neither the input HTML nor this source directory is modified:

```sh
node scripts/diagnostics/test_allocation_explorer.mjs \
  /path/to/archive/explorer.html /path/to/archive/browser-checks
```

It checks pointer/focus tooltips, one-level navigation, exact leaf metadata,
preserved paths, stale state echoes, navigation response time and the 320px
layout. See `docs/architecture/AllocationDiagnostics.md` for solver output
controls and the limits of the underlying allocation registry.

## CUDA update timelines in Perfetto

Export a warmed window of a single-process, single-device Nsight Systems trace.
Choose a Caliper NVTX range or a GPU kernel that occurs once per update.
Confirm its count and spacing against the solver history before interpreting a
marker-to-marker interval as a nonlinear update.

```sh
nsys export --type sqlite --output run.sqlite run.nsys-rep
python3 scripts/diagnostics/nsys_to_perfetto.py run.sqlite updates.json.gz \
  --nvtx-marker Cauchy/NonlinearUpdate --skip 2 --count 4
```

Open `updates.json.gz` with **Open trace file** in Perfetto UI. The trace puts
kernels, copies and memsets on their device streams, CUDA API calls on host
threads, NVTX ranges on separate tracks when available, and update intervals
on a reference track. GPU slices carry their full kernel signature and
correlation ID. The phases CSV groups GPU time by the innermost enclosing Cauchy or CFV host range at submission. Use `--marker` for captures with a known per-update GPU kernel instead. All timestamps are relative to the start of the window.

The sibling CSV gives total calls and device execution time, plus averages per interval for each
kernel signature and transfer type. The JSON summary includes both interval
wall time and the union of observed GPU work across streams. Their difference
measures time with no recorded GPU activity in the window. A long host CUDA
synchronization may coincide with GPU work; its duration cannot be added to
the GPU idle time. With multiple devices or processes, select one pair with
`--device` and `--process` (the encoded Nsight `globalPid`).

## Runtime borrow and eager execution checks

The [standalone Clang tool](runtime_check/README.md) checks host sources
for expiring borrows, use after lease or handle release, and missing
ordering between eager submissions. It runs against a compilation database
and requires no changes to the normal DNDSR build.
