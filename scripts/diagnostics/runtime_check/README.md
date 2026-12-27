# Checking DNDSR Runtime callers

`dnds-runtime-check` examines the host C++ abstract syntax tree and local
control flow. Run it on the file that calls Runtime. It complements the
[lifetime annotations and caller contract](../../../docs/architecture/RuntimeCallerContract.md)
and [eager execution rules](../../../docs/architecture/EagerExecution.md).
It is an optional developer tool. The production build has no dependency
on the tool or on Clang libraries.

## Build and run

Use matching LLVM and Clang development packages with the `clang-cpp` and
`LLVM` CMake targets. This example uses LLVM 19 on Linux. From the DNDSR root
set `host_build` to a CPU Clang build configured with
`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`.

```bash
tool_build=workspace/runtime-check
host_build=workspace/plan65/build-clang
cmake -S scripts/diagnostics/runtime_check -B "$tool_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-19 \
    -DLLVM_DIR=/usr/lib/llvm-19/lib/cmake/llvm \
    -DClang_DIR=/usr/lib/llvm-19/lib/cmake/clang \
    -DPython3_EXECUTABLE="$PWD/venv/bin/python"
cmake --build "$tool_build"
ctest --test-dir "$tool_build" --output-on-failure
"$tool_build/dnds-runtime-check" --fail-on-findings -p "$host_build" \
    test/cpp/DNDS/test_EagerEngine.cpp
```

For a self-contained sample, put the compiler arguments after `--`, for
example `dnds-runtime-check sample.cpp -- -std=c++17 -Isrc`. The default
reports findings and returns zero on successful analysis. With
`--fail-on-findings`, Runtime findings return 1. Driver or parse errors
return 2. Stock compiler warnings remain separate. The
[compile-only fixture](tests/contracts.cpp) contains deliberately invalid
examples. CTest checks the rule and exact location of each finding and
rejects unexpected findings elsewhere in the fixture.

## Raw pointers in host C++ interfaces

`dnds-pointer-check` is a separate optional LibTooling executable. It checks
host fields, static members, namespace and file variables, function and
method parameters, and return types. It also inspects lambda signatures. The default report includes bare
object, buffer and function pointers, including C callbacks passed to C++
APIs. A required synchronous borrow should ordinarily be a reference. A
nullable borrow can use `OptionalRef<T>` and a buffer with known length can
use `SpanView<T>`. None of these borrows retains storage for a queued task.
Use an owning handle for state that survives the call.

Build it in the standalone tool directory configured above. From the DNDSR
root, the following commands exercise the self-contained fixtures, collect
an advisory inventory and enforce a narrow contract on selected headers.

```bash
cmake --build "$tool_build" --target dnds-pointer-check
ctest --test-dir "$tool_build" -R '^pointer_check_contracts$' --no-tests=error --output-on-failure
"$tool_build/dnds-pointer-check" --scope=src -p "$host_build" \
    src/Cauchy/Core/Domain_Migration.cpp src/Cauchy/IO/Domain_CheckpointRead.cpp
"$tool_build/dnds-pointer-check" --fail-on-findings --container-only --top-level \
    --scope=src/Geom/Setup/PartitionRows.hpp --scope=src/Geom/Setup/PartitionOrder.hpp \
    -p "$host_build" src/Cauchy/Core/Domain_Migration.cpp
```

The level 2 host job runs the first command below. It rejects unannotated
raw pointers in the Geom setup declarations seen from three migration
entries and container pointers in selected native solver, mesh and algebra
entries. Removing coverage of a required setup header fails the job.
The second command checks container pointers in the production modules
across the CPU source database. Add `--since REV` to reject other raw
pointers on changed lines under `src`, including parsed untracked files.
That mode keeps both existing policies. Each host translation unit is
parsed once, including the setup entries. Both the name and the written
type count, even when a return type follows the parameter list. Edits to a
function body alone do not bring an unchanged signature into scope.

```bash
export CPLUS_INCLUDE_PATH="$(mpicxx --showme:incdirs | tr ' ' ':')${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
python3 scripts/diagnostics/runtime_check/check_pointers.py --checker "$tool_build/dnds-pointer-check" --database "$host_build" --ci
python3 scripts/diagnostics/runtime_check/check_pointers.py --checker "$tool_build/dnds-pointer-check" --database "$host_build" --jobs 8
```

For a fast review of new API declarations only, build the affected host
targets with Ninja and use the same command with `--ninja-since REV`.
Supply a revision that exists in this checkout, typically the merge base.
The runner uses the compilation database for changed C++ sources and
selects one known host includer per changed header from `ninja -t deps`.
It reuses selected sources when possible. Missing source commands,
headers without a valid provider and files with no matching host
declarations fail coverage. The inspected suffixes are `.cpp`, `.cc`, `.cxx`, `.h`, `.hh`, `.hpp`, `.hxx`, `.inc`, `.inl`, `.ipp` and `.tpp`.
This optional mode does not run the existing setup and container gates.
Retain the full audit for other template instantiations and build variants.

Both differential modes use the declaration site in the parsed source.
An edit confined to a type alias, a macro definition, or an expression
that changes a deduced type can affect an untouched declaration elsewhere.
Unparsed headers and CUDA-only instantiations remain outside the CPU audit.

For a wider inventory, supply more source files from the compilation
database. The checker reports declarations seen through these translation
units, including project headers. It cannot check an unparsed file. When
scanning in batches, preserve each exit code and remove duplicate records
across batches before counting. A failed parse leaves that batch incomplete.

| Option | Effect |
| --- | --- |
| `--container-only` | Flag pointers to `DNDS::Runtime::ArrayHandle` and `ArrayPairHandle` (including `Array` and `ArrayPair`), standard sequence and associative containers, strings and container adaptors. |
| `--top-level` | Check the declared type after desugaring and removing references. Skip nested elements. Combined with `--container-only`, this catches `const std::vector<int> *` and `Array<T> *const &`, while leaving collections of pointers to the wider report. |
| `--unique-sites` | Collapse repeated instantiations by source location, role, parameter number and unqualified declaration name. Keep the first failing type. All instantiations are still checked. |
| `--policy-details` | Append `policy=raw:FIRST:LAST` or `policy=container:FIRST:LAST` to each record, giving inclusive written type lines. A missing or cross-file type location falls back to the name. A container finding takes precedence when coalescing variants at a site. |
| `--locals` | Include explicit local variable declarations, including deduced pointer types. |
| `--scope=path` | Restrict the report to one file or directory tree, resolved from the invoking directory. Repeat for several scopes. Each scope must contribute at least one inspected declaration. |
| `--fail-on-findings` | Exit 1 if any unsuppressed finding remains. A completed advisory report exits 0. Invalid inputs, missing scope coverage or compiler failures exit 2. |

Aliases are resolved by Clang. A pointer hidden behind a typedef or a
template alias is still a pointer. Unless `--top-level` is set, the checker
also examines built-in array elements and type arguments inside the listed
containers and standard `optional`, `pair`, `tuple`, `variant` and
`reference_wrapper`. It follows argument and result types in `std::function`
and C-style callbacks. A callback with several pointer arguments generates
a single finding for the declaration carrying the signature. The checker
visits template definitions and instantiations
visible to Clang. A specialization can introduce a finding at a previously
generic declaration. Each `POINTER` line gives the file, line, column, API
role, qualified name and type, with canonical spelling when different.
Identical locations and API names are reported once per invocation. Distinct
specializations can share a source location. Count unique source locations
when estimating edits. Macro-generated members and formals count at each
expansion site. Use `--unique-sites` to suppress repeated specializations
without losing declarations whose pointer type arises only at instantiation.

### Narrow exceptions

Exceptions must explain the ABI, raw buffer or low-level contract at the
individual declaration. Keep a Clang-only annotation behind a portability
guard when the source also builds with other compilers. For example, a
callback signature required by an external library can be documented on
its parameter.

```cpp
void Register(
#if defined(__clang__) && !defined(__CUDACC__)
    [[clang::annotate("dnds_raw_pointer:abi:signature mandated by the C event provider")]]
#endif
    void (*callback)(int));
```

The syntax is `dnds_raw_pointer:<category>:<reason>`. Accepted categories
are `abi`, `buffer` and `low-level`. A blank reason or unknown category
leaves the finding active. Each accepted exception prints an `EXEMPT`
record for review. A function annotation covers its result only. Apply
parameter or field annotations individually. Putting an annotation on an
alias, class or enclosing namespace gives its users no exemption.

### Coverage limits

1. The checker skips system headers and directories named `external`,
   `third_party`, `third-party`, `vendor` or `generated`. Locations are
   macro expansion sites. Compiler-generated declarations, C translation
   units, C-linkage APIs, CUDA kernels and device-only declarations are outside
   this rule. Host/device functions remain in scope when parsed by Clang.
   The CUDA fixture needs no toolkit or GPU.
2. This is a declaration check. It does not trace pointer arithmetic, casts,
   lifetimes, captures or expression-level escapes. Pointer-to-member
   types and arbitrary wrapper internals are outside the rule. Types remaining
   dependent until an unavailable specialization cannot be resolved.
3. A passing scoped run covers only the selected declarations in the active
   preprocessing configuration. The tool does not verify that Clang used the
   intended source command or that every file under a directory was compiled.
   Inspect the compilation database and parse diagnostics before claiming
   module coverage.

## Interpreting findings

| Rule suffix after `dnds-` | What to check |
| --- | --- |
| `temporary-borrow` | A stored iterator, pointer, reference or descriptor comes from a temporary access or backing store. Name its owner before taking the view. |
| `return-borrow` | Returning the borrow outlives a local lease or temporary backing store. Let the caller hold the lease. |
| `expired-borrow` | A saved borrow is used after the lease ends, including during replacement or scope exit. |
| `expired-lease` | Code requests another view from a moved or ended access. |
| `metadata-lifetime` | A returned borrow outlives a local immutable metadata publication, or a saved borrow is used after the last known local handle dies. Retain a copy of the owner through the final use. |
| `released-array` | `ReleaseOn` consumed this handle. Independent Array copies retain their own handles. |
| `eager-borrow` | A queued lambda captures a bare borrow and the lease expires before an observed completion. Prefer a declared operand. |
| `eager-escape` | A callback publishes an operand view or pointer to a global or reference capture. Copy the values if they must survive retirement. |
| `eager-order` | Two known lanes access the same Array and at least one writes it, with no observed ordering edge. |

```cpp
auto access = a.Read();
auto ptr = access.BorrowData();
access.Wait();
consume(ptr[0]); // dnds-expired-borrow
```

Keep the access active through the last use. Moving an access transfers
its pin. Registering a completion with `Complete` leaves the pin intact.

```cpp
auto producer = engine.CreateCPUStream();
auto consumer = engine.CreateCPUStream();
auto stale = producer.Record();
R::SubmitArrays(engine, producer, fill, R::Write(a));
consumer.WaitFor(stale);
R::SubmitArrays(engine, consumer, use, R::Read(a)); // dnds-eager-order
```

Record the producer event **after** the write. A wait imports the recorded
prefix, including transitive dependencies. `WaitFor` orders stream work.
`WaitHost` observes a completed prefix, and `Synchronize` or `Close` drains
the corresponding engine. A standalone `WaitFor` gives the host no license
to end a captured lease. A directly constructed zero-worker CPU engine
executes ready work inline. A foreign dependency can suspend that work.

Metadata ownership is tracked separately from lease completion. Constructing
a `MetadataBuffer` from a vector, `Generate` and `CopyTo` create publications.
Local shallow copies share a publication and a move transfers the handle.
On escape to an opaque call, capture, field or retained read, the checker
stops inferring when the last owner dies. It cannot establish the lifetime
of storage obtained from an arbitrary factory.

## Limits

1. Analysis covers nondependent functions in the main source file. It
   follows direct local bindings, copies, projections and moves. Facts are
   dropped at ambiguous joins and loop headers. Arbitrary helper calls,
   indirect mutations, object fields, pointer aliases and container storage
   require manual review. In particular, a helper can hide a valid join or
   an invalidation.
2. Ordering uses direct `SubmitArrays` operands on identifiable fresh lanes,
   including direct `ReadAs`, `WriteAs`, `ReadWriteAs` and
   `WithOrderedHandoff` forms. Opaque event imports weaken the analysis.
   The checker can inspect direct callback escapes in `SubmitArrayBatch`
   but does not reconstruct its operand vectors. External launchers, MPI,
   raw byte transfers and device execution lie outside the ordering check.
3. An empty report covers only the recognized patterns. Continue to retain
   owners, order releases, test failure paths and use dynamic access checks
   where required. No code is injected into the solver or its kernels.

## Communication inventory (experimental)

Use `--jobs=N` to parse independent groups of translation units in
parallel. The default is one. Each parser owns its working directory
and call graph. Definitions, callbacks and loop witnesses are merged
before reachability is computed, so a callee can live in another group.
A failed parse rejects the inventory. Run each build configuration
separately and check the exact source list against the compilation
database. Memory consumption increases with the parser count.

`dnds-communication-check` is a separate, offline advisory call-graph
inventory for Plan 44. It merges Clang canonical declaration USRs across
all translation units passed in one invocation; pass all defining TUs from
one build configuration together. Use `-p <compile-database-directory>` and
source paths, or compiler arguments after `--`. `--root-filter=<substring>`
limits roots by qualified name. Repeat `--root-file=<path>` to select
definitions by exact reported file path before graph traversal. Other
parsed files remain available as providers. This prevents a nearer
unrelated root from masking a shared helper in a focused check.
The defaults include Cauchy Domain methods
and definitions in Cauchy Discretization and Operators files. Public
standalone adapters and distributed controllers in mixed files require
individual review. Mark additional entry points
with `[[clang::annotate("dnds_local_operator")]]`. The default exits zero for
findings; `--fail-on-findings` exits 1, and exits 2 if no roots match or a
parse/driver failure occurs. `--annotated-only` disables the path-based roots.
The [portable annotations](../../../src/DNDS/Core/CommunicationAnnotations.hpp)
are empty in builds without Clang host annotations. They have no runtime effect.
Declarations annotated `[[clang::annotate("dnds_communication_effect")]]`
are also effects. `EFFECT-OWNER` lists recognized direct effects regardless
of root reachability for ownership review.

Use `--loop-owner=<qualified-name-substring>` to inspect an outer
coordinator separately. Repeat the option for several owners in one
invocation or pass `--loop-owner='*'` for all parsed functions.
The report covers ordinary and range-based `for`, `while`
and `do` loops. Each `LOOP-WAIT` gives the loop location and a shortest
observed call path from a call site in that loop to a recognized blocking
MPI call or Runtime wait. A nonblocking start by itself is permitted.
A reachable internal agreement can still appear in the report.

The loop and phase inventories keep separate shortest paths for three
kinds of observation. A nearby readiness check must not hide a more distant
blocking call in the same helper.

| Record suffix | Interpretation |
| --- | --- |
| `-WAIT` | Potential distributed wait. This includes blocking subgroup creation such as `MPI_Comm_create_group`, destination-only transfer waits, MPI progress drains, recognized retry loops and host waits on known distributed events. Only these paths count toward `candidates` and the optional loop gate. |
| `-POLL` | Request or event test, including a single `MPI_Test*` or `StreamEvent::Ready`. Check whether a caller repeats it until completion before issuing independent work. |
| `-FENCE` | `StreamEvent::WaitHost` without a recognized distributed producer. Check the stream prefix for incoming dependencies, including dependencies installed before a local compute operation. |

For example, [WaitallLazy](../../../src/DNDS/MPI/MPI.cpp) repeatedly
passes the flag from `while (!flag)` to `MPI_Testall` by address.
The checker recognizes this pattern in the innermost loop, as well as
`while (!operation.Test())` on a transfer. A single progress pass over
many requests is legal in a controller. Aliased flags, compound exit
conditions and indirect polling through a helper need review. Even
conditional waits can be reported. Inspect the condition and any
early exits before concluding that the call actually waits.

For stream events, `GlobalReductionBinding::Submit`,
`TransferOperation::CompletionEvent` and `MPIProgress::Import` identify
distributed producers. The checker follows the immediate result or one
local initialized from that result when Clang sees no possible mutation.
It classifies a host wait or a direct `while (!event.Ready())` on such
an event as a wait. Reassignment, fields and aliases can lose producer
identity. The separate local-operator check reports even one MPI or
transfer poll as an effect and treats an unclassified raw event observation
as unknown. The restricted `LocalCompute::Prefix` can still observe its
own event. Calls through that facade remain in the graph.

For example, compare `--loop-owner=::Assemble` with
`--loop-owner=::PrepareMaterialSize` on the same build. An independent
foreground loop calling a complete exchange can serialize ranks. Waiting
once per smoothing pass after all ready foregrounds have been submitted
is a data dependency. The checker cannot distinguish those meanings or
decide whether a conditional wait executes. Inspect membership, loop
axis, unparsed definitions and submission order alongside the MPI
ordering test. Loop candidates are advisory and do not count toward
`--fail-on-findings`, which still applies to the separate local roots.
Always check `LOOP-SUMMARY` for matched loops.

For a driver known to iterate over domains, use
`--forbid-loop-waits=DNDS::Geom::Setup::PrepareGroups`. Each repeated
argument selects an exact qualified name. The checker follows direct
calls, including instantiated typed callbacks, across all supplied
translation units. It prints a `FORBIDDEN-LOOP-WAIT` witness and exits 1
when a loop reaches a recognized blocking call. A missing loop or a
parse failure exits 2. A local prepare, nonblocking start or common
agreement after the loop is legal. This check runs independently of
`--fail-on-findings` and the advisory loop inventory.

The host CI command checks this driver in a single graph spanning FV
construction, placement, workspace creation, wall buffer preparation,
station search, Runtime binding and grouped route construction. It verifies compile commands and
provider definitions, since an unparsed helper can otherwise break a
witness chain. The same scan checks the annotated local station operators
for recognized effects and capabilities. It requires both the host column
constructor and ray march to remain visible. For immersed walls the
same gate checks polynomial sampling, matching, projection, published
flux selection and local load observation. It rejects a blocking provider
inside the slot loops of `FiniteVolumePreparation::BuildImpl`,
`SpatialPreparation::CompileHalos`, `StageCoordinator::Visit`,
`HistoryBatch::Measure` and `OutputCoordinator::Data::InternalSnapshot`.
The spatial controller also iterates over dependent sweeps, so a ban on
every loop in that controller would reject valid halo dependencies.
Unknown calls in this larger
graph need manual review. Update the production list in `check_host.py`
when splitting a provider. Indirect calls, erased callbacks, device-only
branches and code outside that graph still need review. MPI ordering
tests cover the actual schedules and membership.

To review consecutive providers even when no loop surrounds them, pass
`--phase-owner=FiniteVolumePreparation::BuildImpl`. This option selects
a qualified function name or a suffix starting at a `::` boundary. Repeat
it for multiple owners. Each `PHASE-OWNER` lists its direct call sites
that reach a known wait, in source location order. Each `PHASE-WAIT`
includes one shortest witness. Calls to the same helper on different
lines retain separate witnesses. Loop and phase modes share the same
reverse search across parsed translation units.

For example, from a checkout with a CPU compilation database in `build/`
and the checker on `PATH`, run

```bash
dnds-communication-check -p build --jobs=4 --annotated-only \
  --phase-owner=FiniteVolumePreparation::BuildImpl \
  src/Cauchy/Discretization/FiniteVolume.cpp \
  src/CFV/Prepare/FiniteVolumePlan{,_Cartesian,_CartesianReconstruction,_Reconstruction}.cpp
```

Check `PHASE-SUMMARY` and any `PHASE-UNMATCHED` diagnostics first. Missing
definitions can hide waits. Review whether metric and operator providers
consume one another's results or could post independent work together.
The report includes conditional branches, possible callbacks and implicit
destruction edges. Source order does not establish execution order or
which ranks participate. The phase report is advisory and leaves the
local-root exit policy unchanged.

### Migration order

Pass `--phase-calls` with `--phase-owner` to include direct calls such as
nonblocking starts. [check_host.py](check_host.py) requires selected call
sequences at both the Cauchy and Geom boundaries. The selected source files
must have compilation commands, and the named definitions and loops must
exist in the resulting graph. The two paths have different dependencies.

1. `Simulation::ApplyPendingRedistribution` prepares a mixed transition.
   For changed cuts, post the tree keys, prepare native transitions, then
   consume the keys to assemble the destination spaces. Check both sets
   of parent rows together before field migration. Optional destination
   output caches use `NativeMeshOutput::BuildBatch` with one point request
   and one label reply phase. The check rejects a return to the standalone
   output builder inside the batched transition.
2. `Simulation::UpdateTreeOverset` calls a virtual interface. Check both
   concrete `RuntimeOwner` overrides and both tree manager instantiations.
   In `UnifiedMigration`, require foreground request preparation between
   count submission and completion. Require both alternative foreground
   transition calls between payload submission and completion.

The check also rejects extra calls with a reachable wait between each
guarded post and completion. This includes a helper that hides an early
wait outside a loop. The FG batch can communicate during the BG transfer.
Submission helpers must return after their post without a further wait.
The checks use direct calls on separate statements for the order and
Clang's transitive wait witnesses for intervening calls. A change inside
an allowed provider, an opaque call, another virtual implementation or a
change to control flow needs review. Inspect the phase witnesses and use
the [PMPI test](../../../test/cpp/Cauchy/CartesianTreeMigrationCases.cpp)
to check actual starts, waits, failed preparation and retry.

### Initial Cartesian construction

`check_tree_construction` checks `ReadDomainGeometries`, partition-only
sizing, checkpoint restoration, balance, fresh cell spaces and solid
masks. It requires the native provider between Cartesian submission and
completion. It follows the submitters through `StaticMeshBatch::Round`,
`CartesianArchiveBatch::Round` and `CartesianSpaceBatch::FreshRound`.
After the inner post each must return with the requests outstanding.
The gate also checks selected local entry points and loops over independent
slots. A loop that advances to a finer level or another credit round has
a dependency on the previous result. Those loops are reviewed separately.

The checker requires grouped boundary directory posts before the join,
contact and point rounds, passive source preparation and both sizing
routes. It follows the grouped native archive, boundary import, fitted
wall-distance replay, stationary repair and Cartesian replay paths. It
checks the number and order of `PrepareGroups` file boundaries but cannot
establish the behavior of an erased callback. The imported-wall probe
counts blocking gathers and reductions through CGNS construction and
checks directory posts separately.
For moving IBM, the checker requires one grouped query call in
`ImmersedClassification::Run` and rejects waits in loops over samples
or bodies. The [center classification regression](../../../test/cpp/CFV/test_ImmersedExtension.cpp)
counts blocking all-reductions at fixed credit depth and compares each
sample with standalone geometric queries. Increasing the number of credit
rounds can increase the collective count.
The analytical ingress test in
[CartesianTreeMigrationCases.cpp](../../../test/cpp/Cauchy/CartesianTreeMigrationCases.cpp)
intercepts blocking all-reductions and all-gathers on communicators other
than the supplied control group. It permits shared decisions and exercises
reversed and overlapping memberships, empty owners and rejected input.
The mixed ingress case tracks the lifetime of a posted receive through
native read and ghost preparation, then checks draining and retry after a
rejected input. This checks ordering even when MPI completes a small
message immediately. It does not measure network progress.

Direct calls, constructors and local-object destructors are traversed, including template instances and
reachable non-system header definitions. It reports shortest discovered paths
and flags each use of the DNDS MPI abort wrappers, including catch handlers.
Local operators must return a diagnostic or throw to the controller. The
controller owns production termination and coordinated library rejection.
The `check_local_failures` gate parses checkpoint metadata, state archives,
equation leases and time-stage arithmetic together with the local readers
and explicit-stage entry points. It checks that these roots resolve and
rejects MPI wrappers, fatal communication, submissions and annotated
effects. Signature and callback findings still need a review.
The report also identifies calls
to recognized distributed operations, indirect and virtual calls, and calls
whose definitions were not parsed. Local reductions are not classified as
network operations by name. This is an initial discovery aid, not a coverage
or ownership proof: review roots, overloads, queued callbacks, other destructor and
implicit call edges, specializations, annotations, unmatched effects and every
unknown manually. Local root parameter and result types, their immediate
record fields, and root method fields are checked for known distributed
capabilities and callback types. A raw execution stream can register
progress or reach the engine. A local operator should instead take
`Runtime::LocalCompute`. The checker follows calls on that facade without
attributing its private implementation handles to its callers.
Canonical types and typedef spelling chains
are inspected: an MPI handle represented as `int` is identified by its typedef,
not by treating every `int` as a handle. The known type-name list is not a
complete type system, and may produce false positives. Direct rank, size and clock
queries are not reported as communication effects. Lambda execution and
virtual dispatch are unknown until reviewed. Local-object and bound temporary
destructors are linked where Clang exposes them. It does not yet infer callback
registration, all destructor execution, privileged ownership or an inverse inventory of
unrecognized effects. Analyze each CPU/CUDA host configuration separately and reconcile
commands, parse failures and missing TUs before accepting results.

Use `--annotated-only --additional-root=BindCorrection::lambda@` to include
the local callback bodies under that method alongside annotated roots.
Repeat `--additional-root` to select other qualified names. The final
`--root-filter` also applies to these explicit selections. Lexical lambda
names include their source line and column. Capture initializers execute
in the enclosing scope. The conservative callback edge keeps an enclosing
root responsible for reviewing the body, even when the registration site
is opaque. A callback edge does not establish invocation or timing.

For a fixed sequence over a runtime set of meshes, prefer named methods
bound as non-type template arguments, for example
`each<&Mesh::Prepare>(meshes, count)`. The instantiated call
`(meshes[i].*Method)()` exposes the target to the checker. The
`communication_tests/phases.cpp` fixture checks a pack of such methods
and a cross-file violation. A pointer supplied as an ordinary argument
to a function template or retrieved from a runtime callback list remains
indirect. Strict mode rejects those unknown edges. Audit communication
order and completion separately from the local call graph.

## Strict host communication check

The hosted full-test CI lane (level 2) runs the communication fixtures
and checks an annotated Geom entry and six Cauchy helpers in the
configured CPU build, plus the fitted wall and migration checks above. The
[assembler support predicate](../../../src/Geom/Transition/NativeMeshAssembler.cpp)
decides whether each mesh needs a node relation. The
[coordinator](../../../src/Geom/Transition/NodeSupports.hpp) owns the
subsequent agreement and inverse exchange. The Cauchy check starts from
the five-component flow kernel's compilation command. It selects
`PressureRatioWeight`, `BlendFluxValue`, `NeedsPressureBounds` and
`UsesDESDissipation` explicitly in their shared headers. These
pointwise pressure and flux policy functions must remain local.
The limited reconstruction command also checks the pass decisions
`NeedsBranches` and `Temporal` in `LimitedVRInternal.hpp`.
The gate covers only the selected definitions and their callees.
Other annotations and CUDA remain under
review. The solver and self-hosted test jobs need no LLVM development tools.

Use the standalone tool build above and a native host build with
`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`. From the DNDSR root run

```bash
cmake --build workspace/runtime-check --target dnds-communication-check
ctest --test-dir workspace/runtime-check -R '^communication_check_contracts$' --no-tests=error --output-on-failure
python3 scripts/diagnostics/runtime_check/check_host.py --database build
```

The VS Code task **DNDSR: check host communication contract** runs the same
Python command with `workspace/runtime-check/dnds-communication-check` and
`build/compile_commands.json`. Point `--database` at the directory of your
CPU compilation database. When a build uses the Open MPI compiler wrapper
and its implicit MPI headers are absent from the recorded command, set
`CPLUS_INCLUDE_PATH="$(mpicxx --showme:incdirs | tr ' ' ':')"` for that
command. Clang also needs compatible OpenMP headers for OpenMP host builds.

The gate requires exactly one compile command per production source,
the selected definitions in the expected files and zero strict findings. It prints
reachable diagnostics and omits the separate `EFFECT-OWNER` inventory.
For the complete advisory report run the checker directly without the
root filter. A missing source, annotation, compiler command or parse is
an error. No full-target or CUDA coverage follows from this small gate.

By default, calls into unparsed system headers remain unknown.
`--inspect-system-header=<basename>` adds the Clang definitions found
in that header to the call graph. Repeat it for several headers. The gate
uses `array` and `optional` for the libstdc++ accessors used by the
predicate. This option grants no trust to function names. Calls into a
definition still carry its effects, and missing downstream definitions
still fail `--fail-on-findings`. Other library implementations and debug
assertion policies can expose additional calls and require review.

## Opt-in communication audit

Configure a CPU test build with `-DDNDS_COMMUNICATION_AUDIT=ON` and
`-DDNDS_BUILD_TESTS=ON`. This option defaults to off. It enables markers
only in Timeline, EagerEngine, NCCLTransfer, StageCoordinator,
Domain_ExplicitStage and the multidomain test. From the project root,
using that build in `build`,
run

```bash
cmake --build build --target dnds_test_cauchy_multidomain
timeout 120s mpirun -np 2 build/test/cpp/dnds_test_cauchy_multidomain \
  --test-case='Communication audit*,SSPRK collective count*'
```

Check that **two** cases run on each rank. The first deliberately issues a
direct reduction from a local scope and verifies that the PMPI interposer
sees it. It also checks CPU worker origin and progress from a previous
submission while another scope is active. The second checks two local
entries per domain and two controller reductions per stage over repeated
SSPRK3 steps. An idle rank still joins the controller reductions.

[CommunicationAudit](../../../src/DNDS/Diagnostics/CommunicationAudit.hpp)
captures an owner and process-local operation ID. A nested controller
marker cannot override a local caller. CPU commands, event notifications
and registered engine polls restore their captured origin for the duration
of the callback. In a Caliper build, `DNDS_TIMELINE=1` also records the
marked phase and callback or progress regions with that ID. No profiling
library is needed for the test.

The PMPI interposer observes only `MPI_Allreduce` and `MPI_Iallreduce` in
this test executable. Unmarked calls have no assigned owner. A passing
CPU run does not cover other MPI entry points, independent communication
workers, OpenMP child threads, CUDA or NCCL.

In a CUDA build with NCCL, the same audit option records each attempted
row exchange or allreduce at the provider. The operation captures its
origin on submission, so a reused binding can have different owners across
steps. `DNDS::Diagnostics::CommunicationAudit::NCCLSubmissions()` returns
cumulative process counts. Compare snapshots at quiescent boundaries.
`local` indicates a violation and `unmarked` indicates an unresolved
caller. `controller` counts submissions from marked controller scopes.
Counts include empty operations and may include rejected attempts.

With the Caliper timeline enabled, `Communication/NCCL/Submit/` labels
distinguish those three owners. Each submission ID links the corresponding
`GroupPost` and `GroupRetire` or `AllreducePost` and `AllreduceRetire`
regions across host callbacks. Group posting includes packing and unpacking
launches. Zero-count allreduces skip the post. Retirement marks host access
completion handling. These markers do not time GPU activity or establish
completion ordering, deadlock freedom or the legality of a local engine drain.
