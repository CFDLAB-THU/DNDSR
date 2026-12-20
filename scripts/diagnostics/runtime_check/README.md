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
