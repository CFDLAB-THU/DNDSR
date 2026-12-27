# Optional CUDA binary and execution checks

These tools run independently of CMake, CTest and the solver. Use Python 3.10
or newer. Put fresh output directories outside the source tree. Both tools
refuse to overwrite a report. Neither is enabled in the normal CI pipeline.

## Conflicting weak PTX data

A device link can select one definition of a weak symbol even when two input
units supplied different bytes. A load of that symbol can read valid storage
and still produce the wrong value. Scan the input PTX retained in the **same
binary** that exhibited the issue. Use the build's CUDA toolkit. No GPU is
required.

```bash
check=scripts/diagnostics/cuda_check
results=$(mktemp -d)
python3 "$check/ptx_weak.py" --out "$results/weak" --artifacts \
    solver=build-cuda/app/cauchy.exe \
    rhs=build-cuda/test/cpp/dnds_test_cauchy_rhs_cuda
```

The scanner streams `cuobjdump --all-fatbin --dump-ptx`. Override the executable
with `--cuobjdump`. Each binary is its own comparison group. Within an architecture,
two initializers of the same name must have equal extents and equal bytes, including
implicit zero tails. The reports contain the following information.

| File | Contents |
|---|---|
| `summary.csv` | Input units contributing arrays, symbol count, skipped expressions and conflicts |
| `conflicts.csv` | Conflicting symbol, initializer in hex and defining units |
| `families.csv` | Advisory list of multiple literals under different numeric suffixes across units |

Coverage is limited to initialized weak global and constant `.b8` arrays in
the emitted PTX. A clean result says nothing about stripped device objects,
other declarations, SASS or which definition a particular launch loaded.
Exit 1 indicates conflicting definitions. Use `--observe` to record a known
failing control. Exit 2 indicates a tool/input error or incomplete coverage.
An empty inventory always fails. Relocation expressions and other unsupported
initializers require explicit `--allow-skipped` for a partial result.

## Compute Sanitizer

Use the CUDA build with tests enabled. This command runs four small single-rank
test selections serially. The command inherits the visible devices. The built-in
selections use one host thread. Set the device explicitly to match the allocation.

```bash
export CUDA_VISIBLE_DEVICES=0
cmake --build build-cuda --target dnds_test_cauchy_cartesian_rhs_cuda \
    dnds_test_cauchy_rhs_cuda cfv_test_cartesian_limited_sweep_cuda
python3 "$check/sanitizer.py" --build build-cuda --out "$results/checks"
```

| Repeatable `--case` | Kernel substring | Default checks |
|---|---|---|
| `cartesian-flux` | `PerfectGasFluxCTASegments` | memcheck, racecheck, synccheck |
| `unstructured-flux` | `PerfectGasFluxCTASegments` | memcheck, racecheck, synccheck |
| `gradient` | `CompactGroupGradient` | memcheck, racecheck, synccheck |
| `penalty` | `ValidatePenalty` | memcheck |

Use repeated `--tool` arguments to override the selection. This also supports
`initcheck`. Each tool starts the application once. A kernel filter can produce
a clean sanitizer summary even if no kernel matched. **Each filtered command
runs one extra time first** under Nsight Systems to verify the substring against
mangled names of executed GPU kernels. The preflight count comes from that
separate invocation. Use deterministic, repeatable tests with safe output paths.
The temporary Nsight captures are discarded once the count has been read.

A custom command runs in the current directory with the inherited environment.
The default is one unfiltered memcheck, requiring only Compute Sanitizer.
Use `--kernel NameSubstring` to enable the filtered preflight and check.
Override the tool paths with `--sanitizer` and `--nsys`.

```bash
python3 "$check/sanitizer.py" --out "$results/custom" -- \
    ./build-cuda/test/cpp/cfv_test_cartesian_gradient_cuda
```

Consult `summary.csv`, the per-tool logs and the separate application logs.
Exit 1 indicates a failed application or check, including a race warning or
missing clean summary. Exit 2 indicates an incomplete run, such as a failed
preflight, missing tool or unmatched kernel. The built-in selections also
require at least one passing doctest case.

### Single-process MPI startup

On Open MPI installations where Compute Sanitizer reports CUDA teardown errors
when MPI initializes the device first, isolate the behavior with a small MPI
program. For this specific ordering issue an optional PMPI library selects the
only visible CUDA device before MPI startup. It keeps CUDA-aware transport and
error reporting enabled. Build it with the same MPI and CUDA runtime as the test.
Use it only for single-process diagnostics. Ordinary MPI tests and benchmarks
must keep their normal initialization order.

```bash
mpicxx -std=c++17 -fPIC -shared "$check/mpi_cuda_first.cpp" \
    -I"$CUDA_HOME/include" -L"$CUDA_HOME/lib64" -lcudart -o "$results/first.so"
python3 "$check/sanitizer.py" --build build-cuda --case cartesian-flux \
    --mpi-preload "$results/first.so" --out "$results/mpi-check"
```

Check the application log for `CUDA diagnostic selected visible device 0`.
The wrapper is opt-in and requires dynamic MPI linkage on Linux. No preload
is installed or exported globally.

## Offline tests

```bash
python3 -m unittest discover -s scripts/tests -p test_cuda_check.py -v
```
