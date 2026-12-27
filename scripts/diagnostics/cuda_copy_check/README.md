# CUDA aggregate copy review

`dnds-cuda-copy-check` is a standalone Clang LibTooling diagnostic. It collects
possible copies of record types from instantiated CUDA entries and reachable
project helpers. It does not instrument the solver or need a GPU.

**Only a store into private memory can substantiate a thread-local copy.**
The checker excludes recognized writes into shared storage, inline
`cp.async.*.shared.global`, `__pipeline_memcpy_async` and standalone native
vector loads from the private-copy list. A descriptor passed by value to a
staging helper can still be worth reviewing independently of its payload.
Shared storage may itself be the origin of a later private copy.

## Build and test

Run from the DNDSR root with matching development packages for Clang and LLVM.
An out-of-tree build keeps the tool independent of all solver targets. The
contract test uses a small CUDA fixture without a CUDA SDK.

```sh
tool_build=$(mktemp -d)
cmake -S scripts/diagnostics/cuda_copy_check -B "$tool_build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-19 \
  -DLLVM_DIR=/usr/lib/llvm-19/lib/cmake/llvm \
  -DClang_DIR=/usr/lib/llvm-19/lib/cmake/clang \
  -DPython3_EXECUTABLE="$PWD/venv/bin/python"
cmake --build "$tool_build"
ctest --test-dir "$tool_build" --output-on-failure
```

## Review selected CUDA sources

Use a CMake CUDA build with `CMAKE_EXPORT_COMPILE_COMMANDS=ON`. The launcher
requires an absolute NVCC path in each selected compile command. It reuses the
project includes, defines, language standard and relocatable device setting,
then runs a device-only syntax pass. Choose Clang's matching resource directory
via `--clang` and select a compatible CUDA header set and GPU architecture.
The input can name generated translation units or unique source path suffixes.
The output directory must be new. Use a venv from the canonical checkout in a
linked worktree.

```sh
venv/bin/python -B scripts/diagnostics/cuda_copy_check/scan.py \
  --checker "$tool_build/dnds-cuda-copy-check" --build build-cuda \
  --output "$tool_build/review" --clang clang++-19 \
  --cuda-path /usr/local/cuda-12.6 --arch sm_80 --clang19-compat \
  --libstdcxx-guards /usr/include/c++/14/bits/functexcept.h \
  BoundaryFluxKernels.cu CartesianGradient.cu TimeStageKernels.cu \
  CartesianReconstruction.cu FiniteVolumeRHSKernels_C5_M0_D3.cu \
  FiniteVolumeACMFluxKernels_C4_M0_D3_Thread.cu CartesianLinear.cu \
  CartesianLimiter.cu FiniteVolumeSourceKernels_PerfectGas_C6_D3_M9.cu \
  ACMJacobianKernels.cu FiniteVolumeRHSKernels_C5_M9_D3.cu
```

The launcher exits with status 2 for failed parses or missing entry points.
Successful units are retained in partial runs. Check `manifest.json` for
coverage, flags, headers, source hashes and the exclusion policy. The
`.log` files retain frontend diagnostics.

### Compatibility scope

The two compatibility switches are opt-in. Omit both on toolchains where the
original headers parse. The CUDA 12.6 example is a diagnostic approximation
when the production compiler uses CUDA 13.2.

1. `--clang19-compat` defines `DNDS_NDEBUG_DEVICE` for the analysis and
   moves `[[nodiscard]]` before DNDSR CUDA qualifiers in temporary Clang
   file remaps. It suppresses warnings for ignored and unknown attributes.
   A preprocessor callback separately records `__grid_constant__` spellings
   because Clang 19 ignores their CUDA semantics.
2. `--libstdcxx-guards` accepts the exact libstdc++ header selected by
   Clang. For code reaching the unstructured periodic coordinate helpers,
   it gives two external error declarations a device attribute in temporary
   remaps and allows variadic device declarations. The modeled declarations
   are `DNDS::assert_false` and `std::__throw_out_of_range_fmt`. This
   preserves the original calls and their argument types. The driver refuses
   unrecognized declaration spellings. No error handler is implemented or
   tested by this mode.

The launcher deletes its temporary remaps when finished. Compile flags
intended for NVCC optimization, code generation or numerical execution are
outside the projection. Always use the production compiler for code generation
and numerical validation.

## Read the results

1. Start with `parameters.csv` to review pass-by-value declarations
   receiving existing objects. Each row includes all observed call sites at
   the review threshold. For the full list open `review.csv`. The default threshold is 64 bytes and
   `--review-bytes` changes it. Existing-object candidates at least 256 bytes
   come first. `argument` links a call to its formal parameter. `return`
   links a return expression to the function declaration. These groups also
   include deduced types and constructors. Other kinds cover local bindings,
   field and base initializers, assignments, captures and kernel parameters.
2. `inventory.csv` includes small observations and the launch ABI. A kernel
   parameter is promoted for review only with an observed reference or address
   use and no detected grid-constant annotation. A C++ reference or implicit
   method object can disappear completely after inlining.
3. Each `.jsonl` has entry IDs, exact function signatures, individual
   findings with reachable entry IDs and a coverage summary. Look there for
   template-specific details. The CSV groups by source site, caller, target,
   declaration and classification. Sizes are the minimum and maximum Clang
   record layouts in bytes. The type shown corresponds to the maximum.
   Entry counts count distinct reachable specializations, never invocations.
4. `lvalue` means an existing object. `xvalue` includes moves. `prvalue`
   can be direct construction, and `nrvo` is a named return value optimization
   candidate. Both latter forms are listed separately as `construction`.
   An aggregate constructed directly may still copy a large subobject.
   A reference-returning helper assigned to `auto` can create a real copy.
   Do not sum observations or convert their sizes into traffic estimates.
5. `no-write-seen`, `indirect-write`, `modified` and `unknown` describe
   syntactic uses in the destination function. A write through a view can
   coexist with immutable view metadata. Conversely a local descriptor may
   deliberately change shape. A reference to a temporary or a returned
   reference to a local object can dangle. There are no automatic fixes.

### Verify the promising candidates

Match the specialization and source line with NVCC's generated PTX and
`nvdisasm -gi` for the target GPU. Trace a parameter or global load into
`st.local` and check for a surviving `STL` store into the private frame.
A wide `LDG` by itself proves nothing about local storage. `LDGSTS`
transports data to shared storage. Stack usage alone includes scratch arrays
and spills. Neither an AST hit nor a private store alone establishes that
an avoidable descriptor copy survives.

The call graph follows direct calls in project source and generated headers.
Opaque calls, pointer aliasing, invisible template bodies, library callbacks
and indirect staging destinations limit coverage. Loop flags describe the
source site itself. The shared-write counter recognizes direct destinations
and simple aliases, and the async counter counts recognized source calls or
inline assembly statements. These are syntactic counts per reachable body.
The checker does not interpret machine instructions or prove constness.
