(index_page)=
# DNDSR Documentation

DNDSR is a C++17 / Python CFD (Computational Fluid Dynamics) research code
implementing Compact Finite Volume methods with MPI parallelism and optional
CUDA GPU support.

## Start here

| Task | Entry point |
| --- | --- |
| Install dependencies and build | [Build guide](guides/building.md) |
| Run a first case | [Worked examples](guides/examples.md) |
| Write or run tests | [Test guide](sphinx/tests.md) |
| Find historical results (plan repo access required) | [Validation records](https://github.com/harryzhou2000/dndsr-next-plan/blob/cbc82dcae48f8fa139df5ed3e1abfb84b04f2668/evidence/pr26-validation/docs/dev/validation_records.md) |

## Architecture entry points

The [source-scoped CUDA assertion control](dev/cuda_assertions.md) describes
device bounds checks and the optional per-source production-kernel opt-out.

The [stream resource ownership contract](architecture/StreamResourceOwnership.md)
describes shared CPU/CUDA contexts and safe lease retirement after engine close.

The [profiling guide](guides/cuda_profiling.md) describes CPU and CUDA timeline ranges and how to interpret host and device timings.
The [optional diagnostics](../scripts/diagnostics/README.md) cover Clang source checks,
weak PTX data conflicts, Compute Sanitizer and allocation inspection.

The [automatic A100 kernel defaults](dev/cauchy_a100_kernel_defaults.md) describe
setup-time device/shape selection and explicit reproducibility overrides.

The [experimental FV and VR matrix storage guide](architecture/FVMatrixStorage.md)
describes independent layouts, raw VR sweeps, and allocation controls.

Cauchy development starts at the [solver contracts](architecture/Cauchy.md).
The [mesh and coupling modes](architecture/Cauchy.md#mesh-and-coupling-modes)
describe who owns motion, active rows, interface exchange and transfer at an accepted step.
The [HTTP monitoring guide](guides/cauchy_monitor.md) covers remote history queries, the Python companion and hub refresh controls.
The [execution diagrams](architecture/CauchyIteration.md) trace a step through
the nonlinear policies, spatial evaluation and mean update. The
[kernel dispatch diagrams](architecture/CauchyDispatch.md) map their CPU and
CUDA operators, reconstruction, fluxes, source terms and linear solvers.
The [constant-density ACM guide](architecture/CauchyACM.md) covers mechanical
state input, pressure constraints, turbulence transport and qualification cases.
The [multidomain input and restart guide](guides/cauchy_multidomain.md) gives the
configuration shape, CGNS/HDF loader boundaries and simulation archive layout.
The [equation-state contract](architecture/CauchyState.md) documents semantic
segments, shared storage, leases and explicit physical/backend dispatch.
The [physical state input guide](architecture/CauchyStateInput.md) specifies
Euler-compatible tagged inputs, unit scales and physical reference states.
The [native LVR guide](architecture/CauchyLimitedVR.md) documents penalty
ownership, sensor ordering, halo phases and warm-state restart semantics.
The [static-solid body-forcing contract](architecture/CauchyBodyForcing.md)
defines cell-mean relaxation, derivative records and thermal integration limits.
The [static Cartesian domain contract](architecture/CartesianDomain.md) covers
admission, checkpoint geometry, output and live ownership redistribution.
The [moving immersed-wall contract](architecture/CartesianImmersedWall.md)
covers rigid bodies, adaptive Cartesian sizing and implicit stage masks.
The [Cartesian sweep storage contract](architecture/CartesianSweepStorage.md)
describes shared operators, precision choices and retained CUDA descriptors.
Native linear operators, Jacobian assembly, staged SGS and local ILU are described
in [Cauchy implicit operator contracts](architecture/CauchyImplicit.md).
The [Cauchy timing and Caliper guide](guides/cauchy_implicit_benchmarks.md) gives canonical CLI profiling usage and timeline conventions.
The [boundary convention guide](architecture/CauchyBoundary.md) distinguishes
Euler exterior targets, conservative gradient traces, viscous wall laws,
farfield switching and approximate implicit boundary derivatives.
The [compact geometry and cell-local PP contract](architecture/CauchyCompactGeometry.md)
describes canonical face incidence, center consumers, immutable placement and fused positivity.
The [derived-data migration guide](architecture/DerivedDataMigration.md) defines
FV geometry ownership, rebuild policies and live nonlinear-boundary redistribution.
The [Cauchy positivity policy](architecture/CauchyPositivity.md) specifies
thermal constraints, component scopes and preserved Euler repair ordering.
The [Cauchy output contract](architecture/CauchyOutput.md) defines centralized
history, console, manifest, checkpoint/visualization naming and exact-time
snapping and nonlinear checkpoints.
| Topic | Guide |
| --- | --- |
| Configuration publication, threading and native/Python library boundaries | [Configuration registration](architecture/Configuration.md) |
| Shared thermodynamics, chemistry workers, transport and RANS | [Shared Physics](architecture/Physics.md) |
| Mesh ownership, relation semantics, construction closure and ghost assembly | [Mesh connectivity and construction](architecture/MeshConnectivity.md) |
| Single-root integer topology and Morton/Hilbert codes | [Dyadic tree geometry](architecture/DyadicTree.md) |
| Adaptive Cartesian leaf mesh, split faces and CPU FV views | [Cartesian tree mesh](architecture/CartesianTreeMesh.md) |
| Distributed wall archives, passive sources, construction cuts and material wall search | [Cartesian construction](guides/cartesian_construction.md) |
| Independent analytic size fields and conservative region queries | [Analytic sizing](architecture/AnalyticSizing.md) |
| Bare-BC CGNS selection and distributed surface ownership | [Boundary geometry](architecture/BoundaryGeometry.md) |
| Root-frame polynomial moments and derivative transforms | [Cartesian polynomial arithmetic](architecture/CartesianPolynomial.md) |
| Shared FV plan, arithmetic Cartesian metrics and retained typed reads | [Cartesian finite-volume metric access](architecture/CartesianFiniteVolume.md) |
| Shared Cartesian GG/LS/GGMP, modal conversion and gradient limiting | [Cartesian gradients](architecture/CartesianGradients.md) |
| Uniform arithmetic and stored-prefix sampled-row layouts | [Quadrature layouts](architecture/QuadratureLayouts.md) |
| Cartesian face signatures and signed-axis template transforms | [Cartesian stencil templates](architecture/CartesianStencilTemplates.md) |
| Compact tree archives, BG holes and reusable posed VTKHDF | [Tree and posed mesh output](guides/tree_mesh_output.md) |
| P1 simplex predicates, clipping and union-cover certificates | [P1 geometry queries](architecture/P1GeometryQueries.md) |
| Original mapped P1 volume regularity and outer enclosures | [Mapped P1 geometry](architecture/MappedP1Geometry.md) |
| Original P1 patch boundaries and box coverage | [P1 volume coverage](architecture/P1VolumeCoverage.md) |
| Exact boundary parity and bounded distributed nearest queries | [Prepared boundary queries](architecture/PreparedBoundaryQueries.md) |
| Distributed wall-proximity size caps and collective adaptation refresh | [Prepared wall sizing](architecture/PreparedWallSizing.md) |
| Prepared wall contacts, whole-cell holes and selected patch support | [Prepared Cartesian wall](architecture/PreparedCartesianWall.md) |
| Distributed FG material fields, BG moderation and certified hole masks | [CPU tree overset assembly](architecture/TreeOverset.md) |
| Explicit communication policy in owned mesh preparation | [Mesh preparation policy](architecture/MeshPreparationPolicy.md) |
| Owned construction API and mesh access examples | [Native mesh construction](architecture/NativeMesh.md) |
| Shared Runtime arrays, placement, access and transfers | [Runtime Array](architecture/ArrayRuntime.md) |
| Fixed-record setup request/reply routing | [Sparse batch exchange](architecture/SparseBatchExchange.md) |
| Historical Array/ParArray interface | [Legacy Array infrastructure](architecture/array_infrastructure.md) |
| Runtime ordering and lifetime responsibilities | [Runtime caller contract](architecture/RuntimeCallerContract.md) |
| Non-owning allocation names and memory snapshots | [Allocation diagnostics](architecture/AllocationDiagnostics.md) |
| Optional single-device AMG provider | [AmgX source build](guides/amgx.md) |
| Optional submission-time dependency checking | [Checked eager execution](architecture/CheckedExecution.md) |
| Native field algebra | [Native DOF algebra](architecture/NativeDofAlgebra.md) |
| Native multigrid cycles | [FAS ownership, transfer and callback contracts](architecture/FAS.md) |
| Coupled time equations | [Native DITR equations and callback contracts](architecture/DITR.md) |
| Native block matrices and local factors | [Native block algebra](architecture/NativeBlockAlgebra.md) |
| Explicit device pack/MPI/unpack and overlap | [Device-packed transfer](architecture/DevicePackedTransfer.md) |
| Optional stream-ordered NCCL payloads and caller ordering | [NCCL transfers](architecture/NCCLTransfer.md) |
| Resident CUDA Jacobi/WBAP, placements and caller ordering | [Device reconstruction](architecture/DeviceReconstruction.md) |
| Native CPU FV/VR, explicit WBAP and boundary point interfaces | [FV and interface facilities](architecture/FVFacility.md) |
| Common geometry/time/ownership route for surface and CPU volume sampling | [Distributed donor points](architecture/DonorPointRoute.md) |
| Shared PP/RHS quadrature, cache placement and direct evaluation | [Quadrature and basis ownership](architecture/QuadratureBasis.md) |
| CPU reconstruction operation profiles and storage accounting | [Reconstruction capabilities](architecture/ReconstructionCapabilities.md) |
| Reusable element projection and distributed surface location | [Surface geometry and location](architecture/SurfaceLocation.md) |
| Entity-associated fields and migration layouts | [EntityField](architecture/EntityField.md) |
| Physical table formats, strides and local dense adapters | [Physical Array layouts](architecture/PhysicalArrayLayouts.md) |
| Python Cauchy logical-state, FV and linear operator composition | [Python Cauchy operators](guides/python_cauchy_operators.md) |
| Canonical and compatibility source paths | [Source organization](architecture/source_organization.md) |
| Cauchy CPU kernel ownership, layout and read/write effects | [Kernel I/O contracts](architecture/CauchyKernelContracts.md) |
| Zone-selectable equilibrium shear and heating for SA and SST | [Cauchy RANS wall functions](guides/cauchy_rans_wall_functions.md) |
| OpenMP policy, worker ownership and mesh preprocessing | [CPU threading](architecture/CPUThreading.md) |
| Mesh Python access and operations | [Python mesh guide](guides/python_geom_guide.md) |

## Core Modules

| Module     | Directory    | Description                                              |
|------------|-------------|----------------------------------------------------------|
| **DNDS**   | `src/DNDS`  | MPI arrays, serialization (JSON, HDF5), profiling, CUDA  |
| **Geom**   | `src/Geom`  | Unstructured mesh, CGNS I/O, partitioning (Metis/ParMetis) |
| **CFV**    | `src/CFV`   | Compact Finite Volume, variational reconstruction        |
| **Physics** | `src/Physics` | Shared thermodynamics, transport, chemistry and RANS kernels |
| **Cauchy** | `src/Cauchy` | Native FV solver, domain orchestration and implicit operators |
| **Euler**  | `src/Euler` | Compressible Navier-Stokes solvers (2D/3D, SA, k-omega)  |
| **EulerP** | `src/EulerP`| Legacy-experimental evaluator with CUDA GPU support      |
| **Solver** | `src/Solver`| ODE integrators, Krylov solvers (GMRES, PCG), AggregationAMG |

## Quick Start

```sh
# 1. Build external dependencies
git submodule update --init --recursive --depth=1
python3.12 -m venv venv && source venv/bin/activate
pip install -r external/cfd_externals/requirements.txt
cd external/cfd_externals && CC=mpicc CXX=mpicxx python cfd_externals_build.py && cd ../..
bash scripts/install_python_deps.sh

# 2. Build C++ solvers
cmake --preset release-test
cmake --build build -t euler -j32

# 3. Install Python package (editable)
CC=mpicc CXX=mpicxx CMAKE_BUILD_PARALLEL_LEVEL=32 pip install -e .

# 4. Run tests
ctest --test-dir build -R dnds_ --output-on-failure   # C++
pytest test/DNDS/test_basic.py -v                      # Python

# 5. Build and serve documentation
cmake --build build -t serve-docs
```

> **See also:** @ref building for the complete build guide (CMake presets,
> Python editable installs, external dependencies, and common issues).

## C++ API (Doxygen)

The Sphinx C++ API pages provide namespace outlines and key class documentation
via Breathe. For the full Doxygen HTML documentation with interactive
**call graphs**, **class inheritance diagrams**, and **include dependency graphs**,
build and serve the Doxygen output separately:

```sh
cmake --build build -t serve-doxygen
```

Once built, the full Doxygen reference is at
<a href="doxygen/index.html">Doxygen C++ API Reference</a> within the same site.

```{toctree}
:maxdepth: 2
:caption: Contents

/sphinx/guides
/sphinx/solver-guide
/sphinx/architecture
/sphinx/theory
/sphinx/tests
/sphinx/dev
/sphinx/api_cpp
/sphinx/api_python
/sphinx/presentations
```
