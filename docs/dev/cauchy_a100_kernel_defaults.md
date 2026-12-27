# Automatic A100 kernel selection

CUDA operator placement resolves `auto` selectors once, using the actual
device and equation/reconstruction shape. CPU arithmetic and scheduling are
unchanged. Kernel launches perform no hardware-name queries or tuning.

For the measured combined AoS, 3D P3 flow5 profile with quadrature order at most
five, A100 defaults are:

| Operator | Automatic selection |
| --- | --- |
| Modal RHS | FP64 defaults to `ctaSegments` with segmented reduction when no measured face-kernel preset matches |
| VR Jacobi | `fp64V2`, one warp per cell for 3D P3, FP64 MMA on compact full-inverse or precomputed tables |
| Polynomial PP | Warp per cell, 512 threads per block |
| Diagonal inverse | `guardedLU`, retaining the condition guard and filtered SVD fallback |
| Linear Jacobi | Existing thread-per-cell, compact matrix storage |

For coupled AoS **3D SA P2/Q3**, the A100 preset selects 512-thread
polynomial PP and a 256-thread FP64 RHS block. It leaves the mapping and
grid selection to the existing RHS resolver, including its periodic presets.
The block default does not override explicit block sizes, face-thread mapping,
double buffering, row hoisting, custom reductions or reduced arithmetic.
Direct-P1 launch geometry is unchanged. The hardware families sharing the
A100 preset inherit these shape choices; this is not a performance guarantee
on every device or mesh.

Cauchy selects `fp64V2` for A100-family combined AoS polynomial relaxation.
The RHS preset registry and VR use the same device-name classifier. Each
operator also checks its own shape and configuration requirements. CFV
selects the mapping from the **placed** tables. For C4–7, M2/M3 use eight
SIMT lanes per cell. M5/M9/M19 use one warp per cell. M5 with FP32 raw B
uses SIMT for C4–6 and MMA for C7. Limited M5/C6 also selects SIMT for
precomputed and FP64 raw matrices. The remaining M5 cases and all M9/M19
cases use FP64 MMA when the device supports it. M5 precomputed MMA uses
64 threads per block, the other presets use 128. The existing
`numerics.cfv.cudaSweep` settings override launch dimensions.

General FP64 covers arbitrary component widths, padded storage, a triangular
inverse, and limited sweeps at M2/M3. `fp64V2SIMT` and `fp64V2MMA` force
the compact optimized routes and report unsupported shapes. B and inverse
storage precisions remain independent. The legacy pipeline and comparison
selectors require a build with `DNDS_CFV_CUDA_ENABLE_V1_KERNELS=ON`.

`execution.kernels.rhsMapping`, `rhsReduction`,
and `polynomialPPThreads` override their respective automatic choices. Existing
`DNDS_CAUCHY_CUDA_MODAL_PP_*` environment overrides still take precedence.
`implicit.linear.cudaDiagonalInverse` accepts explicit `batchedSVD` or
`guardedLU`; `auto` selects guarded LU on A100 and batched SVD elsewhere.

## Compressible optimization coverage

For coupled, perfect-gas AoS fields, the CUDA gradient reconstruction and
WBAP limiter have fixed-width paths for five, six and seven components.
Compact rows can also use a fixed memory pitch. The shared finite-volume
face-neighbor table serves gradient, VR and LVR stencils when requested.
Perfect-gas gradient WBAP defaults to matrix-free transformations. CUDA
prepares its characteristic tuple inside WBAP, including the eligible fused
WBAP–Barth–PP route; CPU retains the compact preparation pass. The
[gradient dispatch diagram](../architecture/CauchyDispatch.md#direct-gradients-and-limiters)
records the supported widths, fusion conditions and optional inverse check.
The A100 modal benchmark (Plan 61-6) separately timed face evaluation
(`face_ms`) and the flux RHS (`rhs_ms`). The latter clears numerical status,
evaluates the faces, gathers into cell residuals and reduces status. The Orion
benchmarks (Plans 62-8/9) timed complete nonlinear updates.

| Compressible state | A100 modal flux RHS coverage | Orion update coverage |
| --- | --- | --- |
| Flow5, five conservative variables | 18 periodic profiles plus three extrapolation-boundary controls. The selected face mapping varies with shape. | Shared gradient and flux code. The separate 3D P3 preset also selects 512-thread polynomial positivity limiting. |
| Flow5 + SA, six variables | 18 periodic profiles. All selected one thread per face with face-row addresses loaded before the quadrature loop. | Timed end to end with SA-IDDES, direct P1 and P2/Q3. The 256-thread RHS and 512-thread polynomial positivity defaults are specific to eligible 3D SA P2/Q3. |
| Flow5 + SST, seven variables | 18 periodic profiles. All selected the same face-thread strategy as SA. | Shared gradient and flux code. The Orion measurements provide no complete-update timing for compressible SST. |

Across the 18 periodic SA profiles the median speedup over the fastest
segmented CTA for the same profile was **1.90× for the flux RHS** and
**1.93× for face evaluation alone**. Each comparison uses the corresponding
timer for both launches. Reconstruction, volume sources, Jacobian assembly
and the linear solve fall outside both timers.

In the periodic tests, automated selection matches the equation, dimension,
polynomial modes, face rule and face-point count. The measured presets
require one rank, fixed geometry, viscous Roe_M1 and other eligibility checks.
An Orion wall case with a rotated flux uses separate dispatch. For automatic
compressible FP64, unmatched modal cases use CTA segments and direct P1 uses
one thread per face. Explicit modal mapping settings take precedence.
[Preset registry and fallback](../../src/Cauchy/Config/CUDARHSKernelSelector.cpp) ·
[Eligibility checks](../../src/Cauchy/Discretization/FiniteVolume_RHSQueued.cpp) ·
[Gradient specializations](../../src/CFV/Operators/CUDA/GradientKernels_CUDA.cu) ·
[SA-specific launch controls](../../src/Cauchy/Config/CUDAKernelDefaults.cpp).

### Separate ACM routing

Reduced-precision compressible flow5 comparisons use thread mapping. ACM/SST P2/Q3 in
3D on A100 uses CTA segments for modal FP64 face flux. P3 with face rule
order at least two retains CTA segments. Direct-gradient and mean face
states use the face-thread route.

On the 3D DoubleEllipse ACM/SST P3 benchmark (six components, 128
threads), the face-thread and CTA-segment kernels took 30.95 and
20.78 ms per update at Q3, and 70.37 and 38.87 ms at Q5. These are
face-flux kernel times. For assembled ACM/SST matrices,
`execution.kernels.acmSSTScalarJacobian` enables the interior scalar-column
optimization. Set it to false for full-row reference assembly.

`FiniteVolume::Settings()` on the placed plan exposes its concrete spatial
choices. The canonical input/resolved configuration retains the requested
`auto` intent; archived explicit benchmark configurations remain reproducible.
Already-running processes keep their original executable and configuration.

Fresh builds with `DNDS_USE_CUDA=ON` also default `DNDS_DIST_MT_USE_OMP=ON`.
An explicit cache value, including OFF, is preserved. Existing build caches do
not change implicitly. This controls CPU setup/host-kernel compilation; CUDA
kernels do not execute OpenMP threads.

## Plan 61-6 RHS source contract

The FP64 CTA-segment catalog uses one shared quadrature-point arithmetic body.
It supports only combined calorically perfect-gas flow5,
flow5+SA and flow5+2EQ, with no species or chemical source. The immutable
`RHSKernelParameters` must be validated before device publication; mixtures
cannot enter this profile by supplying another component width.

The host boundary projects combined AoS mean/incoming/output rows to static
5/6/7 extents and polynomial rows to C*M extents for M=2/5/9 in 2D and
M=3/9/19 in 3D. M=0 denotes non-VR constant/direct-gradient evaluation. Actual
field rows must be compact; padded input rows are rejected by the wrapper.
Direct-gradient and primitive-gradient views retain their appropriate fixed
widths. The typed views reach numerical leaves and shared staging without
decaying to a generic Array view. Dimension also specializes the derivative
arithmetic and indexing. Optional viscous inputs select a typed role on the
host, without another instantiation axis or an input copy.

One manifest generates the CUDA shape catalog in the build directory. Block
width remains a runtime control. The private common
body and CMake generator dependency contract are documented in
[kernel contracts](../architecture/CauchyKernelContracts.md#cuda-rhs-shape-catalog).
The generated units use a register cap compatible with 512 threads.
Five-component 3D P2/P3 segmented launches at exactly 128 threads
use a separate compilation unit with a 128-thread bound and up to
255 registers per thread for both Cartesian and unstructured geometry.
Reduced-precision comparison units have their own compilation settings.
Cooperative reductions stay deterministic and retain complete-face selection,
tail-lane/barrier and scheduled-lifetime contracts. Polynomial PP retains its
runtime shape dispatch and numerical policy.
