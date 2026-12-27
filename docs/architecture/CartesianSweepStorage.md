# Cartesian reconstruction storage and execution

Cartesian reconstruction keeps its cell-center, half-side-scaled Taylor basis
and shared geometric template bank. The retained topology determines each
stencil signature. Metrics, basis values, inverses and face matrices remain
shared. The 3D sweep can retain compact integer addresses into the bank.

## Shared sweep tables

Sweep preparation interns the requested pairs of raw stencil signature and
logical level. Each pair holds its face operators in the root-frame basis.
The temporary representative-cell map is discarded after preparation.

| Storage setting | Shared numerical payload |
| --- | --- |
| Precomputed | Completed inverse-times-coupling, mean and boundary-injection maps |
| Raw | Couplings and source maps, with a separate filtered local inverse |
| Packed raw B or inverse | Independently selected FP32 payloads; source maps retain FP64 |
| FP32 precomputed placement | FP32 rounding of the completed maps, including source maps |
| Triangular inverse | Symmetry-checked packed triangle for raw storage |

Requested row padding and allocation alignment apply to these shared arrays.
The original FP64 bank remains available to operations that need raw linear
actions, diagnostics or secondary reconstruction. Storage scales with the
represented class/level palette and polynomial degree, not the number of
cells sharing a class. The palette can grow as new classes, levels or boundary
weight classes appear; the storage report exposes those costs.

One immutable launch descriptor per placed plan points into the retained
metric, bank, sweep, basis and scheduling arrays. Placement publishes it once.
Replacing shared metrics rebuilds the descriptor even when numerical identity
is unchanged, because allocation addresses may differ. Each execution retains
the owning plan and read leases through completion. There is no per-sweep
descriptor upload or allocation.

## 3D sweep addressing

For P2 and P3 with explicit CSR activity, the discovery pass also resolves
one 32-bit code per owned numerical row and one byte per oriented incidence.
Nonnegative codes select a shared signature and level, which provide the
first face-map row and the original bank entry. The byte selects the face
within that group in material slot order. Code −1 marks an inactive stage
slot and −2−k selects immersed row k. The existing active-incidence offsets
address the byte array. A uniform rank with identical face order uses one
six-slot permutation and omits both per-row and incidence storage. Plans
outside the compact index range retain on-demand selection.

The storage report includes `Cartesian/sweepRoute`, `Cartesian/sweepOrdinals`
and `Cartesian/sweepDirectory` for mixed plans. These addresses belong to
one immutable activity, mesh and coefficient publication. Rebuilding a stage
with different connectivity also rebuilds its addresses. Current mean and
modal fields, wall data and limiter weights remain execution operands.

On CUDA, the five-component FP64 Jacobi worker assigns a warp to an
eligible interior row with nine or nineteen modes. A neighbor can be on a
different level. A separate warp handles each immersed row, sharing its
raw right-hand side across modes before applying the constrained inverse.
The full-region launch traverses the sparse immersed table. Core and halo
launches filter their own selection. Physical and interface boundaries,
self images and target-only wall copies use the generic worker. All read
the same input iterate and use one failure status before commit.
The zero-weight penalty bypass precedes every neighbor and matrix read.
Ordered sweeps, noncompact fields and raw or quantized operators keep their
existing arithmetic and dispatch. Ordinary host rows use geometric
selection. An immersed row uses its raw stencil and can reuse cached
face ordinals on either backend.

## Arithmetic profiles

CPU execution uses FP64 arithmetic; explicitly packed raw storage still
rounds the selected operands. CUDA selectors use their named arithmetic and
launch structure: scalar/general FP64, cooperative V2, staged asynchronous
paths and the configured reduced-precision comparison kernels. Tensor paths
require both suitable hardware and a suitable compiled device image.
Asynchronous-copy selectors require an sm80-or-newer image.

The same baseline restrictions apply: reduced comparison profiles require
the supported modal/component shape, ordered SOR uses its ordered FP64 path,
and limited reconstruction uses the admitted FP64/V2/FP64-pipelined paths.
Unsupported selectors throw before writes rather than silently substituting
another numerical method. Optional build flags still determine which
comparison profiles exist.

Quantization of precomputed maps is distinct from rounding raw B or the
inverse. Those choices need not produce identical iterates. Independent
physical-coordinate operator tests cover each admitted storage/arithmetic
contract rather than treating one rounded implementation as the reference
for another.

## Radial weighting

The optional two-dimensional CFV axisymmetric rule weights physical integrals
by the physical y coordinate. Its radius-dependent local systems do not have
a finite radius-to-cell-size palette. They use bounded worker-local scratch
to assemble and filter the current operator; CUDA cooperative paths use
bounded shared scratch before the same requested arithmetic stage.
No radius-indexed bank or persistent per-cell inverse is created.

The small filtered inverse has explicit finite-input and convergence checks,
bounded work and strict singular-value cutoffs. Setup validation is not a
proof of device convergence: runtime assembly also checks success before
using the result. This CFV capability does not introduce axisymmetric
equation/source physics into Cauchy, whose baseline has no such model.
