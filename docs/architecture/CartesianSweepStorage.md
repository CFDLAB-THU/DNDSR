# Cartesian reconstruction storage and execution

Cartesian reconstruction keeps its cell-center, half-side-scaled Taylor basis
and shared geometric template bank. A cell derives its stencil signature from
the retained topology at use time. No persistent per-cell metric, basis,
inverse or template-ID array is added.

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
