# Typed quadrature layouts

`CFV::QuadratureLayout` owns either the existing Runtime prefix array or a
uniform arithmetic descriptor. `Uniform(parents, pointsPerParent, device)`
stores only those counts and a placement tag. It creates no Runtime array,
prefix, cell metric, or per-parent allocation. The owner itself is a shared
constant-size object, while `UniformQuadratureView<Index>` is an allocation-free,
trivially copyable descriptor suitable for CPU and CUDA kernel arguments.

Setup rejects negative parent counts, nonpositive samples per parent (also for
zero parents), invalid placement, and a terminal product that does not fit
`Index`. The public owner uses `CFV::LocalIndex`; mesh and Cauchy local-index
widths do not relax that bound. Product checks precede multiplication. Tests
also instantiate 32-bit and 64-bit views independently of the configured width.

Both `UniformQuadratureView<Index>` and `StoredPrefixQuadratureView<Index>`
provide `Begin(row)`, `End(row)`, `ParentCount()`, `TotalSamples()`,
`RowSize(row)` and `Residency()`. Uniform offsets use integer arithmetic.
Stored offsets borrow a canonical nonnegative nondecreasing prefix, beginning
at zero and ending at a representable total; producing that prefix remains
the setup caller's responsibility. Typed acquisition checks contiguous
width-one storage but does not rescan all values. Row methods assume valid
row indices, as Runtime borrowed views do. Stored pointer operations must
execute where their allocation resides; uniform residency is an explicit
operator-placement contract even though its descriptor contains no pointer.

`AcquireRead(context)` retains the owner and, for stored layouts, its Runtime
read lease. `read.Visit(visitor)` selects a concrete layout type once, outside
the row or quadrature loop. Its visitor must return the same type for both
alternatives. Operators take the resulting typed view, so their inner loops
have no mesh-kind or layout-kind branch. A borrowed view does not extend its
read scope: retain the scope until asynchronous work has joined. Replacing
the original layout handle does not invalidate an acquired scope.

For the stored path, `Offsets()`, implicit conversion to the Runtime array,
`Read()`, `Write()`, `Layout()` and `RowCount()` retain their previous behavior.
In particular, `RowCount()` is **prefix length**, usually parent count plus
one; the default empty layout has a zero-length prefix. A one-element prefix
`[0]` also describes zero parents. New generic callers use `ParentCount()`.
Uniform layouts reject those legacy array operations explicitly instead of
materializing a prefix. `UniformView()` exposes the descriptor. `To(device,
context)` transfers stored arrays or updates the uniform placement descriptor;
`SetName` has no allocation to label on the uniform path.

`TypedSampledScalarRows<T, LayoutView>` and `MakeSampledScalarRows` combine flat
scalar storage with either typed layout. They preserve mutable/const sample
references, row spans, and explicit placement checks. The original
`SampledScalarRows<T>` raw-prefix aggregate remains unchanged so existing
aggregate callers retain their source contract. Scalar storage and prefix
storage are still owned by their enclosing read scopes.

The maintained `cfv_quadrature_layout` tests cover terminal bounds, default and
explicit empty layouts, stored compatibility, read lifetime, allocation
diagnostics, typed samples and placement errors. `cfv_quadrature_layout_cuda`
compares arithmetic and stored layouts in CUDA kernels for both index widths,
including empty parents and owner replacement with retained access. These
layout tests do not establish complete Cartesian FV/VR or solver parity.
