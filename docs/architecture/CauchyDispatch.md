# Cauchy numerical operator dispatch

Start with the [nonlinear loop and spatial schedule](CauchyIteration.md).
The diagrams here expand the numerical operators reached during an implicit
update, from boundary preparation to the mean linear solve. Their host wrappers
select physics, validate layout and submit CPU or CUDA work.
In the graphs, **R** denotes a runtime selection, **S** denotes a compiled
template instantiation, **DYN** denotes runtime shape, and **FIXED** denotes
handwritten fixed-width arithmetic. The angle brackets show template arguments.
Deduced view types are omitted where the diagram gives their shape separately.

`C` is equation width, `D` is spatial dimension, and `M` counts nonconstant
polynomial modes. `Form` is `MeanOnly`, `DirectGradient`, or `Modal`.
The overlapping widths of ACM and compressible states carry distinct physics
tags. A compact table projection uses `FixedRows<W,W>` after checking the
physical pitch. The typical widths are `C` for the mean, `C*D` for a gradient,
and `C*M` for modal coefficients.

| Follow an iteration | Operator diagrams |
| --- | --- |
| Prepare spatial operands | [Boundary traces](#boundary-traces) · [Auxiliary quantities](#auxiliary-quantities) · [Direct gradients and limiters](#direct-gradients-and-limiters) |
| Reconstruct face states | [LVR gate and target](#lvr-gate-and-target) · [VR sweep](#variational-reconstruction-sweep) · [Modal limiter, positivity and overlay](#modal-limiter-positivity-and-overlay) |
| Assemble the spatial residual | [CPU flux](#cpu-flux-rhs) · [CUDA flux](#cuda-flux-rhs) · [CUDA mapping](#cuda-face-mapping-selection) · [Riemann solver](#compressible-riemann-solver-at-a-face-point) · [CPU source](#cpu-volume-source) · [CUDA source](#cuda-volume-source) |
| Form and solve the stage equation | [Defect and norms](#stage-defect-and-norms) · [CPU Jacobian](#cpu-flux-jacobian) · [CUDA Jacobian](#cuda-flux-jacobian) · [Mean linear solve](#mean-linear-solve) · [Matrix action and inverse](#matrix-action-and-diagonal-inverse) · [Pseudo-time and increment protection](#pseudo-time-and-increment-protection) |
| Coordinate nested work | [Polynomial FAS](#polynomial-fas-correction) · [Halos and global reductions](#halo-and-reduction-backends) |

## Boundary traces

```mermaid
flowchart TD
    A["SubmitBoundaryValues"] --> T{"Requested target"}
    T -->|quadrature or conservative gradient center| C["Build conservative boundary traces"]
    T -->|primitive gradient center| P["Build primitive boundary rows"]
    C --> CPU["CPU::FillBoundaryTraces<br/>equation evaluator or per-worker scratch"]
    C --> GPU["CUDA::FillBoundaryTraces<br/>prepared device conditions and optional incoming rows"]
    P --> Pr["CPU / CUDA::FillPrimitiveBoundary"]
    CPU & GPU --> BC{"Boundary kind at point"}
    BC -->|physical| Phys["Evaluate prescribed, characteristic, slip or wall condition<br/>for the requested trace convention"]
    BC -->|interface| Packet["Read the published receiver packet at the matching point"]
```

The mean-gradient path requests face-center rows. VR can request quadrature
rows from means or the current polynomial. Interface correspondence and
transfer are established before these kernels consume the packet.
[CPU submissions](../../src/Cauchy/Discretization/FiniteVolume_BoundaryHostQueued.cpp) · [CUDA submissions](../../src/Cauchy/Discretization/FiniteVolume_BoundaryQueued.cpp) · [Boundary conventions](CauchyBoundary.md).

## Auxiliary quantities

```mermaid
flowchart TD
    A["AuxiliaryValues requested for this evaluation"] --> G{"Uses DES dissipation<br/>or two-equation RANS?"}
    G -->|yes| Grad["Prepare physical mean gradients and required halo values"]
    G -->|no| Start["BeginAuxValues with available means and traces"]
    Grad --> Start
    Start --> M["PrepareAuxiliaryMeans<br/>requested thermodynamics, turbulent viscosity and shielding"]
    M --> F["PrepareAuxiliaryFaces<br/>requested wave speeds, jumps and pressure extrema"]
    F --> C["ReduceAuxiliaryCells<br/>spectral sums and cell stencil quantities"]
    C --> Ready["Finish and publish the auxiliary data for these means and boundary inputs"]
```

The CPU implementation selects an equation evaluator and worker scratch as
needed. The CUDA route queues the same three named operations on device
tables. The requested outputs determine the work in each pass. Independent
face/cell subsets can be submitted while an interface or mean halo is pending.
[Preparation and CPU kernels](../../src/Cauchy/Discretization/FiniteVolume_AuxiliaryPreparation.cpp) · [CUDA submission](../../src/Cauchy/Discretization/FiniteVolume_AuxiliaryQueued.cpp).

## Direct gradients and limiters

```mermaid
flowchart TD
    G["Prepared Green–Gauss, least-squares or GGMP weights"] --> GB{"CUDA ACM, coupled width 4–6,<br/>prepared P1 with Barth?"}
    GB -->|yes| FB["GradientPlan::EvaluateBarth<br/>one thread per cell, 256 threads per block"]
    GB -->|no| B{"GradientPlan::Evaluate backend"}
    B -->|CPU| H["Evaluate gradient rows through the host plan"]
    B -->|CUDA| D["EvaluateRows for widths 4–7; otherwise EvaluateRowsDynamic<br/>compact pitch enables fixed-row addressing"]
    H & D --> R["Raw physical gradient"]
    R --> Aux["Unmodified gradient for requesting auxiliaries or centered source derivative"]
    FB --> Aux
    R --> L{"Prepared P1 limiter"}
    L -->|none| Pass["Use raw slopes"]
    L -->|Barth| Barth["SubmitGradientLimiter with Barth clipping"]
    L -->|WBAP or WBAP_Barth| Halo["Raw-gradient halo<br/>Core can run before completion; dependent rows wait"]
    Halo --> Fusion{"Eligible CUDA WBAP_Barth + PP?"}
    Fusion -->|yes| Fused["SubmitFusedGradient<br/>WBAP → Barth → PP in one kernel"]
    Fusion -->|no| C{"Characteristic representation"}
    C -->|matrix-free| MF["SubmitMatrixFreeGradient<br/>CPU: prepared compact tuple; CUDA: inline preparation"]
    C -->|dense or componentwise| W["SubmitCharacteristics for dense tables if needed<br/>GradientPlan::LimitWBAP3 per field and region"]
    MF & W --> Post{"WBAP_Barth selected?"}
    Post -->|yes| Barth
    Post -->|no| F["Prepared slopes"]
    Pass & Barth --> F
    FB --> F
    F --> PP["SubmitGradientPositivity if requested"]
    PP & Fused --> Consume["Direct P1 flux / LVR target and sensors / RANS P1 overlay"]
```

`numerics.gradientCharacteristics="auto"` selects matrix-free perfect-gas
transforms when supported; explicit `dense` keeps the forward/inverse matrices.
CUDA prepares the Roe tuple inside standalone or fused matrix-free WBAP, with
no separate face payload. CPU retains separate compact preparation. The
optional `characteristicFallbackCheck` is off by default on both routes;
physical-input and finite-value checks remain active. Modal WBAP retains its
own dense tables when required.

The fused CUDA route needs 3D, one combined field, `WBAP_Barth`, gradient
positivity and at most eight gradient points per cell. It supports perfect-gas
matrix-free flow5, SA and two-equation widths 5/6/7; the dense fusion covers
flow5 + SA. Other shapes use the separate limiter/PP schedule. The generic
CUDA `LimitRows<C>` route has static widths 1–7 and a dynamic wider route.
Final positivity/status reductions remain separate from the cell kernel.
ACM's producer-plus-Barth path is separate from that perfect-gas WBAP fusion.
It supports 2D/3D combined fields of width 4/5/6 and publishes both unlimited
and limited gradients. Raw-gradient exchanges required by SST and the limited
gradient's consumer exchange are unchanged. It uses no thermal PP and adds no
gradient exchange solely for Barth. CPU and unsupported selectors keep staged
production evaluation; the shared fused mathematical leaf also has a host
implementation for direct verification.
[Shared P1 schedule](../../src/Cauchy/Discretization/FiniteVolume_Evaluation.cpp) · [CUDA gradient kernels](../../src/CFV/Operators/CUDA/GradientKernels_CUDA.cu) · [Characteristics](../../src/Cauchy/Discretization/FiniteVolume_CharacteristicsQueued.cpp).

## LVR gate and target

```mermaid
flowchart TD
    G["LimitedVRWorkspace::Build with finalized P1 gradients"] --> P["PrepareLVRScalars + GradientPlan::ConvertToCoefficients<br/>cell sensors and full-width modal target"]
    P --> F["BuildLVRFaceSensors<br/>core then dependent when overlap is enabled"]
    F --> B["GatherLVRBranches into cell base and branch rows"]
    B --> S["BuildExtremumSeeds<br/>exchange branch data if pressure/contact correction needs it"]
    S --> Q{"Any neighbor layer passes?"}
    Q -->|yes| X["NeighborMaximum for nonterminal passes<br/>packed halo per pass; merge base at the configured layer"]
    X --> A["Terminal PublishNeighborMaximum<br/>combine gates, update history and publish cell alpha"]
    Q -->|no| P0["PublishLVRPenalty directly from local gates and history"]
    A --> V["SubmitReconstructionIterLimitedTo with alpha and target"]
    P0 --> V
```

The CPU/CUDA adapter selects the backend for scalar/target preparation, face
sensors, cell gather and penalty publication. CFV owns the stencil operations.
Zero configured layers bypass their propagation passes. The temporal settings
control which weak-gate data are recomputed or retained at an implicit stage.
Typed providers supply cell activity and either-parent boundary topology.
Targets use CFV's existing physical-gradient conversion, including the Cartesian
root transform and h/2 scaling. Inactive private targets and layer scratch are
initialized once when holes exist and then preserved; current scalars and gates
are neutral, while temporal history retains its held hole bytes. The physical
Cauchy LVR policy is compressible-only; active ACM requests reject explicitly.
[Gate build](../../src/Cauchy/Discretization/FiniteVolume_LimitedVRExecution.cpp) · [LVR definitions](CauchyLimitedVR.md).

## Variational reconstruction sweep

```mermaid
flowchart TD
    S["One configured VR iteration"] --> T{"Reconstruction solver"}
    T -->|reconstruction AMG| AMG["SubmitDefectCorrection on All rows"]
    T -->|relaxation| L{"LVR active?"}
    L -->|yes| In["SubmitReconstructionIterLimitedTo<br/>target + alpha"]
    L -->|no| Plain["SubmitReconstructionIterTo"]
    In & Plain --> B{"Placed sweep kernel"}
    B -->|CPU| CPU["CFV host reconstruction sweep"]
    B -->|general CUDA FP64| Gen["General limited or unlimited FP64 sweep"]
    B -->|CUDA fp64V2 family| Check{"Supported C, M, layout,<br/>inverse and target?"}
    Check -->|auto fallback| Gen
    Check -->|forced and incompatible| Err["Report unsupported configuration"]
    Check -->|eligible| Map["DispatchV2 by M and C<br/>SIMT team or warp; FP64 MMA where selected"]
    Map --> Store["StorageRoute: precomputed, raw FP64 or raw FP32 B"]
    AMG & CPU & Gen & Store --> Commit["Optional reconstruction norm → SubmitCommitReconstruction"]
```

Auto V2 requires compact tables, a supported mode count and a full inverse.
Limited V2 needs at least five modes. Two/three-mode unlimited shapes use
SIMT teams. Wider shapes use warp SIMT or FP64 tensor instructions according
to the placed tables, hardware and explicit selector. An ordinary relaxation
sweep can split core and dependent rows. Reconstruction AMG uses an unsplit
operator. [V2 dispatch](../../src/CFV/Operators/CUDA/ReconstructionSweepV2.cu) · [Storage and launch](../../src/CFV/Operators/CUDA/ReconstructionSweepV2.cuh) · [Device presets](../dev/cauchy_a100_kernel_defaults.md).

## Modal limiter, positivity and overlay

```mermaid
flowchart TD
    A["Warm coefficients after VR"] --> Q{"Conventional modal WBAP?"}
    Q -->|yes| W["For each order, highest to lowest:<br/>halo → SubmitLimiterWBAP_3OrderTo → SubmitCommitReconstruction"]
    Q -->|no| B{"Polynomial positivity enabled?"}
    W --> B
    B -->|CPU| H["CPU::LimitPositiveModalCoefficients"]
    B -->|CUDA| D["CUDA::LimitPositiveModalCoefficients<br/>warp or block per cell, 128/256/512 threads"]
    D --> DF["CUDA::FinalizeModalPositivity"]
    B -->|disabled| O{"ransP1Overlay?"}
    H & DF --> O
    O -->|yes| G["SetLinearCoefficients on the RANS block<br/>use the appropriate flux or viscous gradient"]
    G --> X["Publish required coefficient halos"]
    O -->|no| X
```

LVR acts inside the sweep; conventional modal WBAP acts after the sweep.
Polynomial positivity scales a cell's nonconstant coefficients. The RANS
overlay subsequently replaces the RANS portion. A separately requested
unlimited viscous operand can read the warm coefficients.
When flux coefficients use distinct storage, the first modal PP pass can
initialize that storage directly from the warm coefficients. A preceding
conventional WBAP or a path without PP retains the explicit copy instead.
[Ordering](../../src/Cauchy/Discretization/FiniteVolume_Evaluation.cpp) · [Modal positivity dispatch](../../src/Cauchy/Discretization/FiniteVolume_PositivityQueued.cpp) · [CUDA launch](../../src/Cauchy/Discretization/CUDA/ModalPositivityKernels.cu).

## CPU flux RHS

`numerics.ransMeanFaceValues` selects cell-mean RANS scalars at interior
face traces in the CPU and CUDA RHS kernels. Flow and species reconstruction,
physical and interface exterior states, and reconstructed derivatives keep
their usual policies. With variational reconstruction, `ransP1Overlay`
can supply the RANS face gradients independently of the trace selection.
The viscous normal jump uses the selected traces.
Volume sources and their Jacobian policies keep their own inputs.

```mermaid
flowchart TD
    A["Workspace::SubmitRHS on CPU"] --> B{"Eligible flow5 and fixed leaf selected?"}
    B -->|yes| F["FIXED · CPU::EvaluateFlowFlux"]
    B -->|no| E["CPU::EvaluateEquationFlux → SelectFlux"]
    E --> Q{"R · compact host operands and catalog match"}
    Q -->|yes| S["S · EvaluateEquationFluxRows〈Model,Form,C,D,M〉"]
    Q -->|fallback or Generic policy| G["DYN · EvaluateEquationFluxRows〈Generic,Generic,-1,-1,-1〉"]
    S & G --> H["Face evaluation, then cell gather"]
```

The generated and generic equation routes share the row template.
`FixedFlow5` explicitly selects the eligible fixed leaf. `Auto` selects
it for enabled segment reconstruction positivity or for viscous flow with
a non-polynomial viscous gradient. Other eligible automatic and profiled
cases can use the generated equation route. `Generic` selects the dynamic
equation oracle. All use the same workspace and operator schedule.

[Workspace selection](../../src/Cauchy/Discretization/FiniteVolume_WorkspaceFactory.cpp) · [Host operands](../../src/Cauchy/Discretization/FiniteVolume_RHSHostQueued.cpp) · [Equation kernel selection](../../src/Cauchy/Discretization/CPU/FiniteVolumeRHSKernels_Equation.cpp).

## CUDA flux RHS

```mermaid
flowchart TD
    A["Workspace::SubmitDeviceRHS"] --> P{"R · physics, shape and launch policy"}
    P -->|perfect gas FP64| G["S · LaunchRHSShape〈C,M,D〉"]
    P -->|enabled reduced-precision profile| RP["LaunchComputeFluxFaces<br/>FP32 or FloatFloat polynomial, dissipation or flux leaf"]
    G --> GM{"R · selected mapping"}
    GM -->|face thread| GT["S · PerfectGasFluxFaceThreads〈C,M,D,Form〉"]
    GM -->|CTA segments| GC["S · PerfectGasFluxCTASegments〈C,M,D〉"]
    P -->|ACM catalog match| K["S · LaunchACMRHSShape〈C,M,D,Mapping〉"]
    P -->|other supported ACM form| AF["LaunchACMFaces〈C〉 by width"]
    K --> KM["S · LaunchACMMapping〈C,Mapping,Form〉"]
    KM -->|face thread| KT["S · ACMFluxFaceThreads〈C,Form,Fields,Output〉"]
    KM -->|CTA segments| KC["S · ACMFluxCTASegments〈C,Fields,Output〉"]
    GT & GC & KT & KC & AF & RP --> H["S · GatherFluxCellRows〈C〉"]
```

Perfect gas uses widths 5/6/7, ACM uses 4/5/6, and both cover 2D and 3D. ACM's projected
`Fields` encode modal or gradient row widths. A launch policy also controls
eligible arithmetic experiments and selects the CTA face package when required.

When overlap is enabled, the spatial evaluation submits the core flux and then adds volume sources to those same residual rows while coefficient halos are in flight. After halo completion it repeats the pair for halo-dependent cells. The unsplit evaluation does this once for all owned cells. Frame forces, turbulent and chemical sources, and any paired source derivative follow the selected cell order. Device source status is folded once after both regions have written their slots.

The CUDA ACM SST P2 face route (six components, nine modes, 3D) uses a
separately compiled register-rich specialization for 128-thread CTAs. It shares
the same point arithmetic and face integration implementation. Other thread
counts retain the ordinary catalog, whose register limit supports 512-thread
CTAs; the new specialization does not silently reduce a requested block size.
The distinct field-view type prevents device-link coalescing of the two register
limits and adds no fields, buffers or numerical control.

## CUDA face mapping selection

```mermaid
flowchart TD
    A["Place DeviceFluxData → ResolveRHSKernelLaunch"] --> First{"Nonmodal or first-order convection?"}
    First -->|yes| T["One thread per face; serial point reduction"]
    First -->|no| M{"Explicit mapping after family defaults?"}
    M -->|yes| X["Use requested thread or CTA segments"]
    M -->|no| H{"Explicit face-row hoisting?"}
    H -->|yes| T
    H -->|no| Reg{"Eligible measured FP64 profile?"}
    Reg -->|matched| Table["Lookup equation, boundary, C, M, D, Q and face-point count<br/>choose mapping, hoist, block and grid cap"]
    Reg -->|no match| F["FP64 → CTA segments<br/>reduced arithmetic → thread"]
    X & T & Table & F --> Launch["Resolve compatible overrides and prepare packages only for CTA<br/>launch face kernel, then GatherFluxCells"]
```

The compressible A100-family registry applies to the qualified viscous
Roe_M1 profiles. Eligibility includes fixed mesh, one rank, overlap off,
uniform face-point count and matching periodic or extrapolation boundaries.
Rotation, DES dissipation and pressure blending exclude that lookup. A
separate 3D SA P2/Q3 default can set the RHS block to 256. ACM resolves its
own mapping from its family, modes, quadrature, arithmetic and device.
[Eligibility and packages](../../src/Cauchy/Discretization/FiniteVolume_RHSQueued.cpp) · [Launch resolver](../../src/Cauchy/Config/CUDARHSKernelSelector.cpp) · [Family defaults](../../src/Cauchy/Config/CUDAKernelDefaults.cpp).

## Compressible Riemann solver at a face point

```mermaid
flowchart TD
    L["Construct left/right traces and requested mean or stencil inputs"] --> Coef["Flow dissipation scale: full upwind, constant, or DES shielding<br/>pressure-ratio recovery raises reduced scale toward one"]
    Coef --> R{"Rotation enabled and applicable?"}
    R -->|single direction| Base["Evaluate configured solver on the normal"]
    R -->|directional split| Rot["Evaluate main / secondary solvers on selected directions<br/>combine their weighted fluxes"]
    Base & Rot --> W{"Pressure shock flux and nonzero weight?"}
    W -->|LLF or HLLE| B["Blend flow5 toward the shock flux on the original normal"]
    W -->|none or weight zero| F["Flow5 convection"]
    B --> F
    L --> Sc["Appended RANS or species: scalar convective flux<br/>with the selected contact / transport speed"]
    F & Sc --> V["Add applicable viscous flux and integrate over the face"]
```

Direction and solver are runtime choices within the face kernel. The
perfect-gas catalog includes Rusanov/Roe variants, HLL, HLLE, HLLC,
HLLEP variants and the AUSM family. Wall-state selection happens before
flux evaluation. Dissipation scaling and the pressure shock-flux blend act on
the five flow components. The optional low-order positivity flux is a separate
output. [Solver catalog](../../src/Cauchy/Riemann/RiemannFlux.hpp) · [Pressure-ratio recovery and blending](../../src/Cauchy/Discretization/PressureFluxBlend.hpp) · [Face-point arithmetic](../../src/Cauchy/Discretization/CPU/FiniteVolumeRHSKernels_Equation_Impl.hxx).

## CPU volume source

```mermaid
flowchart TD
    A["Workspace::SubmitVolumeSource on CPU"] --> B{"R · physics and derivative request"}
    B -->|RHS only| R["S · EvaluateVolumeSourceRows〈true,false〉"]
    B -->|RHS and derivative| RD["S · EvaluateVolumeSourceRows〈true,true〉"]
    J["Quadrature derivative-only helper"] --> JR["S · EvaluateVolumeSourceRows〈false,true〉"]
    R & RD & JR --> P{"R · SelectSourcePointSampler"}
    P -->|supported compact shape| S["S · SampleCompactPoint〈C,D,M〉"]
    P -->|generic| G["DYN · SampleGenericPoint"]
    S & G --> I["Evaluate and integrate point sources in the cell"]
    C["Centered Jacobian policy"] --> JC["AssembleCenterSourceJacobianRows"]
```

The boolean template arguments select residual and derivative output.
Typed source geometry supplies arithmetic Cartesian metrics or existing stored
metrics below this schedule. Optional [solid body forcing](CauchyBodyForcing.md)
uses the cell mean and the borrowed Geom band record, independently of the
constitutive source quadrature. It also contributes to the low-order residual.
`rhsQuadrature` pairs the caller-owned integrated derivative with the
spatial rate that produced it. The centered chemistry derivative uses the
cell mean. The centered RANS derivative uses the physical mean gradient.
A modal RANS evaluation that also publishes the auxiliary data for a
centered Jacobian prepares the mean gradient before VR. LVR and SST
auxiliary preparation can consume the same gradient. Direct gradient RHS
shares its reconstruction with the centered derivative.
[CPU source wrapper](../../src/Cauchy/Discretization/FiniteVolume_SourceHostQueued.cpp) · [Source kernels](../../src/Cauchy/Discretization/CPU/FiniteVolumeSourceKernels.cpp).

## CUDA volume source

```mermaid
flowchart TD
    A["Workspace::SubmitDeviceVolumeSource"] --> R["AddRotationSource if the frame moves"]
    R --> Q{"Volume-source rows requested?"}
    Q -->|no| X["Return with flux and any frame term"]
    Q -->|constitutive or body forcing| P["Typed CUDA volume-source dispatch"]
    P --> M{"R · physics and equation width"}
    M -->|ACM| C["S · LaunchCells〈ACM,4–6〉"]
    M -->|perfect-gas| G["S · LaunchCells〈PerfectGas,5–7〉"]
    C & G --> D["S · LaunchCells〈Model,C,D〉"]
    D --> L["S · LaunchVolumeSourceCells〈Model,C,D,M〉"]
    L --> K["S · EvaluateVolumeSourceCells〈Model,C,D,M〉"]
```

A cell thread evaluates and integrates its volume points in order. The
requested source output is selected at runtime. `M=0` selects nonmodal work,
and 2D/3D modal P1–P3 use modes 2/5/9 and 3/9/19 respectively. Rotating-frame
source work uses its own `Rotation` kernel. [CUDA source wrapper](../../src/Cauchy/Discretization/FiniteVolume_SourceQueued.cpp) · [Source launch](../../src/Cauchy/Discretization/CUDA/FiniteVolumeSourceKernels.cu).

## CPU flux Jacobian

```mermaid
flowchart TD
    A["FiniteVolume::PrepareJacobian on CPU"] --> P{"R · equation family and Roe specialization"}
    P -->|ACM| K["CPU::PrepareACMFluxJacobian"]
    K --> KS["S · Assemble〈C=4/5/6〉 → ACM::AssembleRow〈C〉"]
    P -->|eligible compressible Flow5 Roe| F["FIXED · PrepareFlow5Jacobian → CPU::PrepareCompressibleFluxJacobian (FlowJacobianPreparation)"]
    P -->|compressible equation route| G["WithJacobianShape"]
    G -->|compact width 5/6/7| S["S · InitializeCompressibleFluxJacobianRows〈C〉 / PrepareCompressibleFluxJacobianRows〈C〉"]
    G -->|generic| X["DYN · same templates instantiated with C=0"]
```

The Flow5 Roe matrix specialization and the Flow5 RHS use independent
eligibility checks. Source derivatives contribute to the diagonal through
the centered or paired quadrature policy. Matrix preparation precedes
inversion, factorization and smoother setup.
[CPU Jacobian selection](../../src/Cauchy/Implicit/FiniteVolume_Jacobian.cpp) · [Fixed flow5 assembly](../../src/Cauchy/Implicit/FiniteVolume_PrepareJacobian.cpp).

## CUDA flux Jacobian

```mermaid
flowchart TD
    A["FiniteVolume::PrepareDeviceJacobian"] --> P{"R · equation family"}
    P -->|ACM| K["CUDA::PrepareACMFluxJacobian"]
    K --> Layout{"Compact AoS means and matrix blocks?"}
    Layout -->|yes| KF["Fixed width and pitch views"]
    Layout -->|no| KG["Generic padded views"]
    KF & KG --> KS["S · AssembleACMFluxJacobianRows〈C=4/5/6〉 → ACM::AssembleRow〈C〉"]
    P -->|compressible perfect gas| G["S · Freeze〈N=5/6/7〉"]
    G --> I["InitializePerfectGasFluxJacobianDiagonal"]
    I --> J["Apply paired or centered source derivative when active"]
    J --> F["S · AssemblePerfectGasFluxJacobianRows〈N,FullBlock,Roe〉"]
    F --> Q{"R · off-diagonal storage"}
    Q -->|assembled| B["S · AssembleFrozenJacobian → Assemble〈N〉"]
    Q -->|evaluated| V["Keep frozen data for matrix action"]
```

ACM uses assembled full blocks and shares `ACM::AssembleRow<C>` arithmetic
with the CPU backend. Its centered source contribution enters diagonal
assembly. CUDA SA reuses the flow continuity flux for passive-scalar columns;
SST retains its configured scalar-column selector. Only independent unrotated
interior neighbors use that shortcut; boundary and self-periodic compositions
retain the full observer. Centered perturbation size and scalar subtraction
order are unchanged. Moving-grid normal speed is evaluated once per face.
`FullBlock` and `Roe` are compile-time booleans for the CUDA
perfect-gas face kernel. See [implicit operator contracts](CauchyImplicit.md)
for ownership and numeric lifetimes. [CUDA Jacobian orchestration](../../src/Cauchy/Implicit/FiniteVolume_DeviceJacobian.cpp) · [Face-row specialization](../../src/Cauchy/Implicit/CUDA/FiniteVolumeJacobianKernels_Faces.cu).

## Stage defect and norms

```mermaid
flowchart TD
    A["NonlinearOperators"] --> D["SubmitDefect: integrated correction RHS<br/>and component norm contributions"]
    A --> E["SubmitEquation: volume-normalized time equation<br/>optionally emit the spatial rate"]
    D --> DB["CPU / CUDA::AssembleDefect"]
    E --> EB["CPU::AssembleEquationRows / CUDA::AssembleEquation"]
    DB & EB --> Mass{"Physical accumulation"}
    Mass -->|compressible| I["Identity mass; static widths 5/6/7"]
    Mass -->|ACM| ACM["Velocity / pressure mass; static widths 4/5/6<br/>pressure has zero physical mass"]
    Mass -->|other supported host width| Dyn["Runtime column count"]
    DB --> N["SubmitReduction → observe norms per domain"]
```

The defect uses the current FV residual, current means, stage history and
active-component selection. Norm observation supplies the stopping decision.
The reduced pressure-continuity constraint is additional for ACM.
[Time-row dispatch](../../src/Cauchy/Implicit/StageAssembly.hpp) · [Defect, equation and norm submissions](../../src/Cauchy/Implicit/NonlinearOperators.cpp).

## Mean linear solve

```mermaid
flowchart TD
    S["DofLinearSolver::Solve"] --> T{"implicit.linear.method"}
    T -->|gmres| GM["Apply matrix and preconditioner in GMRES<br/>provider = linear.preconditioner"]
    T -->|stationary| St["Iterate selected correction<br/>provider = linear.method"]
    GM & St --> P{"EffectiveLinearProvider and placement"}
    P -->|CPU jacobi / sgs| J["Block Jacobi or SGS row sweeps"]
    P -->|CPU ilu| ILU["Update ILU factors, apply triangular solves"]
    P -->|CPU amg| AMG["CPU algebraic multigrid"]
    P -->|CUDA jacobi| CJ["Queued Jacobi rows: thread or assembled component-group"]
    P -->|CUDA amgx| AX["LocalAMGPreconditioner::Update / Apply<br/>rank-local AmgX on the assembled matrix"]
```

GMRES uses the requested provider inside Krylov iterations. A stationary
provider follows its own fixed-count or residual stopping controls. Distributed
outer matrix actions retain the equation halo. The rank-local GPU V-cycle
acts on the owned block. By contrast, polynomial FAS at the **nonlinear**
level calls smoothers and coarse equations on separate polynomial levels.
[Provider rules](../../src/Cauchy/Config/LinearProvider.hpp) · [Solve and preconditioning](../../src/Cauchy/Implicit/LinearSolver.cpp) · [Rank-local AmgX](../../src/Cauchy/Implicit/LocalAMGPreconditioner.cpp).

## Matrix action and diagonal inverse

```mermaid
flowchart TD
    A["LinearProblemContext"] --> M{"Off-diagonal action"}
    M -->|assembled| B["Read stored neighbor blocks for matrix action or Jacobi"]
    M -->|evaluated| E["Apply frozen Jacobian face data on demand"]
    B & E --> R["Operate on All or Core / HaloDependent rows"]
    A --> I{"Diagonal inverse needed by the provider?"}
    I -->|CPU| H["CPU::InvertLinearDiagonal"]
    I -->|CUDA diagonal entries| X["InvertDiagonalEntries"]
    I -->|CUDA full block| C{"cudaDiagonalInverse"}
    C -->|guardedLU| G["InvertSmallBlocks with condition guard and fallback"]
    C -->|batchedSVD| V["PrepareDiagonalSVD → batched SVD → CompleteDiagonalSVD"]
```

The storage/physics checks precede dispatch. For example, GPU AmgX and
component-group Jacobi require assembled off-diagonal blocks. On eligible
A100-family devices the automatic inverse selector chooses guarded LU.
[Queued actions](../../src/Cauchy/Implicit/LinearProblem_Queued.cpp) · [Inverse preparation](../../src/Cauchy/Implicit/LinearProblem_Inverse.cpp).

## Pseudo-time and increment protection

```mermaid
flowchart TD
    T["PreparePseudoTime: spectral sum, volume, geometric scale, pseudo-CFL"] --> Q{"Physical accumulation"}
    Q -->|ACM| S["CPU / CUDA::PrepareSpectralPseudoTime"]
    Q -->|compressible| P["CPU / CUDA::PreparePseudoTime<br/>forecast admissibility when RHS positivity is enabled"]
    P -->|deferred alpha needs application| G["SubmitAgreedRHSAlpha<br/>adjust defect or inverse pseudo-time according to mode"]
    P -->|ready| J["PrepareJacobian → mean linear solve"]
    G & S --> J
    J --> A["ApplyCorrectionImpl → CPU / CUDA::ApplyCorrection<br/>selected components, relaxation and optional increment compression"]
    A --> C["Apply configured omega wall treatment / pressure gauge<br/>validate candidate then publish trial means"]
```

The reconstruction positivity factor scales subcell variation. RHS protection
acts before the mean solve; increment protection acts on its output. The
three statistics therefore have different meanings even within one nonlinear
iteration. [Pseudo-time and increment kernels](../../src/Cauchy/Implicit/NonlinearOperators_Positivity.cpp) · [Candidate validation and publication](../../src/Cauchy/Implicit/NonlinearSolver.cpp).

## Polynomial FAS correction

```mermaid
flowchart TD
    F["PolynomialMultigrid::ApplyCycle"] --> Bind["BindEquation; reuse a current finest rate when available"]
    Bind --> Plan["StateFASCycle::Apply or ApplySchedule"]
    Plan --> Pre["NonlinearSolver::CorrectOnce for configured pre-smoothing"]
    Pre --> Coarse["Evaluate level equation and restrict state / defect<br/>form coarse FAS right-hand side"]
    Coarse --> CC["Descend further or run configured coarsest smoother"]
    CC --> Post["Prolong correction, apply component selection and post-smooth"]
    Post --> Done["Return one nonlinear cycle and per-level correction counts"]
```

This illustrates the default descent/ascent. An explicit FAS operation schedule
supplies the visit order instead. Levels share the physical mesh and have
level-specific reconstruction, FV workspace and smoother controls. Each mean
linear solve used by a smoother follows its own linear provider settings.
The operations facade retains numerical activity and explicitly admits each
level's field space after checking cell order, placement and solid publication.
State/reference identity copies preserve hole bytes. Residual restriction and
correction prolongation instead write zero at holes before reading their
inputs. Correction combinations are neutral at holes; state additions preserve
them. These rules apply with selected components and with all components,
without changing the hierarchy or FAS controller.
[Hierarchy and callbacks](../../src/Cauchy/Multigrid/PolynomialMultigrid.cpp) · [FAS operations](../../src/Cauchy/Multigrid/PolynomialMultigridOperations.cpp).

## Cartesian spatial geometry

`PreparedDomainGeometry` retains either the existing unstructured owner or a
Cartesian cell space with its explicit physical-solid mask. The unstructured
specialization has no hole path. The common `FiniteVolume` constructor prepares
CFV metrics and gradient metadata, then publishes one numerical stencil. Its
typed visitors select stored or arithmetic kernels before loops and launches;
the existing `FiniteVolume::Execute` schedule remains shared.

The Cartesian spatial library profile is stationary, laminar ACM
or perfect gas with constant, direct-gradient or degree-one through degree-three
variational reconstruction and
`implicit.nIterCellSmoothScale=0`. CUDA currently admits FP64 thread
mapping, including an automatic choice of that mapping; explicit unsupported
CTA, precision, staging and row-hoisting requests reject before numerical
writes. Direct P1 uses the common physical-gradient, Barth/WBAP, characteristic
and positivity stages; both conservative and primitive laminar gradients use
the same flux implementation. Auxiliary gradients on inactive rows are zeroed
without reading their physical states. This Cauchy publication step leaves
CFV's general preserve-inactive-output contract unchanged, and skips all-active
plans using the existing owned-active count.

Modal consumers retain a typed `ReconstructionBasisRead` through execution.
CFV owns face-basis evaluation; Cauchy only associates the provider with its
concrete stencil. Cartesian reconstruction always retains 12/30 shared reference
face-patch classes in 2D/3D, with physical derivative scaling at evaluation.
The cache is independent of cell count and levels and is reported as
`Cartesian/referenceFaceBasis`. The basis is shared. The optional
[3D sweep addresses](CartesianSweepStorage.md) are separate from basis storage.
Cartesian volume quadrature uses a shared table per requested rule.
Arbitrary-point evaluation uses the same root-centered arithmetic.
Automatic Cartesian CUDA reconstruction selects the FP64 arithmetic kernel;
explicit unsupported precision and reconstruction AMG requests still reject.

Modal positivity combines typed face and volume sampling. It retains one
geometry descriptor per workspace on CUDA, not one record per cell. Holes are
excluded before physical-state or coefficient reads, contribute neutral
statistics, and preserve the destination coefficients. Reconstruction stopping
norms also exclude inactive rows before reading either coefficient field.
The shared halo, sweep, limiter, positivity and commit schedule is unchanged.

Cell/time/nonlinear library operators and P0 implicit preparation are available
through the same facades, along with compressible LVR and activity-aware
polynomial multigrid and optional cell-mean static-solid body forcing.
Cartesian RANS/chemistry sources, reconstruction AMG,
remaining numerical profiles, disconnected gauges and production
output/restart integration are separate unfinished capabilities.
Cartesian `Domain` evolution therefore rejects before numerical state setup.
This spatial profile does not establish a completed Cartesian solver.

Cartesian numerical parents preserve raw parent slots and remove solid
neighbors from numerical field access. A physical wall evaluates from its
active fluid side, including parent1. Cached-flux gather signs are relative
to that evaluation side. Only faces incident to active owned cells require
local flux work. A face with a ghost fluid parent and an owned hole parent
has no local residual consumer. Hole residual and auxiliary reduction rows
are zero; their geometric volumes stay positive.

Boundary-center rows use the CFV gradient packet order. Packet provenance
retains the current source mesh and solid publication, independently of
reconstruction degree or numerical placement. Replacing a solid mask invalidates
aliases even when field numbering is unchanged. Requested face order, rules and
packet rows are checked separately. The layout retains no second metrics plan.
Requested diagnostic snapshots are detached
caller-owned arrays, derived from compact source geometry. Optional boundary
integrals consume shared normal views without a Cartesian quadrature cache.

## Halo and reduction backends

```mermaid
flowchart TD
    W["Producer submitted on compute lane"] --> H["OperatorSchedule::BeginAfterCompute<br/>Runtime transfer binding on communication lane"]
    H --> O{"Overlap enabled?"}
    O -->|yes| C["Submit owned-only Core work"] --> Wait["Await transfer completion"] --> Dep["Submit HaloDependent rows"]
    O -->|no| AW["Await transfer completion → submit All rows"]
    V["Local component sums / extrema"] --> R{"Selected reduction backend"}
    R -->|MPI| MP["MPI reduction binding or host reduction"]
    R -->|NCCL| NC["Device reduction binding on CUDA buffers"]
    MP & NC --> Obs["Observe global result at its numerical decision boundary"]
```

The schedule decides *when* ghost values may be consumed. The bound runtime
provider implements the exchange. Domain residual norms use domain
communicators, whereas `AgreeTerminal` uses simulation-wide agreement. MPI
also appears in setup and control coordination. [OperatorSchedule](../../src/Cauchy/Core/OperatorSchedule.hpp) · [Numerical reductions](../../src/Cauchy/Core/NumericalReductions.cpp) · [NCCL transfer contract](NCCLTransfer.md).
