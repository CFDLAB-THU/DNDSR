#pragma once
#include "CFV/Detail/CellRegionRows.hpp"

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Math/LimitedVR.hpp"

namespace DNDS::Runtime
{
    class LocalCompute;
}

namespace DNDS::CFV
{
    /// Immutable face-incidence stencil for scalar LVR gates. No EOS, target
    /// construction, communication or retained iteration history is hidden here.
    /// Copies share immutable metadata buffers and the metric/mesh publication.
    /// Stored unstructured incidence and direct Cartesian split-face topology
    /// feed the same scalar arithmetic; Cartesian has no extra per-cell table.
    class LimitedVRPlan
    {
        FiniteVolumePlan _metrics;
        Geom::EntityWorkPartition _partition;
        Runtime::Array<index> _neighbors;
        Runtime::Array<std::uint8_t> _boundary;
        Detail::ReconstructionRegionRows _regionRows;
        Runtime::Array<real> _empty;
        explicit LimitedVRPlan(FiniteVolumePlan metrics)
            : _metrics(std::move(metrics)), _partition(_metrics.CellWorkPartition()),
              _regionRows(_partition, _metrics.NumCell(), _metrics.OversetRows()), _empty(Runtime::RowLayout::Dense(0, 0), _metrics.Device()) {}
        void ValidateRegion(ReconstructionRegion region) const;
        void ValidateSeeds(const FVField &, const FVField &, const Runtime::Array<real> &,
                           const FVField &, ReconstructionRegion) const;
        void ValidateMaximumInput(const FVField &, std::array<real, 4>, ReconstructionRegion) const;
        void ValidateMaximumOutput(const FVField &input, const FVField &output) const;
        template <class Kernel, class... Writes>
        void QueueMaximum(const Runtime::LocalCompute &, const FVField &,
                          ReconstructionRegion, OptionalRef<const Runtime::Array<real>>, unsigned, Kernel, Writes &&...) const;

    public:
        static LimitedVRPlan Prepare(FiniteVolumePlan metrics);
        Runtime::Device Device() const { return _metrics.Device(); }
        /// Place immutable incidence/selection buffers, sharing the supplied
        /// resident metric plan instead of allocating duplicate metric tables.
        LimitedVRPlan Placed(FiniteVolumePlan metrics, Runtime::ExecutionContext context) const;
        /// Mean scalars are [p,rho]; base gates [shock,contact,mean-contact
        /// support]. Previous is an owned table of [shock,contact] from the last
        /// RHS input. Output is [pressure seed,density seed,0]. Only v3 adds the
        /// density seed. Merge base gates after expanding each seed's own depth.
        /// No MPI: caller completes base/input halos before dependent/All work.
        void BuildExtremumSeeds(const FVField &meanScalars, const FVField &baseGates,
                                const Runtime::Array<real> &previous, FVField &output,
                                const LimitedVRSettings &settings, ReconstructionRegion region = ReconstructionRegion::All) const;
        /// Retained queued operator, shared by CPU inline/worker and CUDA.
        /// Core declares owned reads only; the caller orders any required halo.
        void BuildExtremumSeeds(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                const FVField &meanScalars, const FVField &baseGates,
                                const Runtime::Array<real> &previous, FVField &output,
                                const LimitedVRSettings &, ReconstructionRegion region = ReconstructionRegion::All) const;
        void BuildExtremumSeeds(const Runtime::LocalCompute &,
                                const FVField &meanScalars, const FVField &baseGates,
                                const Runtime::Array<real> &previous, FVField &output,
                                const LimitedVRSettings &, ReconstructionRegion region = ReconstructionRegion::All) const;
        /// One synchronous, out-of-place interior-face maximum round on three
        /// scalar gate columns. Inactive columns copy unchanged. Correction
        /// seeds exclude boundary-adjacent receivers; extra shock layers do not.
        /// Saturation filtering uses caps[column]*(1-1e-12), preserving each
        /// local unsaturated value. Input halos must be current for dependent/
        /// All; Core reads owned only. Caller finishes both phases before copy
        /// or the next exchange. Distinct output; no allocation in cell loops.
        void NeighborMaximum(const FVField &input, FVField &output, std::array<bool, 4> active,
                             bool excludeBoundary, bool saturatedOnly = false, std::array<real, 4> caps = {1, 1, 1, 1},
                             ReconstructionRegion region = ReconstructionRegion::All) const;
        void NeighborMaximum(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                             const FVField &input, FVField &output, std::array<bool, 4> active,
                             bool excludeBoundary, bool saturatedOnly = false, std::array<real, 4> caps = {1, 1, 1, 1},
                             ReconstructionRegion region = ReconstructionRegion::All,
                             OptionalRef<const Runtime::Array<real>> base = {}, unsigned mergeMask = 0) const;
        void NeighborMaximum(const Runtime::LocalCompute &,
                             const FVField &input, FVField &output, std::array<bool, 4> active,
                             bool excludeBoundary, bool saturatedOnly = false, std::array<real, 4> caps = {1, 1, 1, 1},
                             ReconstructionRegion region = ReconstructionRegion::All,
                             OptionalRef<const Runtime::Array<real>> base = {}, unsigned mergeMask = 0) const;
        /// Finish the last maximum directly into owned history and penalty.
        /// Input halo and work regions have the same contract as NeighborMaximum.
        void PublishNeighborMaximum(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                    const FVField &input, std::array<bool, 4> active,
                                    bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps,
                                    ReconstructionRegion region, OptionalRef<const Runtime::Array<real>> base,
                                    unsigned mergeMask, Runtime::Array<real> &history,
                                    Runtime::Array<real> &penalty, LimitedVRTemporalUpdate update) const;
        void PublishNeighborMaximum(const Runtime::LocalCompute &,
                                    const FVField &input, std::array<bool, 4> active,
                                    bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps,
                                    ReconstructionRegion region, OptionalRef<const Runtime::Array<real>> base,
                                    unsigned mergeMask, Runtime::Array<real> &history,
                                    Runtime::Array<real> &penalty, LimitedVRTemporalUpdate update) const;
    };
}
