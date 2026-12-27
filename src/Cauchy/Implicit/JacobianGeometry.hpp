#pragma once

#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::Cauchy
{
    class LinearPatternStorage;

    /// Transient centered incidence arithmetic. Never stored as an Array:
    /// topology, center metrics and periodic maps remain shared publications.
    struct JacobianPointRecord
    {
        index other, auxiliary, sample;
        Vector3 normal, location;
        std::array<real, 9> rotation;
        real weight;
        bool changesFrame;
    };
    static_assert(std::is_trivially_copyable_v<JacobianPointRecord>);

    struct JacobianPointValue
    {
        index other, auxiliary, sample;
        Vector3 normal, location;
        Eigen::Matrix3d rotation;
        real weight;
        bool changesFrame;
    };
    inline JacobianPointValue ExpandJacobianPoint(const JacobianPointRecord &point)
    {
        return {point.other, point.auxiliary, point.sample, point.normal,
                point.location, Eigen::Map<const Eigen::Matrix3d>(point.rotation.data()),
                point.weight, point.changesFrame};
    }

    /** @brief Sparse block-to-incidence routing over the canonical FV stencil.
     * @details Each stored integer identifies an actual cell-face incidence;
     * repeated periodic images are preserved even for one sparse column. The
     * large stencil descriptor is published once and borrowed by array view,
     * avoiding both repeated geometry and oversized CUDA kernel arguments.
     */
    template <class Stencil>
    struct JacobianGeometryViewT
    {
        using StencilType = Stencil;
        Runtime::ArrayView<const LocalIndex, Runtime::AccessBoundsChecks, Runtime::CSRRows> columns;
        Geom::GeometryRows<LocalIndex, 1> blockOffsets;
        Runtime::ArrayView<const LocalIndex, Runtime::AccessBoundsChecks, Runtime::CSRRows> incidences;
        Geom::GeometryRows<Stencil, 1> stencil;
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const { return stencil(0, 0).IsActive(cell); }
        DNDS_DEVICE_CALLABLE auto Points(index iCell, index iBlock) const
        {
            DNDS_HD_assert(iBlock >= 0 && iBlock < columns.RowSize(iCell));
            return incidences[blockOffsets(iCell, 0) + iBlock];
        }
        DNDS_DEVICE_CALLABLE JacobianPointRecord Point(index iCell, index incidence) const
        {
            const auto &shared = stencil(0, 0);
            const auto sample = shared.JacobianSample(iCell, incidence);
            return {sample.other, sample.auxiliaryFace, incidence, sample.normal,
                    sample.ownPoint, sample.rotation, shared.metric.GetFaceArea(sample.face), sample.changesFrame};
        }
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, columns, blockOffsets, incidences, stencil);
        }
    };
    using JacobianGeometryView = JacobianGeometryViewT<FiniteVolumeStencilView>;

    /** @brief Rank-local sparse routing, retaining shared canonical geometry.
     * @details Numerical snapshots keep this owner after their FV plan is
     * released. Only integer routing is copied to a device. symbolicTopology
     * is used synchronously during setup, in the same local numbering as the
     * retained stencil; it need not be retained after construction. No metric
     * or rotation field is downloaded or re-expanded for symbolic setup.
     */
    class JacobianGeometryStorage
    {
        Runtime::Array<LocalIndex> _columns, _blockOffsets, _incidences;
        FiniteVolumeStencilStorage::ReadAccess _stencil;
        std::shared_ptr<const LinearPatternStorage> _symbolic;
        template <class Topology>
        void Build(const std::vector<std::vector<index>> &, const Topology &,
                   Geom::GeometryRows<CFV::LocalIndex, 1>,
                   Runtime::ExecutionContext);

    public:
        bool sameComponentFrames = true;
        JacobianGeometryStorage(FiniteVolumeStencilStorage::ReadAccess stencil,
                                const std::vector<std::vector<index>> &columns);
        JacobianGeometryStorage(FiniteVolumeStencilStorage::ReadAccess stencil,
                                const std::vector<std::vector<index>> &columns,
                                Geom::CellFaceIncidenceView symbolicTopology,
                                bool sameFrames, Runtime::ExecutionContext context);
        /// Setup-only topology/prefix borrow. The caller retains the actual
        /// host numerical topology and its authoritative incidence prefix until
        /// construction returns; only integer sparse routes are placed. The
        /// CFV prefix and Cauchy sparse routes retain their independent widths.
        template <class Topology>
        JacobianGeometryStorage(FiniteVolumeStencilStorage::ReadAccess stencil,
                                std::shared_ptr<const LinearPatternStorage> columns, const Topology &topology,
                                Geom::GeometryRows<CFV::LocalIndex, 1> offsets,
                                bool sameFrames, Runtime::ExecutionContext context);
        class ReadAccess
        {
            Runtime::Array<LocalIndex>::ReadLease _columns, _blockOffsets, _incidences;
            FiniteVolumeStencilStorage::ReadAccess _stencil;

        public:
            explicit ReadAccess(const JacobianGeometryStorage &storage, Runtime::ExecutionContext context)
                : _columns(storage._columns.Read(context)), _blockOffsets(storage._blockOffsets.Read(context)),
                  _incidences(storage._incidences.Read(context)), _stencil(storage._stencil) {}
            JacobianGeometryView View() const
            {
                return {_columns.View<Runtime::CSRRows>(), Geom::ReadGeometryRows<1>(_blockOffsets),
                        _incidences.View<Runtime::CSRRows>(), _stencil.KernelDescriptor()};
            }
            template <class F>
            decltype(auto) VisitTyped(F &&fn) const
            {
                return _stencil.VisitKernelDescriptor([&](auto descriptor) -> decltype(auto)
                                                      {
                    using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
                    return std::forward<F>(fn)(JacobianGeometryViewT<Stencil>{
                        _columns.View<Runtime::CSRRows>(), Geom::ReadGeometryRows<1>(_blockOffsets),
                        _incidences.View<Runtime::CSRRows>(), descriptor}); });
            }
        };
        /// Retain through asynchronous use of the borrowed geometry views.
        ReadAccess Read(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const { return ReadAccess(*this, context); }
        std::vector<std::vector<index>> CopyColumns() const;
        /// Use the original immutable host owner for a placed graph. Only
        /// legacy constructors without an owner need a resident comparison.
        bool MatchesColumns(const LinearPatternStorage &pattern) const;
    };
}
