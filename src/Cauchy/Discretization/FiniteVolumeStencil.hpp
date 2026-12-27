#pragma once

#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Config/IndexWidths.hpp"
#include "Cauchy/Config/LocalRows.hpp"
#include "DNDS/Core/Span.hpp"
#include "Cauchy/Boundary/BoundarySystem.hpp"
#include "Geom/Geometry/Geometric.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "Cauchy/Discretization/CartesianStencilGeometry.hpp"

namespace DNDS::Cauchy::FiniteVolumeDetail
{
    struct SampleValue
    {
        index cell, other, point;
        int side;
        int zoneId;
        Geom::tPoint normal, ownPoint, otherPoint;
        Geom::tGPoint rotation;
        const BoundaryCondition &boundary;
        index auxiliaryFace = UnInitIndex;
        real viscousDistance = 0;
        index face = UnInitIndex;
        /// Dense column slot in this cell's canonical Jacobian row. Filled
        /// once after JacobianColumns() is constructed; UnInitIndex for
        /// diagonal/boundary samples and non-Jacobian quadrature samples.
        index jacobianColumn = UnInitIndex;
        /// Row in the incoming packet used by this sample: RHS flow for
        /// quadrature samples, faceFlow for centered Jacobian samples.
        index boundaryPoint = UnInitIndex;
        /// Dense index of the configured condition and its per-zone force bin.
        std::int32_t zoneSlot = 0;
        /// Exact setup-time frame test. Ordinary and translated-periodic faces
        /// keep components unchanged; even a small nonidentity rotation remains
        /// active. Default true keeps hand-built samples conservative.
        bool changesFrame = true;
    };

    /// Transient point arithmetic generated from canonical mesh/CFV views.
    /// Never allocate a field of these records: geometry, rotation and cell
    /// pairs remain shared publications. Boundary policies are held once.
    struct SampleRecord
    {
        index cell, other, point;
        std::int32_t zoneSlot;
        int side, zoneId;
        std::array<real, 3> normal, ownPoint, otherPoint;
        std::array<real, 9> rotation;
        index auxiliaryFace, face, jacobianColumn, boundaryPoint;
        real viscousDistance;
        bool changesFrame;
    };
    static_assert(std::is_trivially_copyable_v<SampleRecord>);

    /// CPU point expansion of plain field data; no owner, allocation or lease.
    inline SampleValue ExpandSample(const SampleRecord &record, SpanView<const BoundaryCondition> conditions)
    {
        const auto point = [](const auto &v)
        { return Geom::tPoint{v[0], v[1], v[2]}; };
        SampleValue sample{record.cell, record.other, record.point, record.side, record.zoneId,
                           point(record.normal), point(record.ownPoint), point(record.otherPoint),
                           Eigen::Map<const Geom::tGPoint>(record.rotation.data()), conditions[record.zoneSlot]};
        sample.auxiliaryFace = record.auxiliaryFace;
        sample.viscousDistance = record.viscousDistance;
        sample.face = record.face;
        sample.jacobianColumn = record.jacobianColumn;
        sample.boundaryPoint = record.boundaryPoint;
        sample.zoneSlot = record.zoneSlot;
        sample.changesFrame = record.changesFrame;
        return sample;
    }

}

namespace DNDS::Cauchy
{
    enum class FaceEvaluationLocation : uint8_t
    {
        Quadrature,
        Center
    };

    /// One routing record per local face; geometry and cell pairs remain in
    /// CFV/Geom. Boundary rows use the canonical cell-face traversal order.
    struct FaceRouting
    {
        static constexpr LocalIndex Absent = std::numeric_limits<LocalIndex>::min();
        LocalIndex auxiliaryFace = Absent;
        std::int32_t zoneSlot = 0;
        LocalIndex boundaryFace = Absent;
        LocalIndex boundaryBegin = Absent;
        int zone = 0;
        bool mirror = false;
        int8_t internalInterfaceSide = -1;
    };
    static_assert(std::is_trivially_copyable_v<FaceRouting>);

    struct RHSRegionShapes
    {
        Runtime::RowSelectionShape coreCells, dependentCells, coreFaces, dependentFaces, allCells;
    };

    enum class AuxiliaryRegion
    {
        Independent,
        Core,
        InterfaceCore,
        Dependent
    };
    /// Host submission metadata. Only the selected descriptors cross a kernel boundary.
    struct AuxiliaryRowShapes
    {
        Runtime::RowSelectionShape faces, cells;
    };

    /** @brief Compact borrowed mesh/CFV stencil shared by RHS and Jacobians.
     * @details A SampleRecord is transient point arithmetic only. No expanded
     * cell-pair, geometry, rotation or query-to-face table is owned here.
     * Face-rooted work uses the first active parent, including a ghost.
     * Cell-rooted work passes its actual incidence slot for self periodicity.
     */
    template <class Topology, class Metric>
    struct FiniteVolumeStencilViewT
    {
        using Indices = Runtime::ArrayView<const LocalIndex, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
        Topology topology;
        Metric metric;
        Geom::GeometryRows<FaceRouting, 1> routing;
        Geom::GeometryRows<LocalIndex, 2> columns;
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> viscousDistance;
        Geom::GeometryRows<CFV::LocalIndex, 1> jacobianOffsets, auxiliaryCellOffsets;
        Geom::GeometryRows<LocalIndex, 1> stencilFaces, auxiliaryCellFaces;
        Indices auxiliaryCoreFaces, auxiliaryDependentFaces,
            rhsCoreFaces, rhsDependentFaces,
            coreCells, dependentCells, allCells, inactiveCells,
            auxiliaryInterfaceIndependentFaces, auxiliaryInterfaceFaces,
            interfaceIndependentCells, interfaceCoreCells;
        RHSRegionShapes rhsRegions;
        bool quadratureBoundaryValues = true;
        bool mirrorBarthBounds = false;

        DNDS_HD_INLINE const Topology &NumericalTopology() const { return topology; }
        DNDS_HD_INLINE bool IsActive(index cell) const
        {
            return metric.IsActive(cell);
        }
        DNDS_HD_INLINE int EvaluationSide(index face) const
        {
            return EvaluationSide(face, topology.FaceCells(face));
        }
        template <class Parents>
        DNDS_HD_INLINE int EvaluationSide(index face, const Parents &parents) const
        {
            const int cut = routing(face, 0).internalInterfaceSide;
            if (cut >= 0)
                return cut;
            return parents[0] != UnInitIndex ? 0 : parents[1] != UnInitIndex ? 1
                                                                             : -1;
        }
        DNDS_HD_INLINE bool IsOppositeEvaluation(index face, int side) const { return side != EvaluationSide(face); }
        DNDS_HD_INLINE index BoundaryCenterRow(index face) const { return routing(face, 0).boundaryFace; }
        DNDS_HD_INLINE index BoundaryQuadratureBegin(index face) const { return routing(face, 0).boundaryBegin; }
        DNDS_HD_INLINE int FaceZone(index face) const
        {
            if constexpr (std::is_same_v<Topology, Geom::CellFaceIncidenceView>)
                return topology.GetFaceZone(face);
            else
                return routing(face, 0).zone;
        }
        DNDS_HD_INLINE real PenaltyDistance(index face, index point) const
        {
            if constexpr (std::is_same_v<Metric, CFV::FiniteVolumeHostView>)
                return viscousDistance(point, 0);
            else
                return metric.GetFacePenaltyDistance(face, point);
        }

        /// Face selections address active stencil slots; cell selections address owned rows.
        LocalRowSelection RHSRows(CFV::ReconstructionRegion region, bool face, index owned) const
        {
            if (region == CFV::ReconstructionRegion::All)
                return face || inactiveCells.RowCount() == 0 ? LocalRowSelection{Runtime::RowSelectionShape::AllRows(face ? stencilFaces.RowCount() : owned), {}}
                                                             : LocalRowSelection{rhsRegions.allCells, allCells};
            if (region == CFV::ReconstructionRegion::Core)
                return face ? LocalRowSelection{rhsRegions.coreFaces, rhsCoreFaces}
                            : LocalRowSelection{rhsRegions.coreCells, coreCells};
            return face ? LocalRowSelection{rhsRegions.dependentFaces, rhsDependentFaces}
                        : LocalRowSelection{rhsRegions.dependentCells, dependentCells};
        }

        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, topology, metric, routing, columns, viscousDistance,
                                         jacobianOffsets, stencilFaces, auxiliaryCoreFaces, auxiliaryDependentFaces, rhsCoreFaces,
                                         rhsDependentFaces, auxiliaryCellOffsets, auxiliaryCellFaces,
                                         coreCells, dependentCells, allCells, inactiveCells, auxiliaryInterfaceIndependentFaces, auxiliaryInterfaceFaces,
                                         interfaceIndependentCells, interfaceCoreCells);
        }
        DNDS_HD_INLINE index IncidenceNumber() const
        {
            return jacobianOffsets.RowCount() ? jacobianOffsets(jacobianOffsets.RowCount() - 1, 0) : 0;
        }
        DNDS_HD_INLINE bool MirrorsBoundary(index face) const
        {
            if constexpr (std::is_same_v<Metric, CFV::FiniteVolumeHostView>)
                return metric.boundaryFlags.flags && routing(face, 0).boundaryFace >= 0 &&
                       metric.boundaryFlags.Has(routing(face, 0).boundaryFace, CFV::BoundaryFaceFlag::WBAPMirror);
            else
                return routing(face, 0).mirror;
        }
        DNDS_HD_INLINE Vector3 FluxFaceNormal(index iFace, int side) const
        {
            const auto left = metric.GetFaceMeanNorm(iFace);
            const auto normal = side == 0 ? left : Geom::tPoint(-metric.periodic.OtherRotation(iFace, side) * left);
            return {normal[0], normal[1], normal[2]};
        }
        DNDS_DEVICE_CALLABLE FiniteVolumeDetail::SampleRecord FaceSample(index iFace, int side, index iPoint,
                                                                         FaceEvaluationLocation location, bool withDistance = true, bool internalCoordinates = true) const
        {
            return FaceSampleWithParents(iFace, side, iPoint, topology.FaceCells(iFace), location, withDistance, internalCoordinates);
        }
        template <class Parents>
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord FaceSampleWithParents(
            index iFace, int side, index iPoint, const Parents &parents,
            FaceEvaluationLocation location, bool withDistance, bool internalCoordinates) const
        {
            const auto route = routing(iFace, 0);
            const auto rotation = metric.periodic.OtherRotation(iFace, side);
            const bool coordinates = internalCoordinates || route.internalInterfaceSide >= 0 || parents[1 - side] == UnInitIndex;
            const auto point = coordinates ? metric.periodic.FacePoint(iFace, side, location == FaceEvaluationLocation::Center ? metric.GetFaceCent(iFace) : metric.GetFacePoint(iFace, iPoint))
                                           : Geom::tPoint::Zero();
            const auto leftNormal = location == FaceEvaluationLocation::Center ? metric.GetFaceMeanNorm(iFace) : metric.GetFaceNorm(iFace, iPoint);
            const auto normal = side == 0 ? leftNormal : Geom::tPoint(-rotation * leftNormal);
            const index otherCell = parents[1 - side] == UnInitIndex ? parents[side] : parents[1 - side];
            const auto other = coordinates && otherCell >= 0 && otherCell < metric.NumCellProc()
                                   ? metric.periodic.OtherPoint(iFace, side, metric.GetCellCent(otherCell))
                                   : Geom::tPoint::Zero();
            FiniteVolumeDetail::SampleRecord result{};
            result.cell = parents[side];
            result.other = route.internalInterfaceSide >= 0 ? UnInitIndex : parents[1 - side];
            result.point = iPoint;
            result.zoneSlot = route.zoneSlot;
            result.side = side;
            result.zoneId = FaceZone(iFace);
            for (int d = 0; d < 3; ++d)
            {
                result.normal[d] = normal[d];
                result.ownPoint[d] = point[d];
                result.otherPoint[d] = other[d];
            }
            for (int d = 0; d < 9; ++d)
                result.rotation[d] = rotation.data()[d];
            result.auxiliaryFace = route.auxiliaryFace;
            result.face = iFace;
            result.jacobianColumn = columns(iFace, side);
            result.boundaryPoint = result.other != UnInitIndex ? UnInitIndex : location == FaceEvaluationLocation::Center || !quadratureBoundaryValues ? route.boundaryFace
                                                                                                                                                       : route.boundaryBegin + iPoint - metric.FaceQuadratureBegin(iFace);
            if (withDistance && location == FaceEvaluationLocation::Quadrature)
            {
                if constexpr (std::is_same_v<Metric, CFV::FiniteVolumeHostView>)
                    result.viscousDistance = PenaltyDistance(iFace, iPoint);
                else
                    result.viscousDistance = metric.geometry.GetFacePenaltyDistance(iFace, iPoint, parents);
            }
            else
                result.viscousDistance = 0;
            result.changesFrame = metric.periodic.Rotates(iFace);
            return result;
        }
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord CanonicalFaceSample(index iFace, index iPoint,
                                                                            FaceEvaluationLocation location = FaceEvaluationLocation::Quadrature) const
        {
            return EvaluationFaceSample(iFace, iPoint, location);
        }
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord EvaluationFaceSample(index face, index point,
                                                                             FaceEvaluationLocation location = FaceEvaluationLocation::Quadrature) const
        {
            const auto parents = topology.FaceCells(face);
            const int side = EvaluationSide(face, parents);
            DNDS_HD_assert(side >= 0);
            return FaceSampleWithParents(face, side, point, parents, location, true, true);
        }
        /// Direct FV is a midpoint consumer, sharing the independently prepared
        /// center packet. Its scalar viscous distance remains the prepared
        /// quadrature-normal value; the high-order path is unchanged.
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord RHSFaceSample(index iFace, int side, index iPoint) const
        {
            return RHSFaceSample(iFace, side, iPoint, PenaltyDistance(iFace, iPoint));
        }
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord RHSFaceSample(index iFace, int side, index iPoint, real distance, bool internalCoordinates = true) const
        {
            auto sample = FaceSample(iFace, side, iPoint, quadratureBoundaryValues ? FaceEvaluationLocation::Quadrature : FaceEvaluationLocation::Center, false, internalCoordinates);
            sample.viscousDistance = distance;
            return sample;
        }
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord CellSample(index iCell, rowsize slot, index iPoint,
                                                                   FaceEvaluationLocation location = FaceEvaluationLocation::Quadrature) const
        {
            if constexpr (std::is_same_v<Topology, Geom::CellFaceIncidenceView>)
            {
                const auto iFace = topology.CellFaces(iCell)[slot];
                return FaceSample(iFace, topology.CellIsFaceBack(iCell, iFace, slot) ? 0 : 1, iPoint, location);
            }
            else
            {
                const auto link = topology.Incidence(iCell, slot);
                return FaceSample(link.face, link.back ? 0 : 1, iPoint, location);
            }
        }
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord GradientSample(index iCell, rowsize slot) const
        {
            const auto iFace = topology.CellFaces(iCell)[slot];
            return CellSample(iCell, slot, metric.FaceQuadratureBegin(iFace), FaceEvaluationLocation::Center);
        }
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord JacobianSample(index iCell, index entry) const
        {
            return GradientSample(iCell, rowsize(entry - jacobianOffsets(iCell, 0)));
        }
        /// Physical gradients represent an affine field about the cell mean's
        /// barycenter. Preserve that origin on curved cells and periodic images.
        DNDS_HD_INLINE Geom::tPoint GradientDisplacement(index iCell, rowsize slot) const
        {
            if constexpr (std::is_same_v<Topology, Geom::CellFaceIncidenceView>)
            {
                const auto face = topology.CellFaces(iCell)[slot];
                return GradientDisplacement(iCell, face, topology.CellIsFaceBack(iCell, face, slot) ? 0 : 1);
            }
            else
            {
                const auto link = topology.Incidence(iCell, slot);
                return GradientDisplacement(iCell, link.face, link.back ? 0 : 1);
            }
        }
        DNDS_HD_INLINE Geom::tPoint GradientDisplacement(index cell, index face, int side) const
        {
            if constexpr (std::is_same_v<Topology, Geom::CellFaceIncidenceView>)
                return metric.periodic.FacePoint(face, side, metric.GetFaceCent(face)) - metric.GetCellBary(cell);
            else
                return metric.FaceDisplacement(cell, face, side);
        }
    };

    using FiniteVolumeStencilView = FiniteVolumeStencilViewT<Geom::CellFaceIncidenceView, CFV::FiniteVolumeHostView>;
    template <int dim>
    using CartesianFiniteVolumeStencilView = FiniteVolumeStencilViewT<CartesianStencilTopologyView<dim>, CartesianStencilMetricView<dim>>;

    static_assert(std::is_standard_layout_v<FiniteVolumeStencilView> && std::is_trivially_copyable_v<FiniteVolumeStencilView>);
    static_assert(std::is_standard_layout_v<CartesianFiniteVolumeStencilView<2>> && std::is_trivially_copyable_v<CartesianFiniteVolumeStencilView<2>>);
    static_assert(std::is_standard_layout_v<CartesianFiniteVolumeStencilView<3>> && std::is_trivially_copyable_v<CartesianFiniteVolumeStencilView<3>>);

    /** @brief Immutable routing fields over retained canonical mesh/CFV data.
     * @details Freeze after setup. Its publication owns read leases, topology
     * and metric owners once; queued operators capture a ReadAccess handle.
     * Reading frozen metadata acquires no immediate lease and creates no event.
     * Changing topology/geometry/order requires a new publication.
     */
    struct FiniteVolumeStencilStorage
    {
        Runtime::Array<FaceRouting> routing{Runtime::RowLayout::Dense(0, 1)};
        Runtime::Array<LocalIndex> columns{Runtime::RowLayout::Dense(0, 2)};
        Runtime::Array<CFV::LocalIndex> incidenceOffsets{Runtime::RowLayout::Dense(0, 1)};
        Runtime::Array<LocalIndex> stencilFaces{Runtime::RowLayout::Dense(0, 1)},
            auxiliaryCoreFaces{Runtime::RowLayout::Dense(0, 1)},
            auxiliaryDependentFaces{Runtime::RowLayout::Dense(0, 1)},
            rhsCoreFaces{Runtime::RowLayout::Dense(0, 1)},
            rhsDependentFaces{Runtime::RowLayout::Dense(0, 1)},
            auxiliaryCellFaces{Runtime::RowLayout::Dense(0, 1)},
            allCells{Runtime::RowLayout::Dense(0, 1)},
            inactiveCells{Runtime::RowLayout::Dense(0, 1)},
            coreCells{Runtime::RowLayout::Dense(0, 1)},
            dependentCells{Runtime::RowLayout::Dense(0, 1)},
            auxiliaryInterfaceIndependentFaces{Runtime::RowLayout::Dense(0, 1)},
            auxiliaryInterfaceFaces{Runtime::RowLayout::Dense(0, 1)},
            interfaceIndependentCells{Runtime::RowLayout::Dense(0, 1)},
            interfaceCoreCells{Runtime::RowLayout::Dense(0, 1)};
        RHSRegionShapes rhsRegions;
        std::array<AuxiliaryRowShapes, 4> auxiliaryRegions;
        bool quadratureBoundaryValues = true;
        bool mirrorBarthBounds = false;
        index incidenceCount = 0;
        index IncidenceNumber() const { return incidenceCount; }

    private:
        struct Publication
        {
            std::optional<CFV::FiniteVolumeTopologyRead> topology;
            CFV::FiniteVolumeRead metric;
            Runtime::Array<FaceRouting>::ReadLease routing;
            Runtime::Array<LocalIndex>::ReadLease columns;
            std::optional<Runtime::Array<real>::ReadLease> distance;
            Runtime::Array<CFV::LocalIndex>::ReadLease incidence;
            std::vector<Runtime::Array<LocalIndex>::ReadLease> indices;
            using Views = std::variant<FiniteVolumeStencilView, CartesianFiniteVolumeStencilView<2>, CartesianFiniteVolumeStencilView<3>>;
            using Descriptors = std::variant<Runtime::MetadataBuffer<FiniteVolumeStencilView>,
                                             Runtime::MetadataBuffer<CartesianFiniteVolumeStencilView<2>>, Runtime::MetadataBuffer<CartesianFiniteVolumeStencilView<3>>>;
            Views view;
            Descriptors descriptor;
            Runtime::Device device;
            Publication(const FiniteVolumeStencilStorage &s, const CFV::FiniteVolumePlan &geometry)
                : metric(geometry.AcquireRead({geometry.Device(), nullptr})),
                  routing(s.routing.Read({geometry.Device(), nullptr})),
                  columns(s.columns.Read({geometry.Device(), nullptr})),
                  incidence((s.incidenceOffsets.RowCount() ? s.incidenceOffsets : geometry.CellFaceOffsets()).Read({geometry.Device(), nullptr})),
                  device(geometry.Device())
            {
                if (!geometry.IsCartesian())
                {
                    topology.emplace(geometry.AcquireTopologyRead());
                    distance.emplace(geometry.FacePenaltyDistances().Read({device, nullptr}));
                }
                const auto fill = [&](auto &view)
                {
                    view.routing = Geom::ReadGeometryRows<1>(routing);
                    view.columns = Geom::ReadGeometryRows<2>(columns);
                    if (distance)
                        view.viscousDistance = distance->View<Runtime::FixedRows<1>>();
                    view.quadratureBoundaryValues = s.quadratureBoundaryValues;
                    view.mirrorBarthBounds = s.mirrorBarthBounds;
                    const auto capture = [&](const Runtime::Array<LocalIndex> &array)
                    {
                        indices.push_back(array.Read({geometry.Device(), nullptr}));
                        return indices.back().View<Runtime::FixedRows<1>>();
                    };
                    const auto faceIds = [&](const Runtime::Array<LocalIndex> &array)
                    {
                        indices.push_back(array.Read({geometry.Device(), nullptr}));
                        return Geom::ReadGeometryRows<1>(indices.back());
                    };
                    view.jacobianOffsets = Geom::ReadGeometryRows<1>(incidence);
                    view.stencilFaces = faceIds(s.stencilFaces);
                    view.auxiliaryCoreFaces = capture(s.auxiliaryCoreFaces);
                    view.auxiliaryDependentFaces = capture(s.auxiliaryDependentFaces);
                    view.rhsCoreFaces = capture(s.rhsCoreFaces);
                    view.rhsDependentFaces = capture(s.rhsDependentFaces);
                    view.auxiliaryCellOffsets = view.jacobianOffsets;
                    view.auxiliaryCellFaces = faceIds(s.auxiliaryCellFaces);
                    view.rhsRegions = s.rhsRegions;
                    view.allCells = capture(s.allCells);
                    view.inactiveCells = capture(s.inactiveCells);
                    view.coreCells = capture(s.coreCells);
                    view.dependentCells = capture(s.dependentCells);
                    view.auxiliaryInterfaceIndependentFaces = capture(s.auxiliaryInterfaceIndependentFaces);
                    view.auxiliaryInterfaceFaces = capture(s.auxiliaryInterfaceFaces);
                    view.interfaceIndependentCells = capture(s.interfaceIndependentCells);
                    view.interfaceCoreCells = capture(s.interfaceCoreCells);
                    view.ValidateDevice(geometry.Device());
                    // The complete bundle is larger than many kernels need in
                    // their parameter block. Publish its POD descriptor once;
                    // device wrappers pass this whole-array view, never upload it
                    // per invocation or add untracked pointer/count arguments.
                    using View = std::decay_t<decltype(view)>;
                    auto published = Runtime::MetadataBuffer<View>({view});
                    if (device != Runtime::Device::Host())
                        published = published.CopyTo(device, {device, nullptr});
                    published.SetDiagnosticName("Cauchy/stencil/kernelDescriptor", DNDS_ALLOCATION_SITE());
                    descriptor = std::move(published);
                    this->view = view;
                };
                metric.VisitTyped([&](const auto &metricView)
                                  {
                    using Metric = std::decay_t<decltype(metricView)>;
                    if constexpr (std::is_same_v<Metric, CFV::FiniteVolumeHostView>)
                    {
                        FiniteVolumeStencilView result;
                        result.topology = topology->View(); result.metric = metricView;
                        fill(result);
                    }
                    else
                    {
                        constexpr int dim = std::is_same_v<Metric, CFV::CartesianFiniteVolumeView<2>> ? 2 : 3;
                        CartesianFiniteVolumeStencilView<dim> result;
                        result.topology.numerical = metricView.NumericalTopology();
                        result.metric = CartesianStencilMetricView<dim>::From(metricView);
                        fill(result);
                    } });
            }
        };
        std::shared_ptr<const Publication> _publication;

    public:
        class ReadAccess
        {
            std::shared_ptr<const Publication> _owner;
            explicit ReadAccess(std::shared_ptr<const Publication> owner) : _owner(std::move(owner)) {}
            friend struct FiniteVolumeStencilStorage;

        public:
            /// Source-specific operands borrow the same retained FV publication
            /// without enlarging the generic stencil/kernel descriptors.
            Geom::GeometryRows<Geom::Cartesian::SolidCellRecord, 1> SolidRecords() const
            {
                DNDS_check_throw_info(_owner, "stencil read was moved or released");
                return _owner->metric.SolidRecords();
            }
            FiniteVolumeStencilView View() const
            {
                DNDS_check_throw_info(std::holds_alternative<FiniteVolumeStencilView>(_owner->view), "stored stencil access requires unstructured geometry; use typed visitation");
                return std::get<FiniteVolumeStencilView>(_owner->view);
            }
            template <class F>
            decltype(auto) VisitTyped(F &&fn) const { return std::visit(std::forward<F>(fn), _owner->view); }
            template <class F>
            decltype(auto) VisitKernelDescriptor(F &&fn) const
            {
                return std::visit([&](const auto &descriptor) -> decltype(auto)
                                  {
                    const auto device = descriptor.GetDevice();
                    const auto values = descriptor.View(device);
                    using View = std::remove_const_t<std::remove_reference_t<decltype(values[0])>>;
                    const Geom::GeometryRows<View, 1> view{
                        values.data(), nullptr, index(values.size()), 1, 1, nullptr, Runtime::RowLayoutKind::Table, device};
                    return fn(view); }, _owner->descriptor);
            }
            Geom::GeometryRows<FiniteVolumeStencilView, 1> KernelDescriptor() const
            {
                (void)View();
                const auto &descriptor = std::get<Runtime::MetadataBuffer<FiniteVolumeStencilView>>(_owner->descriptor);
                const auto device = descriptor.GetDevice();
                const auto values = descriptor.View(device);
                return {values.data(), nullptr, index(values.size()), 1, 1, nullptr, Runtime::RowLayoutKind::Table, device};
            }
        };
        void Freeze(const CFV::FiniteVolumePlan &metrics)
        {
            DNDS_check_throw_info(!_publication, "stencil routing was already published");
            _publication = std::make_shared<Publication>(*this, metrics);
        }
        ReadAccess Read(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            DNDS_check_throw_info(_publication && _publication->device == context.device,
                                  "stencil must be frozen on the requested device before use");
            return ReadAccess(_publication);
        }
        FiniteVolumeStencilStorage Placed(const CFV::FiniteVolumePlan &metrics, Runtime::ExecutionContext context) const
        {
            FiniteVolumeStencilStorage result;
            const auto device = metrics.Device();
            result.rhsRegions = rhsRegions;
            result.auxiliaryRegions = auxiliaryRegions;
            result.routing = routing.To(device, context);
            result.columns = columns.To(device, context);
            result.incidenceOffsets = incidenceOffsets.To(device, context);
            result.quadratureBoundaryValues = quadratureBoundaryValues;
            result.mirrorBarthBounds = mirrorBarthBounds;
            result.incidenceCount = incidenceCount;
            const auto place = [&](const auto &input, auto &output, const char *name)
            {
                output = input.To(device, context);
                output.SetName(std::string("Cauchy/stencil/") + name, DNDS_ALLOCATION_SITE());
            };
            place(stencilFaces, result.stencilFaces, "activeFaces");
            place(auxiliaryCoreFaces, result.auxiliaryCoreFaces, "auxiliaryCoreFaces");
            place(auxiliaryDependentFaces, result.auxiliaryDependentFaces, "auxiliaryDependentFaces");
            place(rhsCoreFaces, result.rhsCoreFaces, "rhsCoreFaces");
            place(rhsDependentFaces, result.rhsDependentFaces, "rhsDependentFaces");
            place(auxiliaryCellFaces, result.auxiliaryCellFaces, "auxiliaryCellFaces");
            place(allCells, result.allCells, "allCells");
            place(inactiveCells, result.inactiveCells, "inactiveCells");
            place(coreCells, result.coreCells, "coreCells");
            place(dependentCells, result.dependentCells, "dependentCells");
            place(auxiliaryInterfaceIndependentFaces, result.auxiliaryInterfaceIndependentFaces, "auxiliaryInterfaceIndependentFaces");
            place(auxiliaryInterfaceFaces, result.auxiliaryInterfaceFaces, "auxiliaryInterfaceFaces");
            place(interfaceIndependentCells, result.interfaceIndependentCells, "interfaceIndependentCells");
            place(interfaceCoreCells, result.interfaceCoreCells, "interfaceCoreCells");
            result.routing.SetName("Cauchy/stencil/faceRouting", DNDS_ALLOCATION_SITE());
            result.columns.SetName("Cauchy/stencil/jacobianColumns", DNDS_ALLOCATION_SITE());
            result.Freeze(metrics);
            return result;
        }
    };
}
