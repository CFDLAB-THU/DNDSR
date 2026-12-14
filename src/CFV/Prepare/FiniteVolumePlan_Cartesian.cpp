#include "CFV/Detail/ReconstructionData.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <limits>

namespace DNDS::CFV
{
    namespace R = Runtime;
    namespace
    {
        R::Array<real> ReferenceRule(Geom::Elem::ElemType type, int order, const char *name)
        {
            const Geom::Elem::Quadrature quadrature(Geom::Elem::Element{type}, order);
            R::Array<real> result(R::RowLayout::Dense(quadrature.GetNumPoints(), 4));
            result.SetName(name, DNDS_ALLOCATION_SITE());
            auto write = result.Write();
            const auto values = write.View<R::FixedRows<4>>();
            for (index q = 0; q < quadrature.GetNumPoints(); ++q)
            {
                const auto [point, weight] = quadrature.GetQuadraturePointInfo(int(q));
                for (int axis = 0; axis < 3; ++axis)
                    values(q, axis) = point[axis];
                values(q, 3) = weight;
            }
            return result;
        }
        std::array<real, 2> RuleWeightRange(const R::Array<real> &rule)
        {
            const auto read = rule.Read();
            const auto values = read.View<R::FixedRows<4>>();
            std::array<real, 2> range{std::numeric_limits<real>::infinity(), 0};
            for (index q = 0; q < values.RowCount(); ++q)
            {
                const real weight = values(q, 3);
                DNDS_check_throw_info(std::isfinite(weight) && weight > 0, "Cartesian reference rule needs positive finite weights");
                range[0] = std::min(range[0], weight);
                range[1] = std::max(range[1], weight);
            }
            return range;
        }
        bool RepresentableWeights(real jacobian, const std::array<real, 2> &range)
        {
            return std::isfinite(jacobian) && jacobian > 0 && jacobian * range[0] > 0 &&
                   std::isfinite(jacobian * range[1]);
        }
        template <int dim>
        std::shared_ptr<Detail::FiniteVolumeData> CartesianMetrics(const Geom::Cartesian::CartesianCellSpace<dim> &space,
                                                                   const FiniteVolumeMetricOptions &options,
                                                                   const Geom::Cartesian::CartesianSolidMask<dim> *suppliedSolid = nullptr)
        {
            auto stage = options.progress.Stage("FV/CartesianMetrics");
            const auto communication = space.Mesh().Topology().Context()->WithPreflight(options.collectivePreflight);
            Geom::Setup::AgreeControl(communication, std::array<uint64_t, 1>{bool(suppliedSolid)});
            communication->LocalStage([&]
                                      {
                space.ValidateFor(space.Mesh());
                DNDS_check_throw_info(space.Mesh().GetDevice() == R::Device::Host(), "construct Cartesian FV metrics on the host, then place the plan");
                if (suppliedSolid)
                {
                    suppliedSolid->ValidateFor(space);
                    DNDS_check_throw_info(suppliedSolid->GetDevice() == R::Device::Host(), "Cartesian FV setup needs host solid activity");
                } });
            // This is a matching collective outside LocalStage. Even the
            // all-fluid Cartesian path has one authoritative Geom mask.
            const auto solid = suppliedSolid ? *suppliedSolid : Geom::Cartesian::CartesianSolidMask<dim>::Prepare(space, {});
            std::shared_ptr<Detail::FiniteVolumeData> data;
            communication->LocalStage([&]
                                      {
                using namespace Geom::Elem;
                const int order = options.integrationOrder;
                const int faceOrder = options.faceIntegrationOrder ? options.faceIntegrationOrder : order;
                DNDS_check_throw_info(order >= 1 && order <= INT_ORDER_MAX &&
                                          (faceOrder == 1 || faceOrder == order) && options.geometryOrder >= 0 &&
                                          options.geometryOrder <= INT_ORDER_MAX,
                                      "invalid Cartesian FV quadrature order");
                DNDS_check_throw_info((!options.axisymmetric || dim == 2) && options.nIterCellSmoothScale >= 0,
                                      "Cartesian radial metrics require 2D geometry and nonnegative smoothing iterations");
                // The optional pseudo-time min filter belongs to the solver
                // numerical state on Cartesian meshes, not this metric owner.
                DNDS_check_throw_info(space.Mesh().GetDevice() == R::Device::Host(), "construct Cartesian FV metrics on the host, then place the plan");
                space.ValidateFor(space.Mesh());
                const auto read = space.Mesh().AcquireRead();
                const auto mesh = read.View();
                if (options.axisymmetric)
                {
                    for (unsigned corner = 0; corner < (1u << dim); ++corner)
                    {
                        real radius = mesh.root.origin[1];
                        for (int axis = 0; axis < dim; ++axis)
                            if ((corner >> axis) & 1u) radius += mesh.root.side * mesh.root.axes[1][axis];
                        DNDS_check_throw_info(std::isfinite(radius) && radius >= 0, "negative Cartesian axisymmetric root radius");
                    }
                    for (int axis = 0; axis < dim; ++axis)
                        DNDS_check_throw_info(!space.Mesh().Periodic().enabled[axis] ||
                            std::abs(mesh.root.side * mesh.root.axes[1][axis]) < 1e-12,
                            "axisymmetric periodic transforms must preserve radius=y");
                }
                const auto activityRead = (options.activity ? *options.activity : solid.Faces()).AcquireRead();
                const CartesianNumericalTopologyView<dim> numerical{mesh, activityRead.View(), false};
                numerical.ValidateDevice(R::Device::Host());
                IndexBounds::Cast<LocalIndex>(mesh.localCells, "CFV Cartesian cell slots");
                IndexBounds::Cast<LocalIndex>(mesh.localFaces, "CFV Cartesian face slots");
                auto faceRule = ReferenceRule(dim == 2 ? Line2 : Quad4, faceOrder, "CFV/Cartesian/referenceFaceRule");
                auto cellRule = ReferenceRule(dim == 2 ? Quad4 : Hex8, order, "CFV/Cartesian/referenceCellRule");
                const auto faceWeights = RuleWeightRange(faceRule), cellWeights = RuleWeightRange(cellRule);
                real maximumReferenceCoordinate = 0;
                if (options.axisymmetric)
                    for (int ruleOrder = 1; ruleOrder <= INT_ORDER_MAX; ++ruleOrder)
                    {
                        const Quadrature rule(Element{Quad4}, ruleOrder);
                        for (int q = 0; q < rule.GetNumPoints(); ++q)
                            for (int axis = 0; axis < dim; ++axis)
                                maximumReferenceCoordinate = std::max(maximumReferenceCoordinate, std::abs(std::get<0>(rule.GetQuadraturePointInfo(q))[axis]));
                    }
                const auto faceRuleRead = faceRule.Read();
                for (index face = 0; face < mesh.localFaces; ++face)
                {
                    // Geom INTERNAL_ZONE (-1) is not a periodic-BC declaration.
                    // Only a one-parent boundary face carries a BC code here.
                    DNDS_check_throw_info(mesh.FaceCells(face)[1] != UnInitIndex ||
                                              !Geom::FaceIDIsPeriodic(mesh.Incidence().GetFaceZone(face)),
                                          "Cartesian FV requires canonical periodic topology before periodic faces can be admitted");
                    DNDS_check_throw_info(RepresentableWeights(mesh.FaceJacobian(face), faceWeights),
                                          "Cartesian FV face has unrepresentable mapped quadrature weights");
                    if (options.axisymmetric)
                    {
                        for (index q = 0; q < faceRule.RowCount(); ++q)
                        {
                            Geom::Cartesian::Point<dim - 1> reference;
                            for (int axis = 0; axis < dim - 1; ++axis) reference[axis] = faceRuleRead.View()(q, axis);
                            const real weight = mesh.FaceJacobian(face) * faceRuleRead.View()(q, 3) * mesh.FacePointInParent(face, 0, reference)[1];
                            DNDS_check_throw_info(std::isfinite(weight) && weight >= 0, "invalid Cartesian radial face weight");
                        }
                    }
                }
                std::array<real, 2> cellJacobianRange{std::numeric_limits<real>::infinity(), 0};
                for (index cell = 0; cell < mesh.localCells; ++cell)
                {
                    DNDS_check_throw_info(std::isfinite(mesh.CellVolume(cell)) && mesh.CellVolume(cell) > 0 &&
                                              std::isfinite(mesh.CellSide(cell)) && mesh.CellSide(cell) > 0 &&
                                              RepresentableWeights(mesh.CellJacobian(cell), cellWeights),
                                          "Cartesian FV cell has nonpositive or unrepresentable measure/quadrature weights");
                    real lower = mesh.CellJacobian(cell), upper = lower;
                    if (options.axisymmetric)
                    {
                        const real center = mesh.CellCenter(cell)[1];
                        real span = 0;
                        for (int axis = 0; axis < dim; ++axis) span += .5 * mesh.CellSide(cell) * std::abs(mesh.root.axes[1][axis]);
                        lower *= center - maximumReferenceCoordinate * span;
                        upper *= center + maximumReferenceCoordinate * span;
                        DNDS_check_throw_info(std::isfinite(mesh.CellVolume(cell) * center) && mesh.CellVolume(cell) * center > 0 &&
                            RepresentableWeights(lower, cellWeights) && RepresentableWeights(upper, cellWeights),
                            "unrepresentable Cartesian radial cell measure");
                    }
                    cellJacobianRange[0] = std::min(cellJacobianRange[0], lower);
                    cellJacobianRange[1] = std::max(cellJacobianRange[1], upper);
                }
                for (index cell = 0; cell < mesh.ownedCells; ++cell)
                {
                    const auto incidences = numerical.activeFaces.CellFaces(cell);
                    DNDS_check_throw_info(index(incidences.size()) == numerical.FaceCount(cell), "Cartesian numerical activity changed face slots");
                    for (index slot = 0; slot < index(incidences.size()); ++slot)
                    {
                        const auto item = incidences[slot];
                        const auto raw = mesh.Incidence();
                        DNDS_check_throw_info(item.slot == slot && item.face == mesh.CellFaces(cell)[slot] &&
                            item.back == raw.CellIsFaceBack(cell, item.face, rowsize(slot)), "Cartesian numerical incidence differs from material geometry");
                        const auto other = raw.CellFaceOther(cell, item.face, rowsize(slot));
                        using Kind = Geom::TreeOverset::ActiveFaceKind;
                        if (item.kind == Kind::Neighbor)
                            DNDS_check_throw_info(other != UnInitIndex && item.neighbor == other && numerical.IsActive(other), "Cartesian numerical neighbor is not active");
                        else
                        {
                            DNDS_check_throw_info(item.neighbor == UnInitIndex, "Cartesian physical wall retains a numerical neighbor");
                            DNDS_check_throw_info((item.kind == Kind::PhysicalBoundary && other == UnInitIndex) ||
                                ((item.kind == Kind::PhysicalSolid || (options.activity && item.kind == Kind::OversetHole)) && other != UnInitIndex && !numerical.IsActive(other) && item.zone > 0),
                                "invalid Cartesian boundary incidence");
                        }
                    }
                }
                data = std::make_shared<Detail::FiniteVolumeData>(space, solid, options, std::move(faceRule), std::move(cellRule), mesh.localFaces, communication);
                std::get<Detail::CartesianFiniteVolumeData<dim>>(data->payload).hasFacePenaltyDistances = options.facePenaltyDistances;
                std::get<Detail::CartesianFiniteVolumeData<dim>>(data->payload).axisymmetric = options.axisymmetric;
                std::get<Detail::CartesianFiniteVolumeData<dim>>(data->payload).cellJacobianRange = cellJacobianRange;
                DNDS::SortUnique(data->options.wbapMirrorZones); });
            // Neighbor ranks must integrate a shared face using the same rule.
            // This is a numerical protocol requirement, not optional preflight.
            // geometryOrder does not affect arithmetic affine Cartesian metrics.
            Geom::Setup::AgreeControl(communication, std::array<uint64_t, 4>{uint64_t(dim), uint64_t(data->intOrder), uint64_t(data->faceIntOrder), uint64_t(data->axisymmetric)});
            Geom::Setup::AgreeControl(communication, nlohmann::ordered_json(data->options.wbapMirrorZones).dump());
            data->halo.emplace(data->cells.BuildRowTransferPlan(communication));
            return data;
        }
        template <int dim>
        Geom::EntityWorkPartition CartesianFaceWorkPartition(const Detail::CartesianFiniteVolumeData<dim> &data)
        {
            // Placement prepares and shares this host partition. Never copy
            // topology back from the GPU as an implicit query side effect.
            const auto space = data.space;
            DNDS_check_throw_info(space.Mesh().GetDevice() == R::Device::Host(),
                                  "prepare Cartesian face dependencies before device placement");
            const auto read = space.Mesh().AcquireRead();
            const auto view = read.View();
            const auto solid = data.solid;
            const auto activity = solid.Faces().AcquireRead();
            const CartesianNumericalTopologyView<dim> numerical{view, activity.View(), false};
            Geom::EntityWorkPartition::DependencyRows dependencies{
                space.Cells(), std::vector<std::vector<index>>(size_t(view.ownedCells))};
            for (index cell = 0; cell < view.ownedCells; ++cell)
                for (const auto &incidence : numerical.activeFaces.CellFaces(cell))
                {
                    const auto other = incidence.neighbor;
                    if (other != UnInitIndex)
                    {
                        DNDS_check_throw_info(other >= 0 && other < view.localCells, "Cartesian FV face dependency lacks ghost closure");
                        dependencies.rows[size_t(cell)].push_back(other);
                    }
                }
            // Hole rows have no input dependencies. Keep the common full-row
            // partition contract; numerical operators filter their eligibility.
            return Geom::EntityWorkPartition::Build(space.Cells(), {dependencies}, solid.Publication(),
                                                    [space, solid]
                                                    { space.ValidateFor(space.Mesh()); solid.ValidateFor(space); });
        }
    }
    FiniteVolumePlan FiniteVolumePlan::ConstructMetrics(const Geom::MeshFacade &mesh, FiniteVolumeMetricOptions options)
    {
        return mesh.VisitSource([&](const auto &source) -> FiniteVolumePlan
                                {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                return ConstructMetrics(source, options);
            else
                return CartesianPlan(CartesianMetrics(source, options)); });
    }
    template <int dim>
    FiniteVolumePlan FiniteVolumePlan::ConstructMetrics(const Geom::Cartesian::CartesianCellSpace<dim> &space,
                                                        const Geom::Cartesian::CartesianSolidMask<dim> &solid,
                                                        FiniteVolumeMetricOptions options)
    {
        return CartesianPlan(CartesianMetrics(space, options, &solid));
    }
    FiniteVolumePlan FiniteVolumePlan::CartesianPlan(std::shared_ptr<Detail::FiniteVolumeData> data)
    {
        data->communication->LocalStage([&]
                                        { PrepareCellQuadratures(*data, data->options.cellQuadratures); });
        FiniteVolumePlan plan(data);
        if (data->options.wallDistance)
        {
            const auto wall = WallDistanceSamples::ConstructCartesian(plan, *data->options.wallDistance);
            std::visit([&](auto &payload)
                       { payload.wallDistance = wall; }, data->payload);
        }
        return plan;
    }
    template FiniteVolumePlan FiniteVolumePlan::ConstructMetrics<2>(const Geom::Cartesian::CartesianCellSpace<2> &, const Geom::Cartesian::CartesianSolidMask<2> &, FiniteVolumeMetricOptions);
    template FiniteVolumePlan FiniteVolumePlan::ConstructMetrics<3>(const Geom::Cartesian::CartesianCellSpace<3> &, const Geom::Cartesian::CartesianSolidMask<3> &, FiniteVolumeMetricOptions);
    template <int dim>
    FiniteVolumePlan FiniteVolumePlan::WithCartesianSolid(const Geom::Cartesian::CartesianSolidMask<dim> &solid) const
    {
        using Payload = Detail::CartesianFiniteVolumeData<dim>;
        DNDS_check_throw_info(_data, "cannot update an empty Cartesian plan");
        std::shared_ptr<Detail::FiniteVolumeData> updated;
        _data->communication->LocalStage([&]
                                         {
            Validate();
            const auto *source = std::get_if<Payload>(&_data->payload);
            DNDS_check_throw_info(source && Device() == R::Device::Host() && solid.GetDevice() == Device() &&
                                      !_data->options.activity && !source->wallDistance,
                                  "solid replacement requires bare host Cartesian metrics");
            // Both material publication and cell ordering must agree.
            // Equal extents alone cannot justify reusing a time-method field.
            solid.ValidateFor(source->space);
            updated = std::make_shared<Detail::FiniteVolumeData>(*_data);
            std::get<Payload>(updated->payload).solid = solid;
            updated->workPartition.reset(); });
        return FiniteVolumePlan(std::move(updated));
    }
    template FiniteVolumePlan FiniteVolumePlan::WithCartesianSolid<2>(const Geom::Cartesian::CartesianSolidMask<2> &) const;
    template FiniteVolumePlan FiniteVolumePlan::WithCartesianSolid<3>(const Geom::Cartesian::CartesianSolidMask<3> &) const;

    Geom::MeshFacade FiniteVolumePlan::MeshOwnerFacade() const
    {
        Validate();
        return std::visit([](const auto &payload) -> Geom::MeshFacade
                          {
            if constexpr (std::is_same_v<std::decay_t<decltype(payload)>, Detail::UnstructuredFiniteVolumeData>)
                return Geom::MeshFacade(payload.mesh);
            else
                return Geom::MeshFacade(payload.space); }, _data->payload);
    }
    bool FiniteVolumePlan::IsCartesian() const { return !_data->IsUnstructured(); }
    bool FiniteVolumePlan::SameNumericalDomain(const FiniteVolumePlan &other) const
    {
        Validate();
        other.Validate();
        if (!_data->dofs.Same(other._data->dofs) || _data->options.activity != other._data->options.activity)
            return false;
        return std::visit([](const auto &left, const auto &right) -> bool
                          {
            if constexpr (!std::is_same_v<std::decay_t<decltype(left)>, std::decay_t<decltype(right)>>)
                return false;
            else if constexpr (std::is_same_v<std::decay_t<decltype(left)>, Detail::UnstructuredFiniteVolumeData>)
                return true;
            else
                return left.solid.Publication() == right.solid.Publication(); }, _data->payload, other._data->payload);
    }
    const OversetCellRows *FiniteVolumePlan::OversetRows() const
    {
        if (!_data->options.activity)
            return nullptr;
        (void)CellWorkPartition();
        return &*_data->oversetRows;
    }

    Geom::EntityWorkPartition FiniteVolumePlan::CellWorkPartition() const
    {
        Validate();
        std::call_once(_data->partitionOnce, [&]
                       {
            if (const auto &activity = _data->options.activity)
            {
                const auto read = activity->AcquireRead();
                const auto view = read.HostView();
                Geom::EntityWorkPartition::DependencyRows dependencies{
                    _data->cells, std::vector<std::vector<index>>(size_t(view.ownedCells))};
                auto &rows = _data->oversetRows.emplace();
                for (index cell=0; cell<view.ownedCells; ++cell)
                {
                    if (!view.IsActive(cell))
                    {
                        rows.inactive.push_back(cell);
                        continue;
                    }
                    rows.all.push_back(cell);
                    for (const auto &face : view.CellFaces(cell))
                        if (face.neighbor != UnInitIndex)
                            dependencies.rows[cell].push_back(face.neighbor);
                }
                _data->workPartition.emplace(Geom::EntityWorkPartition::Build(_data->cells,{dependencies},
                    activity->Publication(),[activity]{activity->Validate();}));
                for (auto cell : _data->workPartition->Core())
                    if (view.IsActive(cell)) rows.core.push_back(cell);
                rows.dependent = _data->workPartition->HaloDependent();
                rows.allShape = R::RowSelectionShape::FromIndices(rows.all,view.ownedCells);
                return;
            }
            if (_data->workPartition) return;
            _data->workPartition.emplace(std::visit([&](const auto &payload) -> Geom::EntityWorkPartition
                                                  {
                if constexpr (std::is_same_v<std::decay_t<decltype(payload)>, Detail::UnstructuredFiniteVolumeData>)
                    return Geom::EntityWorkPartition::CellNodeCell(*payload.mesh);
                else
                    return CartesianFaceWorkPartition(payload); }, _data->payload)); });
        _data->workPartition->ValidateFor(_data->cells);
        return *_data->workPartition;
    }
}
