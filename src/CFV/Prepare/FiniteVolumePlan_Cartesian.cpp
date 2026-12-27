#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/CartesianMetricPreparation.hpp"
#include "DNDS/Runtime/Communication/CommunicationPolicies.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "DNDS/Core/OMP.hpp"
#include <limits>

namespace DNDS::CFV
{
    namespace R = Runtime;

    template <int dim, bool Borrowed>
    void CartesianNumericalTopologyView<dim, Borrowed>::ValidateHostIncidences(bool allowOversetHoles) const
    {
        using Kind = Geom::TreeOverset::ActiveFaceKind;
        ValidateDevice(R::Device::Host());
        DNDS_check_throw_info(!implicitAllActive, "Cartesian FV needs a published activity mask");
        bool all = true;
        for (index cell = 0; cell < mesh.localCells; ++cell)
        {
            const auto flag = activeFaces.active(cell, 0);
            DNDS_check_throw_info(flag <= 1, "Cartesian activity must be Boolean");
            all = all && flag != 0;
        }
        DNDS_check_throw_info(all == activeFaces.allLocalActive, "Cartesian activity summary is stale");
        OMP::ForSetupRows(0, mesh.ownedCells, [&](index cell)
                          {
            const auto raw = mesh.CellFaces(cell);
            const auto row = activeFaces.CellFaces(cell);
            DNDS_check_throw_info(row.size() == (IsActive(cell) ? raw.size() : 0), "Cartesian active row lost a material slot");
            for (index slot = 0; slot < index(row.size()); ++slot)
            {
                const auto &item = row[slot];
                const index face = raw[slot];
                DNDS_check_throw_info(face >= 0 && face < mesh.localFaces && item.face == face && item.slot == slot,
                                      "Cartesian active face or slot mismatch");
                const auto parents = mesh.FaceCells(face);
                DNDS_check_throw_info(parents[item.back ? 0 : 1] == cell &&
                                          item.back == (mesh.FaceParentSlot(cell, slot) == 0),
                                      "Cartesian active face changed parent side");
                const auto other = parents[item.back ? 1 : 0];
                DNDS_check_throw_info(other == UnInitIndex || (other >= 0 && other < index(mesh.cellKeys.RowCount())),
                                      "Cartesian face parent outside geometric closure");
                const bool live = other != UnInitIndex && IsActive(other);
                DNDS_check_throw_info(item.neighbor == (live ? other : UnInitIndex),
                                      "Cartesian active neighbor mismatch");
                if (live)
                    DNDS_check_throw_info(item.kind == Kind::Neighbor && item.zone == mesh.GetFaceZone(face),
                                          "Cartesian active interior has a boundary role");
                else if (other == UnInitIndex)
                    DNDS_check_throw_info(item.kind == Kind::PhysicalBoundary &&
                                              item.zone == mesh.GetFaceZone(face),
                                          "Cartesian exterior boundary role or zone mismatch");
                else
                    DNDS_check_throw_info((item.kind == Kind::PhysicalSolid || (allowOversetHoles && item.kind == Kind::OversetHole)) && item.zone > 0,
                                          "Cartesian inactive parent needs a solid or overset boundary");
            } });
    }
    template void CartesianNumericalTopologyView<2>::ValidateHostIncidences(bool) const;
    template void CartesianNumericalTopologyView<3>::ValidateHostIncidences(bool) const;
    template void CartesianNumericalTopologyRef<2>::ValidateHostIncidences(bool) const;
    template void CartesianNumericalTopologyRef<3>::ValidateHostIncidences(bool) const;

    namespace
    {
        R::Array<real> ReferenceRule(Geom::Elem::ElemType type, int order, const std::string &name)
        {
            const Geom::Elem::Quadrature quadrature(Geom::Elem::Element{type}, order);
            R::Array<real> result(R::RowLayout::Dense(quadrature.GetNumPoints(), 4));
            result.SetName(name, DNDS_ALLOCATION_SITE());
            auto write = result.Write();
            const auto values = write.View<R::FixedRows<4, 4>>();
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
            const auto values = Geom::ReadGeometryRows<4>(read);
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
        using Preparation = Detail::CartesianMetricPreparation;
        using Numbering = Geom::Cartesian::CartesianCellNumbering;

        /// Local geometry carries no numerical communicator. Attach the
        /// admitted context only when constructing the solver's DOF space.
        template <int dim>
        struct CartesianMetricRows
        {
            Geom::Cartesian::CartesianActiveSpace<dim> space;
            Geom::TreeOverset::ActiveCellFaces faces;
            R::Array<real> faceRule, cellRule;
            index faceCount;
            std::array<real, 2> cellJacobianRange;
        };

        template <int dim>
        DNDS_LOCAL_OPERATOR CartesianMetricRows<dim> CartesianMetrics(
            const Preparation::Geometry<dim> &geometry, FiniteVolumeMetricOptions &options)
        {
            auto stage = options.progress.Stage("FV/CartesianMetrics");
            const auto &space = geometry.space;
            const auto &solid = geometry.solid;
            const auto &materialFaces = options.activity ? *options.activity : solid.Faces();
            DNDS_check_throw_info(options.cartesianNumbering, "Cartesian FV setup needs an admitted numerical space");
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
            auto projected = Geom::Cartesian::CartesianActiveSpace<dim>::Build(space, *options.cartesianNumbering);
            auto numericalFaces = materialFaces.Project(*options.cartesianNumbering);
            const auto read = projected.AcquireRead();
            const auto mesh = read.View();
            if (options.axisymmetric)
            {
                for (unsigned corner = 0; corner < (1u << dim); ++corner)
                {
                    real radius = mesh.root.origin[1];
                    for (int axis = 0; axis < dim; ++axis)
                        if ((corner >> axis) & 1u)
                            radius += mesh.root.side * mesh.root.axes[1][axis];
                    DNDS_check_throw_info(std::isfinite(radius) && radius >= 0, "negative Cartesian axisymmetric root radius");
                }
                for (int axis = 0; axis < dim; ++axis)
                    DNDS_check_throw_info(!space.Mesh().Periodic().enabled[axis] ||
                                              std::abs(mesh.root.side * mesh.root.axes[1][axis]) < 1e-12,
                                          "axisymmetric periodic transforms must preserve radius=y");
            }
            const auto activityRead = numericalFaces.AcquireRead();
            const CartesianNumericalTopologyView<dim> numerical{mesh, activityRead.View(), false};
            numerical.ValidateHostIncidences(bool(options.activity));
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
            const auto referenceRule = Geom::ReadGeometryRows<4>(faceRuleRead);
            OMP::ForSetupRows(0, mesh.localFaces, [&](index face)
                              {
                // Geom INTERNAL_ZONE (-1) is not a periodic-BC declaration.
                // Only a one-parent boundary face carries a BC code here.
                DNDS_check_throw_info(mesh.FaceCells(face)[1] != UnInitIndex ||
                                          !Geom::FaceIDIsPeriodic(mesh.GetFaceZone(face)),
                                      "Cartesian FV requires canonical periodic topology before periodic faces can be admitted");
                DNDS_check_throw_info(RepresentableWeights(mesh.FaceJacobian(face), faceWeights),
                                      "Cartesian FV face has unrepresentable mapped quadrature weights");
                if (options.axisymmetric)
                {
                    for (index q = 0; q < faceRule.RowCount(); ++q)
                    {
                        Geom::Cartesian::Point<dim - 1> reference;
                        for (int axis = 0; axis < dim - 1; ++axis) reference[axis] = referenceRule(q, axis);
                        const real weight = mesh.FaceJacobian(face) * referenceRule(q, 3) * mesh.FacePointInParent(face, 0, reference)[1];
                        DNDS_check_throw_info(std::isfinite(weight) && weight >= 0, "invalid Cartesian radial face weight");
                    }
                } });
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
                    for (int axis = 0; axis < dim; ++axis)
                        span += .5 * mesh.CellSide(cell) * std::abs(mesh.root.axes[1][axis]);
                    lower *= center - maximumReferenceCoordinate * span;
                    upper *= center + maximumReferenceCoordinate * span;
                    DNDS_check_throw_info(std::isfinite(mesh.CellVolume(cell) * center) && mesh.CellVolume(cell) * center > 0 &&
                                              RepresentableWeights(lower, cellWeights) && RepresentableWeights(upper, cellWeights),
                                          "unrepresentable Cartesian radial cell measure");
                }
                cellJacobianRange[0] = std::min(cellJacobianRange[0], lower);
                cellJacobianRange[1] = std::max(cellJacobianRange[1], upper);
            }
            if (options.activity)
                options.activity = std::make_shared<const Geom::TreeOverset::ActiveCellFaces>(numericalFaces);
            return {std::move(projected), std::move(numericalFaces), std::move(faceRule),
                    std::move(cellRule), mesh.localFaces, cellJacobianRange};
        }

        /// The bare facade must agree on mask creation before it enters
        /// the all-fluid Geom builder. Explicit and bare callers then share
        /// the one-slot metric and row-admission protocol.
        template <int dim>
        FiniteVolumePlan StandaloneMetrics(const Geom::Cartesian::CartesianCellSpace<dim> &space,
                                           FiniteVolumeMetricOptions options,
                                           OptionalRef<const Geom::Cartesian::CartesianSolidMask<dim>> suppliedSolid = {})
        {
            const auto context = space.Mesh().Topology().Context();
            const MPIInfo control(context->Communicator());
            Geom::Setup::AgreeControl(context, std::array<uint64_t, 2>{dim, bool(suppliedSolid)});
            if (!suppliedSolid)
                MPI::LocalStage(control, [&]
                                {
                    space.ValidateFor(space.Mesh());
                    DNDS_check_throw_info(space.Mesh().GetDevice() == R::Device::Host(), "Cartesian FV preparation requires host geometry"); });
            const auto solid = suppliedSolid ? *suppliedSolid : Geom::Cartesian::CartesianSolidMask<dim>::Prepare(space, {});
            std::vector<std::optional<Preparation::Input>> inputs;
            MPI::LocalStage(control, [&]
                            { inputs.emplace_back(Preparation::Input{Preparation::Geometry<dim>{space, solid}, std::move(options)}); });
            auto result = Preparation::Build(control, std::move(inputs), context);
            return std::move(*result.front());
        }
        template <int dim>
        Geom::EntityWorkPartition CartesianFaceWorkPartition(const Detail::CartesianFiniteVolumeData<dim> &data)
        {
            // Placement prepares and shares this host partition. Never copy
            // topology back from the GPU as an implicit query side effect.
            DNDS_check_throw_info(data.projected.GetDevice() == R::Device::Host(),
                                  "prepare Cartesian face dependencies before device placement");
            const auto read = data.projected.AcquireRead();
            const auto view = read.View();
            const auto solid = data.solid;
            const auto activity = data.numericalFaces.AcquireRead();
            const CartesianNumericalTopologyView<dim> numerical{view, activity.View(), false};
            Geom::EntityWorkPartition::DependencyRows dependencies{
                data.projected.Numbering().Cells(), std::vector<std::vector<index>>(size_t(view.ownedCells))};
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
            // Only moving support can include temporary non-equation rows.
            return Geom::EntityWorkPartition::Build(data.projected.Numbering().Cells(), {dependencies}, solid.Publication(),
                                                    [space = data.projected.LeafSpace(), solid]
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
                return StandaloneMetrics(source, std::move(options)); });
    }
    template <int dim>
    FiniteVolumePlan FiniteVolumePlan::ConstructMetrics(const Geom::Cartesian::CartesianCellSpace<dim> &space,
                                                        const Geom::Cartesian::CartesianSolidMask<dim> &solid,
                                                        FiniteVolumeMetricOptions options)
    {
        return StandaloneMetrics<dim>(space, std::move(options), std::cref(solid));
    }
    void Preparation::Describe(Input &slot, R::CommunicationPolicies::Setting &policy,
                               std::optional<Numbering::Input> &support)
    {
        auto &options = slot.options;
        DNDS::SortUnique(options.wbapMirrorZones);
        std::visit([&](const auto &geometry)
                   {
            const auto &space = geometry.space;
            const auto &solid = geometry.solid;
            space.ValidateFor(space.Mesh());
            solid.ValidateFor(space);
            const auto &faces = options.activity ? *options.activity : solid.Faces();
            faces.Validate();
            DNDS_check_throw_info(space.Mesh().GetDevice() == R::Device::Host() && solid.GetDevice() == R::Device::Host() &&
                                      faces.Cells().SameOrder(space.Cells()) && faces.GetDevice() == R::Device::Host(),
                                  "Cartesian metrics require a host tree and mask in material leaf order");
            if (!options.cartesianNumbering)
                support.emplace(faces);
            policy.context = space.Mesh().Topology().Context();
            policy.collectivePreflight = options.collectivePreflight;
            // Neighbors must integrate their shared face with identical rules
            // even when preflight is disabled.
            const int face = options.faceIntegrationOrder ? options.faceIntegrationOrder : options.integrationOrder;
            policy.protocol = nlohmann::ordered_json::array({
                std::decay_t<decltype(geometry)>::dimension, options.integrationOrder, face, options.axisymmetric,
                options.wbapMirrorZones, bool(options.activity), bool(options.cartesianNumbering),
                bool(options.wallDistance), options.nIterCellSmoothScale}).dump(); }, slot.geometry);
    }

    std::shared_ptr<Detail::FiniteVolumeData> Preparation::Assemble(
        Input &slot, const std::shared_ptr<R::CommunicationContext> &context)
    {
        auto data = std::visit([&](const auto &geometry)
                               {
            constexpr int dim = std::decay_t<decltype(geometry)>::dimension;
            auto rows = CartesianMetrics(geometry, slot.options);
            auto result = std::make_shared<Detail::FiniteVolumeData>(std::move(rows.space), std::move(rows.faces), geometry.solid,
                                                                     std::move(slot.options), std::move(rows.faceRule),
                                                                     std::move(rows.cellRule), rows.faceCount, context);
            auto &cartesian = std::get<Detail::CartesianFiniteVolumeData<dim>>(result->payload);
            cartesian.hasFacePenaltyDistances = result->options.facePenaltyDistances;
            cartesian.axisymmetric = result->options.axisymmetric;
            cartesian.cellJacobianRange = rows.cellJacobianRange;
            return result; }, slot.geometry);
        FiniteVolumePlan::PrepareCellQuadratures(*data, data->options.cellQuadratures);
        return data;
    }

    void Preparation::SampleWalls(const MPIInfo &control, std::shared_ptr<R::CommunicationContext> context,
                                  const std::vector<std::optional<Input>> &slots, const std::vector<size_t> &walls,
                                  const std::vector<std::shared_ptr<FiniteVolumeData>> &metrics,
                                  const std::vector<std::optional<FiniteVolumePlan>> &plans)
    {
        const auto started = MPI_Wtime();
        std::vector<std::optional<CartesianWallInput>> requests;
        MPI::LocalStage(control, [&]
                        {
            requests.resize(plans.size());
            for (auto i : walls)
                requests[i].emplace(CartesianWallInput{*plans[i], *metrics[i]->options.wallDistance}); });
        auto samples = WallDistanceSamples::ConstructCartesianBatch(control, requests, std::move(context));
        MPI::LocalStage(control, [&]
                        {
            // Apportion shared elapsed time once across local participants.
            const auto elapsed = (MPI_Wtime() - started) / std::max<size_t>(1, walls.size());
            for (auto i : walls)
            {
                std::visit([&](auto &payload) { payload.wallDistance = std::move(*samples.at(i)); }, metrics[i]->payload);
                if (slots[i]->seconds) *slots[i]->seconds += elapsed;
            } });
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
            solid.ValidateFor(source->projected.LeafSpace());
            updated = std::make_shared<Detail::FiniteVolumeData>(*_data);
            auto faces = solid.Faces().Project(source->projected.Numbering());
            const auto meshRead = source->projected.AcquireRead();
            const auto faceRead = faces.AcquireRead();
            CartesianNumericalTopologyView<dim>{meshRead.View(), faceRead.View()}.ValidateHostIncidences();
            std::get<Payload>(updated->payload).SetSolid(solid, std::move(faces));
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
                return Geom::MeshFacade(payload.projected.LeafSpace()); }, _data->payload);
    }
    bool FiniteVolumePlan::IsCartesian() const { return !_data->IsUnstructured(); }
    const Geom::Cartesian::CartesianCellNumbering &FiniteVolumePlan::CartesianNumbering() const
    {
        DNDS_check_throw_info(_data && IsCartesian() && _data->options.cartesianNumbering,
                              "Cartesian numbering requires a prepared tree plan");
        return *_data->options.cartesianNumbering;
    }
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
