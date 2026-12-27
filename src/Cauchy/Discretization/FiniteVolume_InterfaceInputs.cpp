#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/PublicationPin.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeBoundaryKernels.hpp"
#include "Cauchy/State/CPU/FieldKernels.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/State/MeanStateCheck.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Execution/EagerCopy.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Interface/CUDA/InterfacePacketKernels.hpp"
#endif
#include "Geom/Interface/BoundaryInterface.hpp"
#include "Geom/Quadratures/Quadrature.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    void Detail::BoundaryPointLayout::PlaceInterfaceRows(R::ExecutionContext context)
    {
        const auto read = faces.Read();
        const auto ranges = read.View<R::FixedRows<1, 1>>();
        bool any = false;
        for (index i = 0; i < ranges.RowCount(); ++i)
            any = any || ranges(i, 0).interface;
        if (!any)
            return;
        R::Array<uint8_t> centers(R::RowLayout::Dense(ranges.RowCount(), 1));
        R::Array<uint8_t> samples(R::RowLayout::Dense(quadratureRows, 1));
        {
            auto c = centers.Write(), q = samples.Write();
            const auto center = c.View<R::FixedRows<1>>(), points = q.View<R::FixedRows<1>>();
            index next = 0;
            for (index i = 0; i < ranges.RowCount(); ++i)
            {
                const auto range = ranges(i, 0);
                DNDS_check_throw_info(range.quadratureBegin == next && range.quadratureCount >= 0 &&
                                          range.quadratureCount <= quadratureRows - next,
                                      "inconsistent interface quadrature range");
                center(i, 0) = range.interface;
                for (index k = 0; k < range.quadratureCount; ++k)
                    points(next++, 0) = range.interface;
            }
            DNDS_check_throw_info(next == quadratureRows, "incomplete interface quadrature range");
        }
        deviceInterfaceFaces.emplace(centers.To(context.device, context));
        deviceInterfaceQuadrature.emplace(samples.To(context.device, context));
    }

    namespace
    {
        /// Materialize a requested matching/debug snapshot under its caller's
        /// owner. Ordinary boundary kernels use the compact CFV/face registry;
        /// no persistent duplicate point/normal table belongs to FiniteVolume.
        R::Array<BoundaryPoint> BoundarySnapshot(Geom::UnstructuredMesh &mesh,
                                                 const Detail::BoundaryPointLayout &layout, bool centers)
        {
            const auto meshRead = mesh.AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto topology = meshRead.HostView();
            const auto faceRead = layout.faces.Read();
            const auto faces = faceRead.View<R::FixedRows<1, 1>>();
            R::Array<BoundaryPoint> result(R::RowLayout::Dense(centers ? faces.RowCount() : layout.quadratureRows, 1));
            auto write = result.Write();
            const auto output = write.template View<R::FixedRows<1>>();
            for (index iBoundary = 0; iBoundary < faces.RowCount(); ++iBoundary)
            {
                const auto range = faces(iBoundary, 0);
                if (!centers && !range.quadratureCount)
                    continue;
                const auto element = topology.GetFaceElement(range.face);
                Geom::tSmallCoords coords;
                topology.GetCoordsOnFace(range.face, coords);
                Geom::tPoint meanNormal = Geom::tPoint::Zero(), geometricNormal = Geom::tPoint::Zero();
                const auto normalAt = [&](const auto &shape)
                {
                    const auto jacobian = Geom::Elem::ShapeJacobianCoordD01Nj(coords, shape);
                    return topology.Dimension() == 2 ? Geom::FacialJacobianToNormVec<2>(jacobian) : Geom::FacialJacobianToNormVec<3>(jacobian);
                };
                if (centers)
                {
                    const Geom::Elem::Quadrature measure(element, layout.meanIntegrationOrder);
                    for (int q = 0; q < measure.GetNumPoints(); ++q)
                    {
                        const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, layout.meanIntegrationOrder, q);
                        const auto normal = normalAt(shape);
                        const auto point = Geom::Elem::PPhysicsCoordD01Nj(coords, shape);
                        geometricNormal += normal * measure.GetWeight(q);
                        meanNormal += normal * measure.GetWeight(q) * (layout.axisymmetric ? point[1] : 1.);
                    }
                    if (meanNormal.squaredNorm() == 0)
                        meanNormal = geometricNormal;
                    DNDS_check_throw_info(meanNormal.allFinite() && meanNormal.norm() > 0, "invalid boundary snapshot normal");
                    meanNormal.normalize();
                }
                const int count = centers ? 1 : int(range.quadratureCount);
                for (int q = 0; q < count; ++q)
                {
                    const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, centers ? 1 : layout.integrationOrder, q);
                    const Geom::tPoint point = Geom::Elem::PPhysicsCoordD01Nj(coords, shape);
                    Geom::tPoint normal = centers ? meanNormal : Geom::tPoint(normalAt(shape).normalized());
                    const index row = centers ? iBoundary : range.quadratureBegin + q;
                    const auto parents = topology.FaceCells(range.face);
                    DNDS_check_throw_info(parents[0] == range.cell || parents[1] == range.cell, "boundary receiver is not a face parent");
                    if (parents[0] != range.cell)
                        normal = -normal;
                    output(row, 0) = {range.cell, range.face, centers ? -1 : q, range.zone, {point[0], point[1], point[2]}, {normal[0], normal[1], normal[2]}, range.interface};
                }
            }
            return result;
        }
        template <int dim>
        R::Array<BoundaryPoint> BoundarySnapshot(const CartesianDomainSource<dim> &source,
                                                 const Detail::BoundaryPointLayout &layout, bool centers)
        {
            const auto geometry = source.space.Mesh().AcquireRead();
            const auto mesh = geometry.View();
            const auto faceRead = layout.faces.Read();
            const auto faces = faceRead.View<R::FixedRows<1, 1>>();
            const Geom::Elem::Quadrature rule(Geom::Elem::Element{dim == 2 ? Geom::Elem::Line2 : Geom::Elem::Quad4}, layout.integrationOrder);
            R::Array<BoundaryPoint> result(R::RowLayout::Dense(centers ? faces.RowCount() : layout.quadratureRows, 1));
            auto write = result.Write();
            const auto output = write.View<R::FixedRows<1>>();
            for (index boundary = 0; boundary < faces.RowCount(); ++boundary)
            {
                const auto range = faces(boundary, 0);
                if (!centers && !range.quadratureCount)
                    continue;
                const auto parents = mesh.FaceCells(range.face);
                const index cell = range.cell;
                const index leaf = source.numbering->CellToLeaf(cell);
                const int side = parents[0] == leaf ? 0 : 1;
                DNDS_check_throw_info(leaf >= 0 && leaf < mesh.ownedCells && parents[side] == leaf,
                                      "boundary snapshot requires the owned receiver");
                auto normal = mesh.FaceGeometry(range.face).normal;
                if (side)
                    for (auto &value : normal)
                        value = -value;
                const int count = centers ? 1 : int(range.quadratureCount);
                DNDS_check_throw_info(centers || count == rule.GetNumPoints(), "boundary snapshot quadrature differs from its packet");
                for (int q = 0; q < count; ++q)
                {
                    Geom::Cartesian::Point<dim - 1> reference{};
                    if (!centers)
                    {
                        const auto [point, weight] = rule.GetQuadraturePointInfo(q);
                        for (int axis = 0; axis < dim - 1; ++axis)
                            reference[axis] = point[axis];
                    }
                    const auto coordinate = mesh.FacePointInParent(range.face, unsigned(side), reference);
                    BoundaryPoint value{};
                    value.cell = static_cast<LocalIndex>(cell);
                    value.face = range.face;
                    value.quadrature = centers ? -1 : q;
                    value.zone = range.zone;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        value.point[axis] = coordinate[axis];
                        value.normal[axis] = normal[axis];
                    }
                    value.interface = range.interface;
                    output(centers ? boundary : range.quadratureBegin + q, 0) = value;
                }
            }
            return result;
        }
        R::Array<BoundaryPoint> BoundarySnapshot(const PreparedDomainGeometry &geometry,
                                                 const Detail::BoundaryPointLayout &layout, bool centers)
        {
            return geometry.VisitSource([&](const auto &source)
                                        {
                if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                    return BoundarySnapshot(*source, layout, centers);
                else
                    return BoundarySnapshot(source, layout, centers); });
        }
        R::ExecutionStream PacketStream(R::EagerEngine &engine, R::Device device,
                                        const std::optional<R::ExecutionStream> &requested)
        {
            if (requested)
            {
                DNDS_check_throw_info(engine.Owns(*requested) && requested->Context().device == device, "boundary packet execution lane differs");
                return *requested;
            }
            if (device == R::Device::Host())
                return engine.CreateCPUStream();
#ifdef DNDS_USE_CUDA
            return engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
#else
            DNDS_check_throw_info(false, "CUDA boundary packet execution is unavailable");
            return {};
#endif
        }
        EquationDofs BuildPacketRows(const EquationSchema &schema, index rows,
                                     const std::string &name, R::Device device)
        {
            index components = 0;
            for (const auto &block : schema.blocks)
                components += index(block.components.size());
            const Algebra::DofSpace space(size_t(rows), 0, name);
            return EquationDofs::Coupled(
                schema,
                Algebra::DofField<real>(
                    space, Runtime::RowLayout::Dense(0, components), device),
                "equation");
        }
        void Snapshot(const EquationDofs &values, std::vector<uint64_t> &versions,
                      std::vector<uint64_t> &shapes)
        {
            versions.clear();
            shapes.clear();
            versions.reserve(size_t(values.PhysicalFieldNumber()));
            shapes.reserve(size_t(values.PhysicalFieldNumber()));
            for (index iField = 0; iField < values.PhysicalFieldNumber(); ++iField)
            {
                const auto &array = values.PhysicalField(iField).Owned();
                versions.push_back(array.Version());
                shapes.push_back(array.ShapeVersion());
            }
        }
        bool Current(const EquationDofs &values,
                     const std::vector<uint64_t> &versions,
                     const std::vector<uint64_t> &shapes)
        {
            if (versions.size() != size_t(values.PhysicalFieldNumber()) ||
                shapes.size() != versions.size())
                return false;
            for (index iField = 0; iField < values.PhysicalFieldNumber(); ++iField)
            {
                const auto &array = values.PhysicalField(iField).Owned();
                if (versions[size_t(iField)] != array.Version() ||
                    shapes[size_t(iField)] != array.ShapeVersion())
                    return false;
            }
            return true;
        }
    }
    Geom::BoundaryPatch FiniteVolume::BuildBoundaryPatch(int zone) const
    {
        std::vector<index> selected;
        {
            auto read = _data->geometry.UnstructuredOwner()->AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto view = read.HostView();
            for (index iBnd = 0; iBnd < view.NumBnd(); ++iBnd)
                if (view.GetBndZone(iBnd) == zone)
                    selected.push_back(iBnd);
        }
        return Geom::BoundaryPatch::Create(_data->geometry.UnstructuredOwner(), selected);
    }
    std::vector<BoundaryPoint> FiniteVolume::BoundaryPoints() const
    {
        Metrics().Validate();
        const auto read = ReadBoundaryPoints();
        const auto view = read.View<Runtime::FixedRows<1>>();
        std::vector<BoundaryPoint> result(view.RowCount());
        for (index iRow = 0; iRow < view.RowCount(); ++iRow)
            result[iRow] = view(iRow, 0);
        return result;
    }
    std::vector<BoundaryPoint> FiniteVolume::BoundaryFaces() const
    {
        Metrics().Validate();
        const auto read = ReadBoundaryFaces();
        const auto view = read.View<Runtime::FixedRows<1>>();
        std::vector<BoundaryPoint> result(view.RowCount());
        for (index iRow = 0; iRow < view.RowCount(); ++iRow)
            result[iRow] = view(iRow, 0);
        return result;
    }
    Runtime::Array<BoundaryPoint>::ReadLease FiniteVolume::ReadBoundaryPoints() const
    {
        Metrics().Validate();
        return BoundarySnapshot(_data->geometry, *_data->boundaryLayout, false).Read();
    }
    Runtime::Array<BoundaryPoint>::ReadLease FiniteVolume::ReadBoundaryFaces() const
    {
        Metrics().Validate();
        return BoundarySnapshot(_data->geometry, *_data->boundaryLayout, true).Read();
    }
    bool FiniteVolume::HasInterfaces() const { return _data->hasInterfaces; }
    BoundaryInputs FiniteVolume::BuildBoundaryInputs(
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
        std::optional<R::ExecutionStream> stream) const
    {
        Metrics().Validate();
        DNDS_check_throw_info(_data->equation.HasMixture() == bool(workers),
                              "interface packet needs exactly its equation chemistry backend");
        const auto rans = _data->equation.HasRANS()
                              ? RANSStateView{_data->equation.RANS().Kind(), _data->equation.RANS().ComponentNumber()}
                              : RANSStateView{};
        auto admissibility = std::make_shared<const AdmissibilityPolicy>(
            _data->equation, _data->settings.numerics.densityFloor,
            _data->settings.numerics.temperatureFloor,
            _data->settings.numerics.sensibleEnergyFloor,
            _data->settings.numerics.pressureFloor, rans,
            workers ? workers->Acquire()
                    : Physics::Chemistry::ChemicalWorkerPool::Lease{});
        BoundaryInputs input(
            BuildPacketRows(_data->equation.Schema(),
                            _data->boundaryLayout->quadratureRows,
                            "boundary quadrature", Device()),
            BuildPacketRows(_data->equation.Schema(),
                            _data->boundaryLayout->faces.RowCount(),
                            "boundary face centers", Device()),
            _data->equation.PropertyKey(), std::move(admissibility));
        input._layout = _data->boundaryLayout;
        if (_data->fluxPolicy.UsesDESDissipation() && HasInterfaces())
        {
            input._shields.emplace(BoundaryInputs::Shields{
                R::Array<real>(R::RowLayout::Dense(input._layout->quadratureRows, 1), Device()),
                R::Array<real>(R::RowLayout::Dense(input._layout->faces.RowCount(), 1), Device()),
                {}});
            if (Device() != R::Device::Host())
                input._shields->invalid.emplace(R::RowLayout::Dense(1, 1), Device());
        }
        BeginBoundaryUpdate(input, stream);
        return input;
    }
    BoundaryInputs FiniteVolume::CopyBoundaryRows(
        const BoundaryInputs &input, R::EagerEngine &engine, const R::ExecutionStream &lane) const
    {
        ValidateBoundaryInputs(input, input.Time());
        BoundaryInputs frozen(
            EquationDofOperations::NewVector(input._quadrature),
            EquationDofOperations::NewVector(input._faceCenters),
            input._property, input._admissibility);
        frozen._layout = input._layout;
        if (input._shields)
        {
            const auto copy = [&](const R::Array<real> &source)
            {
                R::Array<real> destination(source.Layout(), Device());
                auto buffer = destination.Storage();
                R::CopyAsync(engine, lane, source.Storage(), buffer);
                return destination;
            };
            frozen._shields.emplace(BoundaryInputs::Shields{copy(input._shields->quadrature), copy(input._shields->centers), {}});
            if (Device() != R::Device::Host())
                frozen._shields->invalid.emplace(R::RowLayout::Dense(1, 1), Device());
        }
        frozen._consumerLayout = _data->boundaryLayout;
        frozen._publication = std::make_shared<BoundaryInputs::PublicationSlot>();
        EquationDofOperations::Copy(engine, lane, frozen._quadrature, input._quadrature);
        EquationDofOperations::Copy(engine, lane, frozen._faceCenters, input._faceCenters);
        return frozen;
    }
    BoundaryInputs FiniteVolume::FreezeBoundaryInputs(
        const BoundaryInputs &input, std::optional<R::ExecutionStream> stream) const
    {
        auto engine = stream ? stream->LockEngine() : R::EagerEngine{};
        const auto lane = PacketStream(engine, Device(), stream);
        auto frozen = CopyBoundaryRows(input, engine, lane);
        PublishBoundaryInputs(frozen, input.Time(), input.Epoch(),
                              input.InterfaceSources(), lane);
        return frozen;
    }
    void FiniteVolume::ValidateBoundaryLayout(const BoundaryInputs &input) const
    {
        Metrics().Validate();
        DNDS_check_throw_info(input._layout && input._layout->geometry && input._layout->geometry->IsCurrent() &&
                                  (input._layout == _data->boundaryLayout || input._consumerLayout == _data->boundaryLayout),
                              "boundary packet point order or geometry differs");
        DNDS_check_throw_info(input._property == _data->equation.PropertyKey() &&
                                  input._admissibility,
                              "boundary packet physical model differs");
        const auto validate = [&](const EquationDofs &values, index rows)
        {
            values.RequireSchema(_data->equation.Schema());
            DNDS_check_throw_info(values.Device() == Device() &&
                                      values.Space().OwnedRows() == size_t(rows) &&
                                      values.Space().GhostRows() == 0,
                                  "boundary packet requires compatible equation rows and placement");
            for (index iField = 0; iField < values.PhysicalFieldNumber(); ++iField)
                DNDS_check_throw_info(
                    !values.PhysicalField(iField).Owned().Layout().IsVariable(),
                    "boundary packet field needs uniform rows");
        };
        validate(input._quadrature, input._layout->quadratureRows);
        validate(input._faceCenters, input._layout->faces.RowCount());
    }
    void FiniteVolume::BeginBoundaryUpdate(BoundaryInputs &input, std::optional<R::ExecutionStream> stream) const
    {
        ValidateBoundaryLayout(input);
        DNDS_check_throw_info(input._layout == _data->boundaryLayout,
                              "only the provider may begin an aliased boundary update");
        input._publication = std::make_shared<BoundaryInputs::PublicationSlot>();
        if (Device() != R::Device::Host() || stream)
        {
            auto engine = stream ? stream->LockEngine() : R::EagerEngine{};
            const auto lane = PacketStream(engine, Device(), stream);
            EquationDofOperations::Fill(engine, lane, input._quadrature, std::numeric_limits<real>::quiet_NaN());
            EquationDofOperations::Fill(engine, lane, input._faceCenters, std::numeric_limits<real>::quiet_NaN());
            if (input._shields)
                for (auto *array : {&input._shields->quadrature, &input._shields->centers})
                    R::SubmitArrays(engine, lane, [](R::ExecutionContext context, auto values)
                                    {
#ifdef DNDS_USE_CUDA
                        if (context.device.space==R::MemorySpace::CUDA)
                            return CUDA::ClearShield(context,values);
#endif
                        for(index i=0;i<values.RowCount();++i) values(i,0)=std::numeric_limits<real>::quiet_NaN(); }, R::WriteAs<R::FixedRows<1>>(*array));
            if (!stream)
                engine.Synchronize();
            return;
        }
        if (input._shields)
            for (auto *array : {&input._shields->quadrature, &input._shields->centers})
            {
                auto write = array->Write();
                for (index i = 0; i < array->RowCount(); ++i)
                    write.View()(i, 0) = std::numeric_limits<real>::quiet_NaN();
            }
        for (auto *values : {&input._quadrature, &input._faceCenters})
        {
            auto write = values->WriteOwned();
            const auto layout = write.ComponentLayout();
            const auto rows = layout.View();
            CPU::FillRows(rows, rows.ComponentNumber(), std::numeric_limits<real>::quiet_NaN());
        }
    }
    void FiniteVolume::PublishBoundaryInputs(
        BoundaryInputs &input, real time, StateEpoch epoch,
        std::vector<BoundaryInterfaceSource> sources, std::optional<R::ExecutionStream> stream) const
    {
        ValidateBoundaryLayout(input);
        DNDS_check_throw_info(input._publication && !input.Published() && std::isfinite(time), "boundary publication needs a begun update and finite physical time");
        // PP POLICY -- an interface packet is a frozen complete mean-like point
        // state. Compressible flow/species satisfy the stored-state simplex
        // and clipped EOS/T invariant. ACM accepts any finite relative pressure
        // and velocity. Both families apply their model-specific RANS bounds.
        // Sampling keeps the transported composition intact.
        const auto validate = [&](const EquationDofs &values, bool centers)
        {
            const auto read = values.ReadOwned();
            const auto layout = read.ComponentLayout();
            const auto ranges = input._layout->faces.Read();
            RequireNumericalSuccess(CPU::ValidateInterfacePacketRanges(layout.View(), ranges.View<R::FixedRows<1, 1>>(),
                                                                       centers, input._admissibility->View()),
                                    "ValidateInterfacePacketRows");
        };
        if (Device() == R::Device::Host())
        {
            if (stream)
                stream->Record().WaitHost();
            validate(input._quadrature, false);
            validate(input._faceCenters, true);
        }
        else
        {
            auto engine = stream ? stream->LockEngine() : R::EagerEngine{};
            const auto lane = PacketStream(engine, Device(), stream);
            const auto check = [&](const EquationDofs &values, bool centers, std::shared_ptr<MeanStateCheck> &checker)
            {
                const index rows = index(values.Space().OwnedRows());
                if (!rows || !input._layout->deviceInterfaceFaces)
                    return; // An omitted section has no required rows to validate.
                if (!checker)
                {
                    const auto &active = centers ? input._layout->deviceInterfaceFaces : input._layout->deviceInterfaceQuadrature;
                    checker = std::make_shared<MeanStateCheck>(values.Space(), *input._admissibility, lane.Context(), active);
                }
                RequireNumericalSuccess(checker->Evaluate({engine, lane}, values), "ValidateInterfacePacketRows");
            };
            check(input._quadrature, false, input._quadratureCheck);
            check(input._faceCenters, true, input._faceCheck);
#ifdef DNDS_USE_CUDA
            if (input._shields)
            {
                auto &shields = *input._shields;
                DNDS_check_throw_info(shields.invalid && input._layout->deviceFaces, "missing resident interface shield validation storage");
                R::SubmitArrays(engine, lane, CUDA::CheckShield, R::ReadAs<R::FixedRows<1, 1>>(*input._layout->deviceFaces),
                                R::ReadAs<R::FixedRows<1>>(shields.quadrature), R::ReadAs<R::FixedRows<1>>(shields.centers),
                                R::WriteAs<R::FixedRows<1>>(*shields.invalid));
                lane.Record().WaitHost();
                const auto host = shields.invalid->To(R::Device::Host(), lane.Context());
                DNDS_check_throw_info(!host.Read().View()(0, 0), "invalid interface DES shield");
            }
#endif
            // A rank with no interface faces has no numerical checker to retire its
            // queued copies. Publish the final mutation versions on that lane.
            if (!input._layout->deviceInterfaceFaces)
                lane.Record().WaitHost();
        }
        for (const auto &source : sources)
        {
            DNDS_check_throw_info(
                source.donorDomain >= 0 && source.receiverDomain >= 0 &&
                    source.routeGeneration > 0 && source.routeOwner,
                "boundary interface source is incomplete");
            source.donorPose.Validate();
            source.receiverPose.Validate();
        }
        BoundaryInputs::Publication publication{time, epoch};
        publication.sources = std::move(sources);
        if (input._shields && Device() == R::Device::Host())
        {
            const auto q = input._shields->quadrature.Read(), c = input._shields->centers.Read();
            const auto faces = input._layout->faces.Read();
            const auto valid = [](real x)
            { return x >= 0 && x <= 1; };
            for (index i = 0; i < input._layout->faces.RowCount(); ++i)
            {
                const auto range = faces.View()(i, 0);
                if (!range.interface)
                    continue;
                DNDS_check_throw_info(valid(c.View()(i, 0)), "invalid interface center DES shield");
                for (index j = 0; j < range.quadratureCount; ++j)
                    DNDS_check_throw_info(valid(q.View()(range.quadratureBegin + j, 0)), "invalid interface quadrature DES shield");
            }
        }
        if (input._shields)
            publication.shieldVersions = {input._shields->quadrature.Version(), input._shields->centers.Version()};
        Snapshot(input._quadrature, publication.versions, publication.shapes);
        Snapshot(input._faceCenters, publication.faceVersions,
                 publication.faceShapes);
        std::atomic_store(&input._publication->value,
                          std::make_shared<const BoundaryInputs::Publication>(std::move(publication)));
    }
    void FiniteVolume::ValidateBoundaryInputs(const BoundaryInputs &input, real time) const
    {
        const R::ExecutionContext context{Device(), nullptr};
        const auto unused = R::Completion::FromExternalCompletion(context);
        const Detail::PublicationPin read(input._quadrature.ReadOwned(context), unused);
        const Detail::PublicationPin faceRead(input._faceCenters.ReadOwned(context), unused);
        ValidateBoundaryPublication(input, time);
    }
    void FiniteVolume::ValidateBoundaryPublication(const BoundaryInputs &input, real time) const
    {
        ValidateBoundaryLayout(input);
        // Active writers have not advanced their generations yet.
        // The immediate wrapper or queued declared operands must establish
        // read access; this function checks provenance, never readiness.
        const auto publication = input.Published();
        DNDS_check_throw_info(publication && publication->time == time &&
                                  (!input._shields || (input._shields->quadrature.Version() == publication->shieldVersions[0] &&
                                                       input._shields->centers.Version() == publication->shieldVersions[1])) &&
                                  Current(input._quadrature, publication->versions,
                                          publication->shapes) &&
                                  Current(input._faceCenters,
                                          publication->faceVersions,
                                          publication->faceShapes),
                              "boundary packet is unpublished, stale, modified or from another physical stage");
    }
    BoundaryInputs FiniteVolume::AliasBoundaryInputs(const BoundaryInputs &input) const
    {
        Metrics().Validate();
        DNDS_check_throw_info(input._layout && input._layout->geometry && input._layout->geometry->SameDomain(_data->geometry),
                              "boundary alias requires the same live numerical domain");
        const R::ExecutionContext context{Device(), nullptr};
        const auto unused = R::Completion::FromExternalCompletion(context);
        const Detail::PublicationPin read(input._quadrature.ReadOwned(context), unused);
        const Detail::PublicationPin faceRead(input._faceCenters.ReadOwned(context), unused);
        const auto publication = input.Published();
        DNDS_check_throw_info(publication &&
                                  Current(input._quadrature,
                                          publication->versions,
                                          publication->shapes) &&
                                  Current(input._faceCenters,
                                          publication->faceVersions,
                                          publication->faceShapes),
                              "cannot alias an unpublished or modified boundary packet");
        if (input._layout != _data->boundaryLayout)
        {
            const auto source = input._layout->faces.Read(), target = _data->boundaryLayout->faces.Read();
            const auto a = source.View<R::FixedRows<1, 1>>(), b = target.View<R::FixedRows<1, 1>>();
            DNDS_check_throw_info(a.RowCount() == b.RowCount(), "boundary alias face counts differ");
            const bool needsQuadrature = _data->boundaryLayout->quadratureRows != 0;
            if (needsQuadrature)
                DNDS_check_throw_info(input._layout->integrationOrder == _data->boundaryLayout->integrationOrder &&
                                          input._layout->quadratureRows == _data->boundaryLayout->quadratureRows,
                                      "boundary alias lacks the required quadrature section");
            for (index i = 0; i < a.RowCount(); ++i)
            {
                const auto x = a(i, 0), y = b(i, 0);
                DNDS_check_throw_info(x.face == y.face && x.interface == y.interface &&
                                          (!needsQuadrature || (x.quadratureBegin == y.quadratureBegin && x.quadratureCount == y.quadratureCount)),
                                      "boundary alias face order or requested rows differ");
            }
        }
        auto alias = input;
        // Keep the provider's superset alive. A center-only pMG consumer never
        // repacks or destroys quadrature values still needed by a fine reader.
        alias._consumerLayout = _data->boundaryLayout;
        ValidateBoundaryInputs(alias, alias.Time());
        return alias;
    }
}
