#include "Geom/Geometry/MeshEdit.hpp"
#include "Geom/Geometry/CoordinateEditBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <sstream>
#include "Geom/Geometry/DetachedGeometry.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Geom
{
    namespace
    {
        template <class F>
        Runtime::ArrayPair<real> GeometryRows(const UnstructuredMeshView &view, F &&value)
        {
            Runtime::ArrayPair<real> result{
                Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(view.NumNode()), 3)),
                Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(view.NumNodeGhost()), 3))};
            auto owned = result.owned.Write(), ghost = result.ghost.Write();
            // Internal callers supply immutable affine/mask operations. The
            // arbitrary user callback entry below deliberately stays serial.
            OMP::ForSetupRows(0, view.NumNodeProc(), [&](index node)
                              {
                const tPoint point = value(node);
                auto output = node < view.NumNode() ? owned.BorrowRow(size_t(node)) : ghost.BorrowRow(size_t(node - view.NumNode()));
                for (size_t component = 0; component < 3; ++component)
                    output[component] = point[component]; });
            return result;
        }
    }

    void UnstructuredMesh::PublishNativeGeometry(std::shared_ptr<const UnstructuredMeshState> prepared,
                                                 Runtime::VersionStamp sourceStamp, Runtime::Change changes)
    {
        const auto communication = prepared ? prepared->PreparationCommunication() : PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        Runtime::CommunicationDetail::AgreePolicy(mpi.comm, checks);
        CheckCollectiveMutationAvailable(checks);
        std::shared_ptr<UnstructuredMeshState> next;
        FieldTransferDetail::LocalStage(mpi, communication, [&]
                                        { next = MeshEdit::PrepareGeometry(*this, prepared, sourceStamp); });
        MeshEdit::CommitGeometry(*this, std::move(next), changes);
    }

    std::shared_ptr<UnstructuredMeshState> MeshEdit::PrepareGeometry(
        const UnstructuredMesh &mesh, const std::shared_ptr<const UnstructuredMeshState> &prepared,
        const Runtime::VersionStamp &stamp)
    {
        stamp.Validate();
        DNDS_check_throw_info(mesh.HasNativeState() && prepared, "native geometry publication requires source and destination");
        DNDS_check_throw_info(mesh.versions.CanMutate(), "mesh geometry publication blocked by a reader, writer or failed transition");
        prepared->Validate();
        return std::shared_ptr<UnstructuredMeshState>(new UnstructuredMeshState(*prepared));
    }

    void MeshEdit::CommitGeometry(UnstructuredMesh &mesh, std::shared_ptr<UnstructuredMeshState> next, Runtime::Change changes)
    {
        MeshMutationToken mutation(&mesh, mesh.versions, changes);
        // No fallible array construction remains. Bind post-commit generations
        // and swap handles before releasing the writer lock via Commit().
        next->BindPreparedEpoch(mesh.versions, mutation.Underlying());
        mesh._nativeState.Store(std::move(next));
        mesh._nativeSmoothing.Reset();
        mutation.Commit();
    }

    namespace
    {
        // Every binding is already in flight, including the empty owners.
        void Retire(std::vector<Runtime::TransferOperation> &operations)
        {
            for (auto &operation : operations)
                operation.Wait();
        }

        struct CoordinateLane : Setup::MeshMember
        {
            const CoordinateEditBatch::Input &input;
            EntitySpace nodes;
            Runtime::VersionStamp stamp;
            std::optional<MeshReadAccess> read;
            std::vector<std::array<real, 3>> values;
            std::shared_ptr<UnstructuredMeshState> next;
            int changed = 0;
            bool selected = false;
            std::shared_ptr<const UnstructuredMeshState> candidate;
            std::vector<uint8_t> marks;

            explicit CoordinateLane(const CoordinateEditBatch::Input &input)
                : MeshMember(input.mesh.getMPI()), input(input), nodes(input.mesh.Entities(EntityKind::Node)),
                  stamp(input.mesh.versions.Stamp()) {}

            std::string Describe() const
            {
                std::ostringstream out;
                out << int(input.method) << '/' << input.components << '/' << std::hexfloat << input.threshold << '/' << nodes.ChecksCollectivePreflight();
                if (input.method == CoordinateEditBatch::Method::Rigid || input.method == CoordinateEditBatch::Method::Affine)
                {
                    for (int i = 0; i < 9; ++i)
                        out << '/' << input.linear.data()[i];
                    for (int i = 0; i < 3; ++i)
                        out << '/' << input.offset[i];
                }
                if (input.method == CoordinateEditBatch::Method::Boundary)
                    out << '/' << input.volumeBoundary;
                return out.str();
            }

            DNDS_LOCAL_OPERATOR void Prepare()
            {
                auto &mesh = input.mesh;
                DNDS_check_throw_info(mesh.versions.CanMutate(), "coordinate edit requires a writable mesh");
                DNDS_check_throw_info(input.method == CoordinateEditBatch::Method::Callback ||
                                          input.method == CoordinateEditBatch::Method::NearPlane ||
                                          input.method == CoordinateEditBatch::Method::Rigid ||
                                          input.method == CoordinateEditBatch::Method::Affine ||
                                          input.method == CoordinateEditBatch::Method::Boundary,
                                      "invalid coordinate edit method");
                DNDS_check_throw_info((input.method != CoordinateEditBatch::Method::NearPlane || (input.components >= 0 && input.components <= 7)) &&
                                          std::isfinite(input.threshold) && input.threshold >= 0,
                                      "invalid coordinate edit options");
                DNDS_check_throw_info(input.method != CoordinateEditBatch::Method::Callback || bool(input.transform), "missing coordinate callback");
                read.emplace(mesh.AcquireRead(mesh.CurrentNativeRequirements()));
                const auto view = read->HostView();
                DNDS_check_throw_info(input.method != CoordinateEditBatch::Method::Callback || !view.IsPeriodic(),
                                      "arbitrary native coordinate transforms require nonperiodic topology; use ApplyGeometryTransform for periodic rigid transforms");
                if (input.method == CoordinateEditBatch::Method::Rigid || input.method == CoordinateEditBatch::Method::Affine)
                {
                    const auto &linear = input.linear;
                    const auto &offset = input.offset;
                    DNDS_check_throw_info(linear.allFinite() && offset.allFinite(), "geometry transform must be finite");
                    if (input.method == CoordinateEditBatch::Method::Rigid)
                        candidate = TransformNativeGeometry(*mesh.CurrentNativeState(), linear, input.threshold);
                    else
                    {
                        const auto determinant = linear.determinant();
                        DNDS_check_throw_info(std::isfinite(determinant) && determinant > 0, "affine transform must preserve orientation");
                        const Eigen::Matrix3d inverse = linear.inverse();
                        DNDS_check_throw_info(inverse.allFinite(), "affine geometry inverse is not finite");
                        auto frame = view.Periodic();
                        for (size_t image = 0; image < frame.rotation.size(); ++image)
                        {
                            const Eigen::Matrix3d rotation = linear * frame.rotation[image].map() * inverse;
                            DNDS_check_throw_info(rotation.allFinite() && (!view.IsPeriodic() ||
                                                                           ((rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() < 1e-10 &&
                                                                            std::abs(rotation.determinant() - 1.0) < 1e-10)),
                                                  "affine transform makes a periodic rotation nonrigid");
                            frame.rotation[image].map() = rotation;
                            frame.rotationCenter[image].map() = (linear * frame.rotationCenter[image].map() + offset).eval();
                            frame.translation[image].map() = (linear * frame.translation[image].map()).eval();
                            DNDS_check_throw_info(frame.rotationCenter[image].map().allFinite() && frame.translation[image].map().allFinite(), "affine frame overflowed");
                        }
                        auto coordinates = GeometryRows(view, [&](index row) -> tPoint
                                                        {
                            tPoint point = linear * view.Coord(row) + offset;
                            DNDS_check_throw_info(point.allFinite(), "affine coordinate overflowed");
                            return point; });
                        candidate = mesh.CurrentNativeState()->WithGeometry(std::move(coordinates), {}, frame);
                    }
                    changed = 1;
                    return;
                }
                if (input.method == CoordinateEditBatch::Method::Boundary)
                {
                    DNDS_check_throw_info(bool(input.componentForZone), "missing boundary component callback");
                    marks.assign(size_t(nodes.NumLocal()), 0);
                    const index count = input.volumeBoundary ? view.NumBnd() : view.NumCell();
                    for (index row = 0; row < count; ++row)
                    {
                        const auto zone = input.volumeBoundary ? view.GetBndInfo(row).zone : view.GetCellInfo(row).zone;
                        const int component = input.componentForZone(zone);
                        DNDS_check_throw_info(component >= 0 && component <= 3, "rectification component must be zero or one through three");
                        if (!component)
                            continue;
                        selected = true;
                        const auto cone = input.volumeBoundary ? view.BoundaryNodes(row) : view.CellNodes(row);
                        for (auto node : cone)
                        {
                            DNDS_check_throw_info(node >= 0 && node < nodes.NumLocal(), "native rectification node is unavailable");
                            marks[size_t(node)] |= uint8_t(1u << (component - 1));
                        }
                    }
                    return;
                }
                values.resize(size_t(nodes.NumOwned()));
                for (index row = 0; row < nodes.NumOwned(); ++row)
                {
                    tPoint point = view.Coord(row);
                    if (input.method == CoordinateEditBatch::Method::Callback)
                    {
                        point = input.transform(point);
                    }
                    else
                        for (int component = 0; component < 3; ++component)
                            if ((input.components & (1 << component)) && std::abs(point[component]) < input.threshold)
                            {
                                changed |= point[component] != 0;
                                point[component] = 0;
                            }
                    DNDS_check_throw_info(point.allFinite(), "native coordinate callback produced nonfinite values");
                    std::copy_n(point.data(), 3, values[size_t(row)].data());
                }
                if (input.method == CoordinateEditBatch::Method::Callback)
                    changed = 1;
            }

            DNDS_LOCAL_OPERATOR void MarkChanges(const Runtime::Array<uint8_t>::ReadLease &owned,
                                                 const Runtime::Array<uint8_t>::ReadLease &ghost,
                                                 index &oi, index &gi)
            {
                const auto view = read->HostView();
                for (index i = 0; i < nodes.NumLocal(); ++i)
                {
                    const auto mask = i < nodes.NumOwned() ? owned.View()(oi++, 0) : ghost.View()(gi++, 0);
                    marks[size_t(i)] = mask;
                    for (int c = 0; c < 3; ++c)
                        if (mask & (1u << c))
                            changed |= view.Coord(i)[c] != 0;
                }
            }
        };
    }

    void CoordinateEditBatch::Apply(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                    const std::vector<std::optional<Input>> &inputs)
    {
        DNDS_check_throw_info(control, "coordinate edits require a control context");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<CoordinateLane> batch(mpi, control, inputs);
        if (inputs.empty())
            return;
        MPI::LocalStage(mpi, [&]
                        {
            for (size_t i = 0; i < batch.members.size(); ++i)
                for (size_t j = 0; j < i; ++j)
                    DNDS_check_throw_info(&batch.members[i].get().input.mesh != &batch.members[j].get().input.mesh,
                                          "coordinate edit slots must refer to distinct meshes");
            for (CoordinateLane &lane : batch.members) lane.Prepare(); });
        // Only selected boundaries and changed owner maps need a route.
        // Post both independent directions together. The forward mask is
        // the sole consumer of the reverse OR into canonical owner rows.
        enum : int
        {
            None,
            Coordinates,
            Mask
        };
        const auto work = batch.Maxima([](const CoordinateLane &lane)
                                       {
            if (lane.selected) return int(Mask);
            return lane.changed && (lane.input.method == Method::Callback || lane.input.method == Method::NearPlane)
                       ? int(Coordinates) : int(None); });
        const bool masks = std::find(work.begin(), work.end(), Mask) != work.end();
        const bool values = std::find(work.begin(), work.end(), Coordinates) != work.end();
        auto compile = [&](int kind)
        {
            std::vector<Setup::EntityHaloBatch::Space> spaces;
            MPI::LocalStage(mpi, [&]
                            {
                spaces.resize(inputs.size());
                for (CoordinateLane &lane : batch.members)
                    if (work[lane.slot] == kind)
                        spaces[lane.slot] = {std::cref(lane.nodes),lane.mpi.comm}; });
            return Setup::EntityHaloBatch::Compile(control, spaces);
        };
        Runtime::Array<real> valueRows(Runtime::RowLayout::Dense(0, 3)), ghostRows(Runtime::RowLayout::Dense(0, 3));
        std::vector<Runtime::TransferBinding> bindings;
        if (values)
        {
            auto route = compile(Coordinates);
            MPI::LocalStage(mpi, [&]
                            {
                bindings.reserve(2);
                valueRows = Runtime::Array<real>(Runtime::RowLayout::Dense(route.SourceRows(),3));
                ghostRows = Runtime::Array<real>(Runtime::RowLayout::Dense(route.DestinationRows(),3));
                auto write = valueRows.Write();
                index row = 0;
                for (const CoordinateLane &lane : batch.members)
                    if (work[lane.slot] == Coordinates)
                        for (const auto &value : lane.values) std::copy_n(value.data(),3,write.BorrowData(row++)); });
            Runtime::PayloadPlan forward(route, valueRows.Layout(), ghostRows.Layout(), Runtime::ElementSchema::Arithmetic<real>());
            bindings.push_back(forward.Bind(valueRows, ghostRows, Runtime::TransferTransport::Direct));
        }
        std::optional<Runtime::RowTransferPlan> maskRoute;
        Runtime::Array<uint8_t> owned, ghost;
        if (masks)
        {
            maskRoute = compile(Mask);
            MPI::LocalStage(mpi, [&]
                            {
                bindings.reserve(2);
                owned = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(maskRoute->SourceRows(),1));
                ghost = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(maskRoute->DestinationRows(),1));
                auto a = owned.Write(), b = ghost.Write();
                index oi = 0, gi = 0;
                for (CoordinateLane &lane : batch.members)
                    if (work[lane.slot] == Mask)
                    {
                        for (index i = 0; i < lane.nodes.NumOwned(); ++i) a.View()(oi++, 0) = lane.marks[size_t(i)];
                        for (index i = 0; i < lane.nodes.NumGhost(); ++i) b.View()(gi++, 0) = lane.marks[size_t(i + lane.nodes.NumOwned())];
                    } });
            Runtime::PayloadPlan reverse(maskRoute->Reverse(), ghost.Layout(), owned.Layout(), Runtime::ElementSchema::Arithmetic<uint8_t>());
            bindings.push_back(reverse.Bind(ghost, owned, Runtime::Reducer::Builtin<uint8_t>(Runtime::Reduction::BitOr), Runtime::TransferTransport::Direct));
        }
        if (masks || values)
        {
            auto operations = Runtime::TransferGroup(control, std::move(bindings)).Begin();
            Retire(operations);
        }
        if (masks)
        {
            ghost = Setup::Transfer(*maskRoute, owned);
            MPI::LocalStage(mpi, [&]
                            {
                auto a = owned.Read(), b = ghost.Read();
                index oi = 0, gi = 0;
                for (CoordinateLane &lane : batch.members)
                    if (work[lane.slot] == Mask) lane.MarkChanges(a,b,oi,gi); });
        }
        const auto changed = batch.Maxima([](const CoordinateLane &lane)
                                          { return lane.changed; });
        MPI::LocalStage(mpi, [&]
                        {
            const auto allOwned = valueRows.Read(), allGhost = ghostRows.Read();
            index firstOwned = 0, firstGhost = 0;
            for (CoordinateLane &lane : batch.members)
            {
                if (!changed[lane.slot]) { lane.read.reset(); continue; }
                auto &mesh = lane.input.mesh;
                if (lane.input.method == CoordinateEditBatch::Method::Boundary)
                {
                    const auto view = lane.read->HostView();
                    auto rows = GeometryRows(view, [&](index row) -> tPoint
                    {
                        tPoint point = view.Coord(row);
                        for (int c = 0; c < 3; ++c) if (lane.marks[size_t(row)] & (1u << c)) point[c] = 0;
                        return point;
                    });
                    lane.candidate = mesh.CurrentNativeState()->WithGeometry(std::move(rows), {}, view.Periodic());
                }
                if (lane.candidate)
                {
                    lane.read.reset();
                    lane.next = MeshEdit::PrepareGeometry(mesh, lane.candidate, lane.stamp);
                    continue;
                }
                Runtime::ArrayPair<real> rows{
                    Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(lane.nodes.NumOwned()), 3)),
                    Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(lane.nodes.NumGhost()), 3))};
                {
                    auto owned = rows.owned.Write(), ghost = rows.ghost.Write();
                    for (index row = 0; row < lane.nodes.NumOwned(); ++row)
                        std::copy_n(allOwned.BorrowData(firstOwned++), 3, owned.BorrowData(row));
                    for (index row = 0; row < lane.nodes.NumGhost(); ++row)
                        std::copy_n(allGhost.BorrowData(firstGhost++), 3, ghost.BorrowData(row));
                }
                auto candidate = mesh.CurrentNativeState()->WithGeometry(std::move(rows), {}, lane.read->HostView().Periodic());
                lane.read.reset();
                lane.next = MeshEdit::PrepareGeometry(mesh, candidate, lane.stamp);
            } }, "another rank rejected coordinate edits");
        for (CoordinateLane &lane : batch.members)
            if (changed[lane.slot])
                MeshEdit::CommitGeometry(lane.input.mesh, std::move(lane.next),
                                         Runtime::Change::Geometry | Runtime::Change::Values | Runtime::Change::Interface | Runtime::Change::Allocation);
    }

    void UnstructuredMesh::TransformNativeCoords(const std::function<tPoint(const tPoint &)> &transform)
    {
        const auto communication = PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        CoordinateEditBatch::Apply(Runtime::CommunicationContext::Duplicate(mpi.comm, checks),
                                   {CoordinateEditBatch::Input{*this, transform}});
    }

    std::shared_ptr<const UnstructuredMeshState> TransformNativeGeometry(
        const UnstructuredMeshState &current, const Eigen::Matrix3d &rotation, real scale)
    {
        DNDS_check_throw_info(rotation.allFinite() && std::isfinite(scale) && scale > 0 &&
                                  (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() < 1e-10 &&
                                  std::abs(rotation.determinant() - 1.0) < 1e-10,
                              "geometry transform requires a proper rotation and positive scale");
        const auto view = current.BorrowHostView();
        const bool rotate = !(rotation.array() == Eigen::Matrix3d::Identity().array()).all();
        auto transform = [&](const tPoint &point) -> tPoint
        {
            // Preserve the legacy pure scale/rotation operation order.
            // Identity matrix products can erase signed zero; a combined
            // transform explicitly rotates first, then scales the result.
            const tPoint rotated = rotate ? tPoint((rotation * point).eval()) : point;
            return scale == 1.0 ? rotated : tPoint((scale * rotated).eval());
        };
        auto coordinates = GeometryRows(view, [&](index node)
                                        { return transform(view.Coord(node)); });
        std::optional<Runtime::ArrayPair<real>> walls;
        if (view.HasNodeWallDist())
            walls = GeometryRows(view, [&](index node)
                                 { return transform(view.NodeWallDist(node)); });
        auto frame = view.Periodic();
        if (rotate)
            for (auto &r : frame.rotation)
                r.map() = (rotation * r.map() * rotation.transpose()).eval();
        for (auto &center : frame.rotationCenter)
            center.map() = transform(center.map());
        for (auto &translation : frame.translation)
            translation.map() = transform(translation.map());
        return current.WithGeometry(std::move(coordinates), std::move(walls), frame);
    }

    void UnstructuredMesh::ApplyGeometryTransform(const Eigen::Matrix3d &rotation, real scale)
    {
        const auto communication = PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        CoordinateEditBatch::Input input{*this, {}, CoordinateEditBatch::Method::Rigid, 0, scale};
        input.linear = rotation;
        CoordinateEditBatch::Apply(Runtime::CommunicationContext::Duplicate(mpi.comm, checks), {input});
    }

    void UnstructuredMesh::ApplyAffineGeometryTransform(const Eigen::Matrix3d &linear, const tPoint &offset)
    {
        const auto communication = PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        CoordinateEditBatch::Input input{*this, {}, CoordinateEditBatch::Method::Affine};
        input.linear = linear;
        input.offset = offset;
        CoordinateEditBatch::Apply(Runtime::CommunicationContext::Duplicate(mpi.comm, checks), {input});
    }

    void UnstructuredMesh::RectifyNearPlaneCoordinates(int components, real threshold)
    {
        const auto communication = PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        CoordinateEditBatch::Apply(Runtime::CommunicationContext::Duplicate(mpi.comm, checks),
                                   {CoordinateEditBatch::Input{*this, {}, CoordinateEditBatch::Method::NearPlane, components, threshold}});
    }

    void UnstructuredMesh::RectifyBoundaryCoordinates(std::function<int(t_index)> componentForZone,
                                                      bool volumeBoundary)
    {
        const auto communication = PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        CoordinateEditBatch::Input input{*this, {}, CoordinateEditBatch::Method::Boundary};
        input.componentForZone = std::move(componentForZone);
        input.volumeBoundary = volumeBoundary;
        CoordinateEditBatch::Apply(Runtime::CommunicationContext::Duplicate(mpi.comm, checks), {input});
    }
}
