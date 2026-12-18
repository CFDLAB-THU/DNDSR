#include "CartesianPeriodicFixture.hpp"
#include "Geom/Cartesian/SizeField.hpp"
#include "Geom/Cartesian/CartesianClosure.hpp"
#include "Geom/Cartesian/CartesianAdjacency.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include "DNDS/Serializer/SerializerJSON.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include <filesystem>
#include <random>
#include <unistd.h>

namespace
{
    namespace T = CartesianPeriodicTest;
    namespace C = T::C;
    namespace D = T::D;
    namespace R = T::R;
    using T::I;
    template <int dim>
    void Balance(const std::vector<T::Key<dim>> &keys, C::PeriodicAxes<dim> periodic, D::BalanceMode mode)
    {
        unsigned images = 1;
        for (int axis = 0; axis < dim; ++axis)
            images *= 3;
        for (const auto &a : keys)
            for (const auto &b : keys)
                for (unsigned ordinal = 0; ordinal < images; ++ordinal)
                {
                    unsigned code = ordinal;
                    int codimension = 0;
                    bool intersects = true;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        const int image = int(code % 3) - 1;
                        code /= 3;
                        if (!periodic.enabled[axis] && image)
                            intersects = false;
                        const int64_t lower = std::max(int64_t(a.anchor[axis]), int64_t(b.anchor[axis]) + image * (int64_t(1) << T::Height));
                        const int64_t upper = std::min(int64_t(a.anchor[axis]) + (int64_t(1) << (T::Height - a.level)),
                                                       int64_t(b.anchor[axis]) + image * (int64_t(1) << T::Height) + (int64_t(1) << (T::Height - b.level)));
                        intersects = intersects && lower <= upper;
                        codimension += lower == upper;
                    }
                    if (intersects && codimension > 0 && codimension <= std::min(dim, int(mode)))
                        CHECK(std::abs(int(a.level) - int(b.level)) <= 1);
                }
    }
    template <int dim>
    void Topology(const C::CartesianCellSpace<dim> &space)
    {
        const auto &mesh = space.Mesh();
        const auto keys = T::Keys(mesh.Topology());
        const auto read = mesh.AcquireRead();
        const auto view = read.HostView();
        const auto facadeRead = T::G::MeshFacade(space).AcquireRead();
        const auto facade = facadeRead.HostView();
        const auto axes = T::Axes(mesh.Root());
        I seamIncidences = 0, self = 0, split = 0, incidenceCount = 0;
        double ownedArea = 0, incidenceArea = 0;
        for (I cell = 0; cell < view.ownedCells; ++cell)
        {
            auto expected = T::Contacts(view.CellKey(cell), keys, mesh.Periodic(), view.height);
            const auto faces = view.CellFaces(cell);
            incidenceCount += I(faces.size());
            REQUIRE(faces.size() == expected.size());
            T::Point closed = T::Point::Zero();
            std::set<I> unique;
            for (I slot = 0; slot < I(faces.size()); ++slot)
            {
                const I face = faces[slot], other = view.OtherCell(cell, face, slot);
                REQUIRE(other >= 0);
                const auto parent = view.FaceParentSlot(cell, slot);
                const auto map = view.FaceInCell(cell, face, slot);
                const auto found = std::find_if(expected.begin(), expected.end(), [&](const auto &contact)
                                                { return contact.side == map.boxSide && contact.other == view.CellKey(other); });
                REQUIRE(found != expected.end());
                const auto contact = *found;
                expected.erase(found);
                const double area = contact.Area(mesh.Root(), view.height);
                CHECK(view.FaceGeometry(face).measure == doctest::Approx(area).epsilon(2e-14));
                const auto normal = view.OutwardNormal(cell, face, slot);
                const T::Point expectedNormal = (map.boxSide % 2 ? 1 : -1) * axes.col(map.boxSide / 2);
                C::Point<dim - 1> eta;
                T::Point extended = T::Point::Zero();
                for (int axis = 0; axis < dim - 1; ++axis)
                    eta[axis] = extended[axis] = -.37 + .21 * axis;
                const auto point = view.FacePointInParent(face, parent, eta);
                const auto mapped = view.CellPoint(cell, view.FaceReferenceInCell(cell, face, slot, eta));
                const auto reference = contact.PointAt(mesh.Root(), extended, view.height);
                const auto publicMap = facade.IncidenceMap(cell, DNDS::rowsize(slot), extended);
                const auto materialKey = view.IntegrationFaceKeyInParent(face, parent);
                for (int axis = 0; axis < dim; ++axis)
                    CHECK(materialKey.anchor[axis] == contact.lower[axis]);
                CHECK(publicMap.measure == doctest::Approx(std::ldexp(area, -(dim - 1))).epsilon(4e-13));
                const auto otherPoint = view.FacePointInParent(face, 1 - parent, eta);
                const auto shifted = view.MapNeighborPoint(face, parent, otherPoint);
                const auto delta = view.NeighborCenterDisplacement(cell, slot);
                T::Point shift = T::Point::Zero();
                for (int axis = 0; axis < dim; ++axis)
                    shift += mesh.Root().side * contact.image[axis] * axes.col(axis);
                const T::Point expectedDelta = T::Center(mesh.Root(), contact.other, view.height) + shift - T::Center(mesh.Root(), view.CellKey(cell), view.height);
                for (int axis = 0; axis < dim; ++axis)
                {
                    CHECK(point[axis] == doctest::Approx(reference[axis]).epsilon(4e-13).scale(1));
                    CHECK(mapped[axis] == doctest::Approx(reference[axis]).epsilon(4e-13).scale(1));
                    CHECK(shifted[axis] == doctest::Approx(reference[axis]).epsilon(4e-13).scale(1));
                    CHECK(normal[axis] == doctest::Approx(expectedNormal[axis]).epsilon(3e-14).scale(1));
                    CHECK(publicMap.point[axis] == doctest::Approx(reference[axis]).epsilon(4e-13).scale(1));
                    CHECK(publicMap.normal[axis] == doctest::Approx(expectedNormal[axis]).epsilon(3e-14).scale(1));
                    CHECK(delta[axis] == doctest::Approx(expectedDelta[axis]).epsilon(4e-13).scale(1));
                    CHECK(view.NeighborImage(face, parent)[axis] == contact.image[axis]);
                    closed[axis] += area * normal[axis];
                }
                CHECK(view.IsPeriodicFace(face) == contact.Periodic());
                if (contact.Periodic())
                {
                    ++seamIncidences;
                    incidenceArea += area;
                }
                if (view.CellKey(cell).level != contact.other.level)
                    ++split;
                if (other == cell)
                {
                    ++self;
                    CHECK_THROWS(view.FaceInCell(cell, face));
                    CHECK(view.NormalDistance(cell, face) == doctest::Approx(view.CellSide(cell)).epsilon(2e-14));
                }
                unique.insert(face);
            }
            CHECK(expected.empty());
            CHECK(closed.norm() < 3e-13);
            if (keys.size() == 1)
                CHECK(unique.size() == dim);
        }
        for (I face = 0; face < view.ownedFaces; ++face)
            if (view.IsPeriodicFace(face))
            {
                const auto key = view.IntegrationFaceKey(face);
                CHECK(key.anchor[key.axis] == 0);
                ownedArea += std::pow(std::ldexp(mesh.Root().side, -int(key.level)), dim - 1);
            }
        MPI_Allreduce(MPI_IN_PLACE, &ownedArea, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &incidenceArea, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        CHECK(ownedArea == doctest::Approx(dim * std::pow(mesh.Root().side, dim - 1)).epsilon(3e-13));
        CHECK(incidenceArea == doctest::Approx(2 * ownedArea).epsilon(3e-13));
        CHECK(T::Global(seamIncidences) > 0);
        if (keys.size() == 1)
        {
            CHECK(T::Global(self) == 2 * dim);
            CHECK(space.Cells().NumGhost() == 0);
            const C::CartesianClosure<dim> closure(space, D::BalanceMode::Full, 1);
            if (view.ownedCells)
                CHECK(closure.ReadNeighbors().View()[0].size() == (dim == 2 ? 8 : 26));
        }
        if (std::any_of(keys.begin(), keys.end(), [&](const auto &key)
                        { return key.level != keys.front().level; }))
            CHECK(T::Global(split) > 0);
        for (bool cached : {false, true})
        {
            const C::CartesianAdjacency<dim> adjacency(space, cached);
            const auto incidence = adjacency.AcquireRead();
            const auto topology = incidence.Incidence();
            for (I cell = 0; cell < view.ownedCells; ++cell)
                for (I slot = 0; slot < I(view.CellFaces(cell).size()); ++slot)
                    CHECK(topology.CellFaceOther(cell, view.CellFaces(cell)[slot], DNDS::rowsize(slot)) == view.OtherCell(cell, view.CellFaces(cell)[slot], slot));
        }
        // Material donor fields use one row per canonical key, even when a
        // receiving cell sees several images of that same donor.
        T::G::EntityField<uint32_t> field(space.Cells(), R::Array<uint32_t>(R::RowLayout::Dense(space.Cells().NumOwned(), dim + 1)));
        {
            auto values = field.Write(space.Cells());
            for (I cell = 0; cell < view.ownedCells; ++cell)
            {
                const auto key = view.CellKey(cell);
                for (int axis = 0; axis < dim; ++axis)
                    values.View()(cell, axis) = key.anchor[axis];
                values.View()(cell, dim) = key.level;
            }
        }
        const auto route = field.BuildHaloRoute(space.Cells());
        auto binding = route.Bind(field, space.Cells());
        binding.Begin().Wait();
        const auto ghosts = binding.GhostValues().Read();
        for (I cell = view.ownedCells; cell < view.localCells; ++cell)
        {
            const auto key = view.CellKey(cell);
            for (int axis = 0; axis < dim; ++axis)
                CHECK(ghosts.View()(cell - view.ownedCells, axis) == key.anchor[axis]);
            CHECK(ghosts.View()(cell - view.ownedCells, dim) == key.level);
        }
        const C::CartesianFaceSpace<dim> faceSpace(space);
        CHECK(T::Global(faceSpace.Faces().NumOwned()) * 2 == T::Global(incidenceCount));
    }

    template <int dim>
    void Sizing(D::SfcOrdering order)
    {
        const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, T::Height, 1, order);
        C::PeriodicAxes<dim> periodic;
        periodic.enabled.fill(true);
        C::CartesianRoot<dim> root;
        C::Box<dim> box;
        box.lower.fill(.02);
        box.upper.fill(.2);
        box.lower[0] = 0;
        C::SizeUpdateSettings settings{1. / 16, 4, true, true, T::Height + 1};
        const auto update = [&](auto input, const auto &field, uint64_t version, bool full, const std::vector<C::Box<dim>> &dirty)
        {
            auto controls = settings;
            controls.fullScan = full;
            return C::PrepareSizeUpdate<dim>(std::move(input), root, field, version, controls, dirty, nullptr, {}, {}, nullptr, periodic);
        };
        for (const auto mode : {D::BalanceMode::Face, D::BalanceMode::FaceEdge, D::BalanceMode::Full})
        {
            settings.balanceMode = mode;
            const auto field = C::BoxSize<dim>(box, 1. / 16, .5, 1);
            const auto refined = update(tree, field, 1, true, {});
            settings.allowCoarsening = false;
            const auto localRefined = update(tree, field, 1, false, {box});
            CHECK(T::Keys(localRefined) == T::Keys(refined));
            settings.allowCoarsening = true;
            const auto keys = T::Keys(refined);
            Balance(keys, periodic, mode);
            bool oppositeRefined = false;
            for (const auto &key : keys)
            {
                const auto span = uint32_t(1) << (T::Height - key.level);
                oppositeRefined |= key.anchor[0] + span == (1u << T::Height) && key.level > 1;
                for (const auto &contact : T::Contacts(key, keys, periodic))
                    CHECK(std::abs(int(key.level) - int(contact.other.level)) <= 1);
            }
            CHECK(oppositeRefined);
            CHECK(periodic.IsBalanced(refined, mode));
            const auto stable = update(refined, field, 1, false, {});
            CHECK(stable.Generation() == refined.Generation());
            CHECK(T::Keys(stable) == keys);
            auto movedBox = box;
            movedBox.lower[0] = .8;
            movedBox.upper[0] = 1;
            const auto movedField = C::BoxSize<dim>(movedBox, 1. / 16, .5, 2);
            // Coarsening dirty support includes former balance-only cells and
            // candidate parents, as required by the retained-placement API.
            C::Box<dim> dirty;
            dirty.lower.fill(0);
            dirty.upper.fill(1);
            const auto moved = update(refined, movedField, 2, false, {dirty});
            const auto rebuilt = update(tree, movedField, 2, true, {});
            CHECK(T::Keys(moved) == T::Keys(rebuilt));
            Balance(T::Keys(moved), periodic, mode);
            CHECK(periodic.IsBalanced(moved, mode));
            auto distributed = moved.Repartition(moved.WeightedCuts(std::vector<double>(size_t(moved.OwnedCount()), 1.)));
            const auto coarse = update(distributed, C::ConstantSize<dim>(.5, 3), 3, true, {});
            CHECK(T::Keys(coarse) == T::Keys(tree));
            CHECK(periodic.IsBalanced(coarse, mode));
        }
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        if (mpi.size > 1)
        {
            auto bad = periodic;
            if (mpi.rank == 0)
                bad.enabled[0] = false;
            CHECK_THROWS(C::CartesianTreeMesh<dim>::Build(tree, root, nullptr, {}, bad));
        }
        CHECK_NOTHROW(C::CartesianTreeMesh<dim>::Build(tree, root, nullptr, {}, periodic));
    }
    template <int dim>
    void ContactPass(D::SfcOrdering order, D::BalanceMode mode)
    {
        const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
        using Tree = D::DistributedDyadicTree<dim>;
        auto tree = Tree::Uniform(context, T::Height, 1, order);
        std::mt19937 random(233 + tree.Rank());
        for (int round = 0; round < 3; ++round)
        {
            std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
            for (I row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto node = tree.OwnedNode(row);
                refine[size_t(row)] = node.anchor == std::array<uint32_t, dim>{} || random() % 11 == 0;
            }
            tree = tree.RefineOwned(refine);
        }
        C::PeriodicAxes<dim> periodic;
        periodic.enabled[0] = true;
        periodic.enabled[dim - 1] = mode == D::BalanceMode::Full;

        // Reference closure uses the original closed boxes and periodic
        // image enumeration. No contact-pass probes participate.
        auto reference = tree;
        for (unsigned round = 0; round <= T::Height; ++round)
        {
            std::vector<T::Key<dim>> nodes;
            for (I row = 0; row < reference.OwnedCount(); ++row)
                nodes.push_back(reference.OwnedNode(row));
            std::vector<uint8_t> flags(nodes.size());
            const auto hits = reference.BoundaryLeafNeighbors(nodes, mode);
            const auto read = hits.leaves.Read();
            for (size_t row = 0; row < nodes.size(); ++row)
                for (const auto &other : read.View()[I(row)])
                    if (other.key.level > nodes[row].level + 1)
                        flags[row] = 1;
            periodic.Contacts(reference, nodes, mode, [&](size_t row, const auto &other, const auto &, unsigned)
                              { if (other.key.level > nodes[row].level + 1) flags[row] = 1; });
            const auto next = reference.RefineOwned(flags);
            if (next.Generation() == reference.Generation())
                break;
            reference = next;
        }
        D::LeafFaceContacts<dim> faces;
        D::BalanceCounters stats;
        constexpr size_t budget = 31;
        const auto balanced = tree.Balance(mode, T::Height, &stats, false, periodic.Mask(), &faces, budget);
        CHECK(stats.queries.peakPending <= budget);
        CHECK(stats.queries.peakReceived <= budget);
        CHECK(faces.Matches(balanced, periodic.Mask()));
        CHECK_FALSE(faces.Matches(balanced, 0));
        const auto keys = T::Keys(balanced);
        CHECK(keys == T::Keys(reference));
        CHECK(balanced.Directory().Cuts() == reference.Directory().Cuts());
        CHECK(balanced.Generation() == reference.Generation());
        for (I cell = 0; cell < balanced.OwnedCount(); ++cell)
        {
            auto expected = T::Contacts(balanced.OwnedNode(cell), keys, periodic);
            for (unsigned side = 0; side < 2 * dim; ++side)
            {
                const auto &row = faces[size_t(cell) * 2 * dim + side];
                for (unsigned slot = 0; slot < row.count; ++slot)
                {
                    const auto &other = row.neighbors[slot];
                    const auto it = std::find_if(expected.begin(), expected.end(), [&](const auto &contact)
                                                 { return contact.other == other.key && contact.side == side; });
                    CHECK(it != expected.end());
                    if (it != expected.end())
                        expected.erase(it);
                    CHECK(other.owner == balanced.Directory().Owner(balanced.Codec().Interval(other.key).begin));
                }
            }
            CHECK(expected.empty());
        }
        D::TreeQueryCounters queries;
        C::CartesianTreeMesh<dim>::Build(balanced, {}, &queries, {}, periodic, &faces);
        CHECK(queries.probes == 0);
        const auto copy = Tree::FromOwnedArray(context, T::Height, order, balanced.OwnedKeys(), balanced.Generation());
        CHECK_FALSE(faces.Matches(copy, periodic.Mask()));
        C::CartesianTreeMesh<dim>::Build(copy, {}, &queries, {}, periodic, &faces);
        CHECK(T::Global(I(queries.probes)) > 0);
        C::CartesianTreeMesh<dim>::Build(balanced, {}, &queries, {}, {}, &faces);
        CHECK(T::Global(I(queries.probes)) > 0);
    }

    template <int dim>
    void Archive(D::SfcOrdering order)
    {
        T::Fixture<dim> fixture(order, 1, true, true);
        const auto &mesh = fixture.space.Mesh();
        const auto context = mesh.Topology().Context();
        const DNDS::MPIInfo mpi(context->Communicator());
        auto holes = R::BuildArrayRows<uint8_t>(size_t(mesh.Topology().OwnedCount()), [](size_t)
                                                { return 1; }, [&](size_t row, auto out)
                                                { out[0] = mesh.Topology().OwnedNode(I(row)).anchor[0] == 0; }, 1);
        auto json = std::make_shared<DNDS::Serializer::SerializerJSON>();
        mesh.WriteArchive(json, "/tree", holes, D::BalanceMode::Full);
        R::Array<uint8_t> restoredHoles;
        const auto restored = C::CartesianTreeMesh<dim>::ReadArchive(context, json, "/tree", restoredHoles);
        CHECK(restored.Periodic() == mesh.Periodic());
        CHECK(T::Keys(restored.Topology()) == fixture.keys);
        Topology(C::CartesianCellSpace<dim>::Build(restored));
        // Legacy v1 means bounded topology; no periodic policy is inferred.
        json->GoToPath("/tree");
        std::string text;
        json->ReadString("metadata_json", text);
        auto metadata = nlohmann::json::parse(text);
        metadata["version"] = 1;
        metadata.erase("periodic_mask");
        json->WriteString("metadata_json", metadata.dump());
        const auto legacy = C::CartesianTreeMesh<dim>::ReadArchive(context, json, "/tree", restoredHoles);
        CHECK(legacy.Periodic().Mask() == 0);
        CHECK(T::Keys(legacy.Topology()) == fixture.keys);
        metadata["version"] = 2;
        metadata["periodic_mask"] = 1u << dim;
        json->GoToPath("/tree");
        json->WriteString("metadata_json", metadata.dump());
        CHECK_THROWS(C::CartesianTreeMesh<dim>::ReadArchive(context, json, "/tree", restoredHoles));
        metadata["periodic_mask"] = mesh.Periodic().Mask();
        json->GoToPath("/tree");
        json->WriteString("metadata_json", metadata.dump());
        CHECK_NOTHROW(C::CartesianTreeMesh<dim>::ReadArchive(context, json, "/tree", restoredHoles));
        const auto redistributed = mesh.Rebuilt(mesh.Topology().Repartition(mesh.Topology().WeightedCuts(
            std::vector<double>(size_t(mesh.Topology().OwnedCount()), 1.))));
        CHECK(redistributed.Periodic() == mesh.Periodic());
        Topology(C::CartesianCellSpace<dim>::Build(redistributed));
        int token = mpi.rank == 0 ? int(getpid()) : 0;
        MPI_Bcast(&token, 1, MPI_INT, 0, mpi.comm);
        const auto path = (std::filesystem::temp_directory_path() / ("cart-periodic-" + std::to_string(token) + "-" + std::to_string(dim) + ".h5")).string();
        auto h5 = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
        h5->OpenFile(path, false);
        mesh.WriteArchive(h5, "tree", holes, D::BalanceMode::Full);
        h5->CloseFile();
        h5->OpenFile(path, true);
        const auto split = C::CartesianTreeMesh<dim>::ReadArchive(context, h5, "tree", restoredHoles, DNDS::Serializer::ArrayGlobalOffset_EvenSplit);
        h5->CloseFile();
        CHECK(split.Periodic() == mesh.Periodic());
        CHECK(split.Root().axes == mesh.Root().axes);
        CHECK(T::Keys(split.Topology()) == fixture.keys);
        const auto holeRead = restoredHoles.Read();
        for (I row = 0; row < split.Topology().OwnedCount(); ++row)
            CHECK(holeRead.View()(row, 0) == (split.Topology().OwnedNode(row).anchor[0] == 0));
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
            std::filesystem::remove(path);
    }
}

TEST_CASE("Actual leaf probes agree with box closure and reuse only matching publications")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (const auto mode : {D::BalanceMode::Face, D::BalanceMode::FaceEdge, D::BalanceMode::Full})
        {
            ContactPass<2>(order, mode);
            ContactPass<3>(order, mode);
        }
}

TEST_CASE("Cartesian periodic numerical faces match independent wrapped boxes and material donor halos")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (const unsigned level : {0u, 1u})
        {
            Topology(T::Fixture<2>(order, level, level != 0, true).space);
            Topology(T::Fixture<3>(order, level, level != 0, true).space);
        }
}
TEST_CASE("Cartesian periodic ordinary sizing repairs opposite seams and preserves coarsening policy")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        Sizing<2>(order);
        Sizing<3>(order);
    }
}
TEST_CASE("Cartesian periodic archive versions and repartition preserve policy keys holes and seam identities")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        Archive<2>(order);
        Archive<3>(order);
    }
}
