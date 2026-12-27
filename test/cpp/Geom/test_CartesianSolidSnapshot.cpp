#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/Cartesian/CartesianArchiveBatch.hpp"
#include "Geom/Cartesian/CartesianSpaceBatch.hpp"
#include "Geom/Cartesian/CartesianActiveComponents.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "DNDS/Serializer/SerializerJSON.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include <filesystem>
#include <tuple>
#include <unistd.h>

namespace G = DNDS::Geom;
namespace C = G::Cartesian;
namespace D = G::DyadicTree;
namespace O = G::TreeOverset;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

// Catch a return to member-by-member metadata agreement or balance search
// without deliberately stranding any peers in a mismatched schedule.
static thread_local size_t collectives = 0, memberCollectives = 0;
static thread_local bool observeMembers = false;
static void RecordCollective(MPI_Comm comm)
{
    ++collectives;
    if (observeMembers)
    {
        int relation = MPI_UNEQUAL;
        PMPI_Comm_compare(comm, mpi.comm, &relation);
        memberCollectives += relation != MPI_IDENT && relation != MPI_CONGRUENT;
    }
}
extern "C" int MPI_Allreduce(const void *send, void *receive, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    RecordCollective(comm);
    return PMPI_Allreduce(send, receive, count, type, op, comm);
}
extern "C" int MPI_Bcast(void *buffer, int count, MPI_Datatype type, int root, MPI_Comm comm)
{
    RecordCollective(comm);
    return PMPI_Bcast(buffer, count, type, root, comm);
}

namespace
{
    template <int dim>
    C::CartesianCellSpace<dim> Space(D::SfcOrdering order, unsigned level, bool periodic, bool rotated = false, bool adaptive = false,
                                     MPI_Comm group = MPI_COMM_NULL)
    {
        auto context = R::CommunicationContext::Duplicate(group == MPI_COMM_NULL ? mpi.comm : group);
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 6, level, order);
        if (adaptive)
        {
            std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
            for (I cell = 0; cell < tree.OwnedCount(); ++cell)
            {
                const auto key = tree.OwnedNode(cell);
                refine[size_t(cell)] = key.anchor[0] < 32 && key.anchor[1] == 32;
            }
            tree = tree.RefineOwned(refine);
        }
        C::CartesianRoot<dim> root;
        if (rotated)
        {
            root.origin[0] = 1;
            root.axes[0][0] = root.axes[1][1] = 0;
            root.axes[0][1] = -1;
            root.axes[1][0] = 1;
        }
        C::PeriodicAxes<dim> axes;
        axes.enabled.fill(periodic);
        std::array<int32_t, 2 * dim> zones;
        zones.fill(1);
        return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(std::move(tree), root, nullptr, zones, axes));
    }

    template <int dim>
    C::SolidBodyCertificate Slab(double low, double high)
    {
        C::SolidBodyCertificate body;
        body.id = 9;
        body.zone = 17;
        body.definition = "snapshot-test-slab-" + std::to_string(low) + "-" + std::to_string(high);
        for (int axis = 0; axis < dim; ++axis)
            body.support.upper[axis] = 1;
        body.validate = [] {};
        body.classify = [low, high](const G::ElementsGeometry::QueryBox &box)
        {
            if (box.lower[0] >= low && box.upper[0] <= high)
                return G::RegionBoxRelation::Inside;
            if (box.upper[0] < low || box.lower[0] > high)
                return G::RegionBoxRelation::Outside;
            return G::RegionBoxRelation::Uncertain;
        };
        return body;
    }

    template <int dim>
    void SameSolid(const C::CartesianSolidSnapshot<dim> &snapshot, const C::CartesianCellSpace<dim> &space,
                   const C::CartesianSolidMask<dim> &mask)
    {
        const auto reference = snapshot.Records().Read();
        const auto routes = snapshot.FaceZones().Read();
        const auto read = mask.AcquireRead();
        const auto restored = read.HostView();
        const auto geometryRead = space.Mesh().AcquireRead();
        const auto geometry = geometryRead.HostView();
        for (I cell = 0; cell < space.Cells().NumOwned(); ++cell)
        {
            const auto a = reference.View()(cell, 0), b = restored.Record(cell);
            CHECK(a.kind == b.kind);
            CHECK(a.body == b.body);
            CHECK(a.zone == b.zone);
            size_t count = 0;
            for (const auto &face : restored.faces.CellFaces(cell))
                if (face.kind == O::ActiveFaceKind::PhysicalSolid)
                {
                    ++count;
                    const auto map = geometry.FaceInCell(cell, face.face, face.slot);
                    bool found = false;
                    for (const auto &zone : routes.View()[cell])
                        if (zone.boxSide == map.boxSide && zone.subface == map.subface)
                        {
                            found = true;
                            CHECK(zone.zone == face.zone);
                        }
                    CHECK(found);
                }
            CHECK(count == routes.View()[cell].size());
        }
        CHECK(mask.Generation() == snapshot.Generation());
    }

    template <int dim>
    struct SnapshotRecut
    {
        using Batch = C::CartesianSolidSnapshotBatch;
        C::CartesianCellSpace<dim> source;
        C::CartesianSolidMask<dim> mask;
        C::CartesianCellSpace<dim> target;
        std::optional<R::RowTransferPlan> route;

        explicit SnapshotRecut(MPI_Comm group)
            : source(Space<dim>(D::SfcOrdering::Hilbert, 2, true, true, true, group)),
              mask(C::CartesianSolidMask<dim>::Prepare(source, {Body()})), target(source)
        {
            const DNDS::MPIInfo ranks(group);
            const auto &tree = source.Mesh().Topology();
            if (dim == 2)
            {
                // Leave zero-row members while the other mesh retains ghosts.
                std::vector<uint64_t> cuts(size_t(ranks.size) + 1, tree.Topology().RootEnd());
                cuts[0] = 0;
                auto moved = tree.Repartition(cuts, &route);
                target = C::CartesianCellSpace<dim>::Build(source.Mesh().Rebuilt(std::move(moved)));
            }
            if (!route)
            {
                std::vector<std::vector<I>> rows(size_t(ranks.size));
                for (I row = 0; row < tree.OwnedCount(); ++row)
                    rows[ranks.rank].push_back(row);
                route.emplace(R::RowTransferPlan::Known(tree.Context(), tree.OwnedCount(), tree.OwnedCount(), rows, rows));
            }
        }

        static C::SolidBodyCertificate Body()
        {
            auto body = Slab<dim>(0, .55);
            body.faceZoneDefinition = "vary-by-dimension-and-y";
            body.faceZone = [](I, const G::ElementsGeometry::QueryBox &bounds, const G::ElementsGeometry::GeometryPoint &)
            { return int32_t(10 * dim + (bounds.lower[1] >= .5 ? 1 : 0)); };
            return body;
        }

        Batch::Input<dim> Input() const { return {source, mask, *route, target}; }

        void Check(const Batch::Snapshot &image, const Batch::Mask &restored) const
        {
            const auto &snapshot = std::get<C::CartesianSolidSnapshot<dim>>(image.value());
            const auto &actual = std::get<C::CartesianSolidMask<dim>>(restored.value());
            SameSolid(snapshot, target, actual);
            // Reclassify independently, including the zone callbacks and
            // the ordinary separate body and activity halos.
            const auto expected = C::CartesianSolidMask<dim>::Prepare(target, {Body()});
            SameSolid(snapshot, target, expected);
            CHECK(expected.Summary().cells == actual.Summary().cells);
            CHECK(expected.Summary().volumeUnits == actual.Summary().volumeUnits);
            const auto fresh = expected.AcquireRead();
            const auto replay = actual.AcquireRead();
            const auto a = fresh.HostView(), b = replay.HostView();
            for (I cell = target.Cells().NumOwned(); cell < target.Cells().NumLocal(); ++cell)
            {
                CHECK(a.Record(cell).kind == b.Record(cell).kind);
                CHECK(a.Record(cell).body == b.Record(cell).body);
                CHECK(a.Record(cell).zone == b.Record(cell).zone);
                CHECK(a.faces.IsActive(cell) == b.faces.IsActive(cell));
            }
        }
    };

    template <int dim>
    void RoundTrip(D::SfcOrdering order)
    {
        auto space = Space<dim>(order, 2, true, true, true);
        auto alive = std::make_shared<bool>(true);
        auto body = Slab<dim>(0, .55);
        body.validate = [alive]
        { DNDS_check_throw_info(*alive, "test source retired"); };
        body.faceZoneDefinition = "test-patch-varying-world-xy";
        body.faceZone = [](I, const G::ElementsGeometry::QueryBox &bounds, const G::ElementsGeometry::GeometryPoint &)
        { return int32_t(21 + (bounds.upper[0] < .25 ? 10 : 0) + (bounds.lower[1] >= .5 ? 1 : 0)); };
        C::SolidGuardSettings guards;
        guards.generation = 39;
        auto mask = C::CartesianSolidMask<dim>::Prepare(space, {body}, guards);
        std::string inventory;
        const auto before = collectives;
        const auto local = C::CartesianSolidSnapshot<dim>::CaptureFaceLocal(space, mask, inventory);
        CHECK(collectives == before);
        CHECK_FALSE(inventory.empty());
        DNDS::MPI::AgreeGroupDescriptions(mpi, {{mpi.size, mpi.rank == 0, inventory}});
        SameSolid(local, space, mask);
        const auto snapshot = C::CartesianSolidSnapshot<dim>::Capture(space, mask, D::BalanceMode::Full);
        CHECK(snapshot.Generation() == 39);
        CHECK(mask.Summary().cells[size_t(C::SolidCellKind::ForcingBand)] > 0);
        *alive = false; // Replay and writes must never revalidate/requery this source.
        const auto io = R::CommunicationContext::Duplicate(mpi.comm);
        auto json = std::make_shared<DNDS::Serializer::SerializerJSON>();
        CHECK_NOTHROW(snapshot.WriteTreeArchive(io, json, "/tree"));
        CHECK_NOTHROW(snapshot.WriteArchive(io, json, "/solid"));
        R::Array<uint8_t> holes;
        const auto tree = C::CartesianTreeMesh<dim>::ReadArchive(space.Mesh().Topology().Context(), json, "/tree", holes);
        const auto restoredSpace = C::CartesianCellSpace<dim>::Build(tree);
        const auto decoded = C::CartesianSolidSnapshot<dim>::ReadArchive(io, json, "/solid");
        SameSolid(snapshot, restoredSpace, decoded.Replay(restoredSpace));

        // Malformed input on one rank is rejected collectively before any
        // replacement mask escapes; a fresh valid replay remains usable.
        const auto recordRead = snapshot.Records().Read();
        auto malformed = std::make_shared<DNDS::Serializer::SerializerJSON>();
        snapshot.WriteArchive(io, malformed, "/solid");
        malformed->GoToPath("/solid");
        auto badRecords = R::BuildArrayRows<C::SolidCellRecord>(size_t(snapshot.NumOwned()), [](size_t)
                                                                { return size_t(1); }, [&](size_t row, auto out)
                                                                { out[0] = recordRead.View()(I(row), 0); if (mpi.rank == 0 && row == 0) out[0].kind = C::SolidCellKind(99); }, 1);
        R::WriteArray(badRecords, malformed, "cell_records", mpi);
        CHECK_THROWS(C::CartesianSolidSnapshot<dim>::ReadArchive(io, malformed, "/solid"));
        const auto routeRead = snapshot.FaceZones().Read();
        I selected = DNDS::UnInitIndex;
        for (I row = 0; row < snapshot.NumOwned(); ++row)
            if (!routeRead.View()[row].empty())
            {
                selected = row;
                break;
            }
        const int owner = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Min>(selected >= 0 ? mpi.rank : mpi.size, mpi.comm);
        REQUIRE(owner < mpi.size);
        for (const bool duplicate : {false, true})
        {
            auto broken = std::make_shared<DNDS::Serializer::SerializerJSON>();
            snapshot.WriteArchive(io, broken, "/solid");
            broken->GoToPath("/solid");
            auto badRoutes = R::BuildArrayRows<C::SolidFaceZoneRecord>(size_t(snapshot.NumOwned()), [&](size_t row)
                                                                       {
                    const auto count = routeRead.View()[I(row)].size();
                    return mpi.rank == owner && I(row) == selected ? (duplicate ? count+1 : count-1) : count; }, [&](size_t row, auto out)
                                                                       {
                    const auto original = routeRead.View()[I(row)];
                    const size_t count = std::min(original.size(), out.size());
                    std::copy_n(original.begin(), count, out.begin());
                    if (out.size() > count) out[count] = original[0]; });
            R::WriteArray(badRoutes, broken, "physical_face_zones", mpi);
            if (duplicate)
                CHECK_THROWS(C::CartesianSolidSnapshot<dim>::ReadArchive(io, broken, "/solid"));
            else
            {
                const auto missing = C::CartesianSolidSnapshot<dim>::ReadArchive(io, broken, "/solid");
                CHECK_THROWS(missing.Replay(restoredSpace));
            }
        }
        CHECK_NOTHROW(decoded.Replay(restoredSpace));

        // Construction generations do not change the represented geometry.
        const auto &oldTree = space.Mesh().Topology();
        auto newer = D::DistributedDyadicTree<dim>::FromOwnedArray(oldTree.Context(), oldTree.Topology().Height(),
                                                                   oldTree.Codec().Ordering(), oldTree.OwnedKeys(), oldTree.Generation() + 7);
        const auto newerSpace = C::CartesianCellSpace<dim>::Build(space.Mesh().Rebuilt(std::move(newer)));
        CHECK_NOTHROW(snapshot.Replay(newerSpace));
        auto differentRoot = space.Mesh().Root();
        differentRoot.side = 2;
        const auto badSpace = C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(oldTree, differentRoot, nullptr,
                                                                                                 space.Mesh().BoundaryZones(), space.Mesh().Periodic()));
        CHECK_THROWS(snapshot.Replay(badSpace));
        CHECK_NOTHROW(snapshot.Replay(restoredSpace));

        // Preserve variable patch labels through a real ordinary migration.
        std::vector<uint64_t> cuts(size_t(mpi.size) + 1, oldTree.Topology().RootEnd());
        cuts[0] = 0;
        std::optional<R::RowTransferPlan> migration;
        const auto movedTree = oldTree.Repartition(cuts, &migration);
        const auto movedSpace = C::CartesianCellSpace<dim>::Build(space.Mesh().Rebuilt(movedTree));
        if (migration)
        {
            const auto moved = snapshot.Routed(*migration, movedSpace);
            SameSolid(moved, movedSpace, moved.Replay(movedSpace));
        }

        int token = mpi.rank == 0 ? int(getpid()) : 0;
        MPI_Bcast(&token, 1, MPI_INT, 0, mpi.comm);
        const auto path = (std::filesystem::temp_directory_path() / ("solid-replay-" + std::to_string(token) + "-" +
                                                                     std::to_string(dim) + "-" + std::to_string(int(order)) + ".h5"))
                              .string();
        auto h5 = std::make_shared<DNDS::Serializer::SerializerH5>(DNDS::MPIInfo(io->Communicator()));
        h5->OpenFile(path, false);
        snapshot.WriteTreeArchive(io, h5, "tree");
        snapshot.WriteArchive(io, h5, "solid");
        h5->CloseFile();
        h5->OpenFile(path, true);
        const auto splitTree = C::CartesianTreeMesh<dim>::ReadArchive(io, h5, "tree", holes, DNDS::Serializer::ArrayGlobalOffset_EvenSplit);
        const auto split = C::CartesianSolidSnapshot<dim>::ReadArchive(io, h5, "solid", DNDS::Serializer::ArrayGlobalOffset_EvenSplit);
        h5->CloseFile();
        const auto splitSpace = C::CartesianCellSpace<dim>::Build(splitTree);
        SameSolid(split, splitSpace, split.Replay(splitSpace));
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
            std::filesystem::remove(path);
    }

    template <int dim>
    void Components(D::SfcOrdering order)
    {
        const auto space = Space<dim>(order, 3, false);
        const auto mask = C::CartesianSolidMask<dim>::Prepare(space, {Slab<dim>(.375, .625)});
        auto summary = C::FindActiveComponents(space, mask);
        CHECK(summary.components == 2);
        CHECK(summary.anchoredComponents == 0);
        CHECK(summary.rounds <= summary.globalLocalComponents);
        std::vector<uint8_t> anchors(size_t(space.Cells().NumOwned()), 0);
        const auto read = space.Mesh().AcquireRead();
        const auto geometry = read.HostView();
        for (I cell = 0; cell < space.Cells().NumOwned(); ++cell)
            anchors[size_t(cell)] = geometry.CellBounds(cell).upper[0] <= .125;
        summary = C::FindActiveComponents(space, mask, anchors);
        CHECK(summary.components == 2);
        CHECK(summary.anchoredComponents == 1);
        for (I cell = 0; cell < space.Cells().NumOwned(); ++cell)
            anchors[size_t(cell)] |= geometry.CellBounds(cell).lower[0] >= .875;
        summary = C::FindActiveComponents(space, mask, anchors);
        CHECK(summary.anchoredComponents == 2);
        const auto periodic = Space<dim>(order, 3, true);
        const auto periodicMask = C::CartesianSolidMask<dim>::Prepare(periodic, {Slab<dim>(.375, .625)});
        CHECK(C::FindActiveComponents(periodic, periodicMask).components == 1);
        const auto fluid = C::CartesianSolidMask<dim>::Prepare(space, {});
        CHECK(C::FindActiveComponents(space, fluid).components == 1);
        if (mpi.size > 1)
            CHECK_THROWS(C::FindActiveComponents(space, fluid, {}, 1));
        CHECK_NOTHROW(C::FindActiveComponents(space, fluid));
        const auto hole = C::CartesianSolidMask<dim>::Prepare(space, {Slab<dim>(0, 1)});
        const auto empty = C::FindActiveComponents(space, hole, std::vector<uint8_t>(anchors.size(), 1));
        CHECK(empty.components == 0);
        CHECK(empty.anchoredComponents == 0);
        CHECK(empty.rounds == 0);
        if (mpi.rank == 0)
            anchors.push_back(0);
        CHECK_THROWS(C::FindActiveComponents(space, mask, anchors));
        CHECK_NOTHROW(C::FindActiveComponents(space, mask));
        const auto singleton = Space<dim>(order, 0, true);
        const auto singleMask = C::CartesianSolidMask<dim>::Prepare(singleton, {});
        const auto single = C::FindActiveComponents(singleton, singleMask);
        CHECK(single.components == 1);
        CHECK(single.globalLocalComponents == 1);
        CHECK(single.rounds == 1);
    }
}

TEST_CASE("Cartesian static solid snapshots preserve labels and replay without geometry providers")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        RoundTrip<2>(order);
        RoundTrip<3>(order);
    }
}

TEST_CASE("Solid migration groups 2D and 3D snapshots with permuted memberships")
{
    using Batch = C::CartesianSolidSnapshotBatch;
    const auto control = R::CommunicationContext::Duplicate(mpi.comm);
    MPI_Comm reversed = MPI_COMM_NULL, subset = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, 0, -mpi.rank, &reversed);
    MPI_Comm_split(mpi.comm, mpi.size == 1 || mpi.rank + 1 < mpi.size ? 0 : MPI_UNDEFINED, -mpi.rank, &subset);
    {
        SnapshotRecut<3> volume(reversed);
        std::optional<SnapshotRecut<2>> plane;
        std::vector<Batch::Slot> slots(3);
        if (subset != MPI_COMM_NULL)
            slots[0].emplace(plane.emplace(subset).Input());
        slots[2].emplace(volume.Input());
        const auto before = memberCollectives;
        observeMembers = true;
        auto images = Batch::Routed(mpi, slots, control);
        const auto restored = Batch::Replay(control, slots, images);
        observeMembers = false;
        CHECK(memberCollectives == before);
        CHECK(bool(images[0]) == bool(plane));
        CHECK(bool(restored[0]) == bool(plane));
        CHECK_FALSE(images[1]);
        CHECK_FALSE(restored[1]);
        if (plane)
            plane->Check(images[0], restored[0]);
        volume.Check(images[2], restored[2]);
        // A local replay input mismatch must fail on all control ranks before
        // the next round can begin, even for nonmembers of the offending slot.
        if (mpi.rank == 0)
            images[0].reset();
        CHECK_THROWS(Batch::Replay(control, slots, images));
    }
    if (subset != MPI_COMM_NULL)
        MPI_Comm_free(&subset);
    MPI_Comm_free(&reversed);
}

namespace
{
    template <int dim>
    C::CartesianArchiveBatch::Slot ArchiveRows(MPI_Comm group, D::SfcOrdering order)
    {
        auto source = Space<dim>(order, 3, true, false, true, group);
        const auto mask = C::CartesianSolidMask<dim>::Prepare(source, {Slab<dim>(.375, .625)});
        auto snapshot = C::CartesianSolidSnapshot<dim>::Capture(source, mask);
        const auto context = source.Mesh().Topology().Context();
        auto file = std::make_shared<DNDS::Serializer::SerializerJSON>();
        snapshot.WriteTreeArchive(context, file, "cartesian_tree");
        snapshot.WriteArchive(context, file, "cartesian_solid");
        return C::CartesianArchiveBatch::Read(dim, context, file, DNDS::Serializer::ArrayGlobalOffset_Unknown,
                                              D::BalanceMode::Full);
    }
}

TEST_CASE("Archive replay batches periodic contacts and halos after closing the files")
{
    using Batch = C::CartesianArchiveBatch;
    const auto control = R::CommunicationContext::Duplicate(mpi.comm);
    MPI_Comm reversed = MPI_COMM_NULL, subset = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, 0, -mpi.rank, &reversed);
    MPI_Comm_split(mpi.comm, mpi.size == 1 || mpi.rank + 1 < mpi.size ? 0 : MPI_UNDEFINED, -mpi.rank, &subset);
    {
        std::vector<Batch::Slot> images(3);
        images[0] = ArchiveRows<3>(reversed, D::SfcOrdering::Hilbert);
        if (subset != MPI_COMM_NULL)
            images[2] = ArchiveRows<2>(subset, D::SfcOrdering::Morton);
        auto bad = images;
        if (mpi.rank == 0)
        {
            auto &rows = std::get<Batch::Image<2>>(*bad[2]).rows;
            rows.holes = R::Array<uint8_t>(R::RowLayout::Dense(rows.holes.RowCount() + 1, 1));
        }
        CHECK_THROWS(Batch::Restore(control, std::move(bad)));
        const auto before = memberCollectives;
        observeMembers = true;
        const auto result = Batch::Restore(control, images);
        observeMembers = false;
        CHECK(memberCollectives == before);
        for (size_t i = 0; i < images.size(); ++i)
        {
            REQUIRE(bool(result.spaces[i]) == bool(images[i]));
            REQUIRE(bool(result.masks[i]) == bool(images[i]));
            if (!images[i])
                continue;
            std::visit([&](const auto &image)
                       {
                constexpr int dim = std::decay_t<decltype(image)>::dimension;
                const auto &space = std::get<C::CartesianCellSpace<dim>>(*result.spaces[i]);
                const auto &tree = space.Mesh().Topology();
                CHECK(tree.Codec().Ordering() == image.rows.order);
                CHECK(tree.Generation() == image.rows.generation);
                CHECK(space.Mesh().Periodic() == image.rows.periodic);
                SameSolid(image.solid, space, std::get<C::CartesianSolidMask<dim>>(*result.masks[i])); }, *images[i]);
        }
    }
    if (subset != MPI_COMM_NULL)
        MPI_Comm_free(&subset);
    MPI_Comm_free(&reversed);
}

TEST_CASE("Fresh Cartesian space batch matches standalone and rejects stale contacts")
{
    using Batch = C::CartesianSpaceBatch;
    const auto control = R::CommunicationContext::Duplicate(mpi.comm);
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto initial = D::DistributedDyadicTree<2>::Uniform(context, 5, 2, D::SfcOrdering::Hilbert);
    C::PeriodicAxes<2> periodic;
    periodic.enabled[0] = true;
    D::LeafFaceContacts<2> contacts;
    auto tree = initial.Balance(D::BalanceMode::Face, 0, nullptr, false, periodic.Mask(), &contacts);
    C::CartesianRoot<2> root;
    std::array<int32_t, 4> zones{1, 2, 3, 4};
    std::vector<Batch::FreshSlot> inputs(2);
    inputs[0].emplace(Batch::Fresh<2>{tree, root, zones, periodic, contacts});
    const auto before = memberCollectives;
    observeMembers = true;
    const auto result = Batch::BuildFresh(control, inputs);
    observeMembers = false;
    CHECK(memberCollectives == before);
    CHECK_FALSE(result[1]);
    const auto &actual = std::get<C::CartesianCellSpace<2>>(*result[0]);
    const auto expected = C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(tree, root, nullptr, zones, periodic, &contacts));
    CHECK(actual.Cells().NumOwned() == expected.Cells().NumOwned());
    CHECK(actual.Cells().NumLocal() == expected.Cells().NumLocal());
    const auto ar = actual.Mesh().AcquireRead(), er = expected.Mesh().AcquireRead();
    const auto a = ar.HostView(), e = er.HostView();
    CHECK(a.localFaces == e.localFaces);
    for (I cell = 0; cell < a.localCells; ++cell)
    {
        CHECK(a.CellKey(cell) == e.CellKey(cell));
        CHECK(actual.Cells().LocalToGlobal(cell) == expected.Cells().LocalToGlobal(cell));
        if (cell < a.ownedCells)
        {
            const auto af = a.CellFaces(cell), ef = e.CellFaces(cell);
            REQUIRE(af.size() == ef.size());
            for (I j = 0; j < I(af.size()); ++j)
            {
                CHECK(a.IntegrationFaceKey(af[j]) == e.IntegrationFaceKey(ef[j]));
                CHECK(a.OtherCell(cell, af[j], j) == e.OtherCell(cell, ef[j], j));
            }
        }
    }
    // A new publication is stale even if it has the same leaf keys.
    auto other = D::DistributedDyadicTree<2>::Uniform(context, 5, 2, D::SfcOrdering::Hilbert);
    inputs[0].emplace(Batch::Fresh<2>{other, root, zones, periodic, contacts});
    CHECK_THROWS(Batch::BuildFresh(control, inputs));
    inputs[0].emplace(Batch::Fresh<2>{tree, root, zones, periodic, contacts});
    CHECK_NOTHROW(Batch::BuildFresh(control, inputs));
}

TEST_CASE("Periodic face balance certifies only face-level checkpoint captures")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 3, 1, D::SfcOrdering::Hilbert);
    // Leave the lower-left quadrant at level one. A level-three leaf
    // touches it only at the center corner, even with both axes periodic.
    for (int pass = 0; pass < 2; ++pass)
    {
        std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
        for (I row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            flags[size_t(row)] = pass == 0 ? key.anchor[0] || key.anchor[1]
                                           : key.anchor[0] == 4 && key.anchor[1] == 4;
        }
        tree = tree.RefineOwned(flags);
    }
    C::PeriodicAxes<2> periodic;
    periodic.enabled.fill(true);
    const auto space = C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(tree, {}, nullptr, {}, periodic));
    const auto mask = C::CartesianSolidMask<2>::Prepare(space, {});
    std::string inventory;
    const auto image = C::CartesianSolidSnapshot<2>::CaptureFaceLocal(space, mask, inventory);
    CHECK(image.Keys().Identity() == tree.OwnedKeys().Identity());
    CHECK_NOTHROW(C::CartesianSolidSnapshot<2>::Capture(space, mask));
    CHECK_THROWS(C::CartesianSolidSnapshot<2>::Capture(space, mask, D::BalanceMode::FaceEdge));
    CHECK_THROWS(C::CartesianSolidSnapshot<2>::Capture(space, mask, D::BalanceMode::Full));

    C::SolidGuardSettings guards;
    guards.generation = mask.Generation() + 1;
    const auto replacement = C::CartesianSolidMask<2>::Prepare(space, {}, guards);
    std::string next;
    C::CartesianSolidSnapshot<2>::CaptureFaceLocal(space, replacement, next);
    CHECK(next != inventory);
    if (mpi.size > 1)
    {
        std::vector<DNDS::MPI::GroupDescription> mixed{{mpi.size, mpi.rank == 0, mpi.rank ? next : inventory}};
        CHECK_THROWS(DNDS::MPI::AgreeGroupDescriptions(mpi, mixed));
    }
}

TEST_CASE("Independent active components share rounds across permuted memberships")
{
    const auto control = R::CommunicationContext::Duplicate(mpi.comm);
    MPI_Comm reversed = MPI_COMM_NULL, subset = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, 0, -mpi.rank, &reversed);
    MPI_Comm_split(mpi.comm, mpi.rank % 2, -mpi.rank, &subset);
    {
        const auto space = Space<2>(D::SfcOrdering::Morton, 3, false, false, false, reversed);
        const auto split = C::CartesianSolidMask<2>::Prepare(space, {Slab<2>(.375, .625)});
        const auto fluid = C::CartesianSolidMask<2>::Prepare(space, {});
        const auto single = Space<3>(D::SfcOrdering::Hilbert, 0, true, false, false, subset);
        const auto tiny = C::CartesianSolidMask<3>::Prepare(single, {});
        const auto hole = C::CartesianSolidMask<2>::Prepare(space, {Slab<2>(0, 1)});
        std::vector<uint8_t> anchors(size_t(space.Cells().NumOwned()), 1);
        const auto baseline = C::FindActiveComponents(space, split, anchors);
        const auto other = C::FindActiveComponents(space, fluid);
        const auto slot = size_t(mpi.rank % 2);
        std::vector<std::optional<C::ActiveComponentInput>> inputs(6);
        inputs[slot].emplace(C::ActiveComponentInput{tiny.Faces(), {}, 1});
        inputs[2].emplace(C::ActiveComponentInput{split.Faces(), anchors});
        inputs[3].emplace(C::ActiveComponentInput{fluid.Faces()});
        inputs[4].emplace(C::ActiveComponentInput{hole.Faces(), anchors});

        // A malformed request on one subset must also reject on nonmembers.
        if (!mpi.rank)
            inputs[slot]->ownedAnchors = {2};
        CHECK_THROWS(C::FindActiveComponentsBatch(control, inputs));
        inputs[slot]->ownedAnchors.clear();
        if (mpi.size > 1)
        {
            inputs[3]->maximumRounds = 1;
            CHECK_THROWS(C::FindActiveComponentsBatch(control, inputs));
            inputs[3]->maximumRounds = 0;
        }
        const auto before = memberCollectives;
        observeMembers = true;
        const auto result = C::FindActiveComponentsBatch(control, inputs);
        observeMembers = false;
        CHECK(memberCollectives == before);
        REQUIRE(result[slot]);
        CHECK(result[slot]->rounds == 1);
        CHECK(result[slot]->components == 1);
        CHECK(result[slot]->localComponents == uint64_t(single.Cells().NumOwned()));
        CHECK_FALSE(result[1 - slot]);
        CHECK_FALSE(result[5]);
        REQUIRE(result[2]);
        REQUIRE(result[3]);
        REQUIRE(result[4]);
        CHECK(result[2]->components == 2);
        CHECK(result[2]->anchoredComponents == 2);
        CHECK(result[2]->rounds == baseline.rounds);
        CHECK(result[2]->localRemoteComponents == baseline.localRemoteComponents);
        CHECK(result[3]->components == 1);
        CHECK(result[3]->anchoredComponents == 0);
        CHECK(result[3]->rounds == other.rounds);
        CHECK(result[4]->components == 0);
        CHECK(result[4]->rounds == 0);

        // Odd ranks now participate only in control decisions.
        inputs.clear();
        inputs.resize(1);
        if (!slot)
            inputs[0].emplace(C::ActiveComponentInput{tiny.Faces()});
        const auto sparse = C::FindActiveComponentsBatch(control, inputs);
        CHECK(bool(sparse[0]) == !slot);
        if (!slot)
            CHECK(sparse[0]->components == 1);
    }
    MPI_Comm_free(&subset);
    MPI_Comm_free(&reversed);
}

TEST_CASE("Cartesian active components use collapsed halo propagation and optional anchors")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        Components<2>(order);
        Components<3>(order);
    }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    DNDS::MPI::Finalize();
    return result;
}
