#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/Cartesian/CartesianActiveComponents.hpp"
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

namespace
{
    template <int dim>
    C::CartesianCellSpace<dim> Space(D::SfcOrdering order, unsigned level, bool periodic, bool rotated = false, bool adaptive = false)
    {
        auto context = R::CommunicationContext::Duplicate(mpi.comm);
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
