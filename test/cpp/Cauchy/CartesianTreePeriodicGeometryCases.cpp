#include "CartesianGeometryCases.hpp"
#include "../Geom/CartesianPeriodicFixture.hpp"
#include "Geom/Cartesian/PreparedCartesianWall.hpp"

namespace
{
    namespace F = CartesianGeometryTest;
    namespace P = CartesianPeriodicTest;
    namespace C = DNDS::Cauchy;
    namespace T = DNDS::Geom::Cartesian;
    namespace G = DNDS::Geom;
    using I = DNDS::index;
    using Point = Eigen::Vector3d;

    template <int dim>
    void FactoryPeriodic()
    {
        for (const std::string order : {"morton", "hilbert"})
            for (bool allAxes : {false, true})
            {
                auto settings = F::Settings();
                settings.ordering = order;
                for (int axis = 0; axis < dim; ++axis)
                {
                    settings.periodicAxes[size_t(axis)] = allAxes || axis == 0;
                    // Periodic zone entries are semantically unused, even
                    // when their integers would be invalid physical zones.
                    settings.boundaryZones[size_t(2 * axis)] = allAxes || axis == 0 ? -71 : 10 + 2 * axis;
                    settings.boundaryZones[size_t(2 * axis + 1)] = allAxes || axis == 0 ? -93 : 11 + 2 * axis;
                }
                CHECK_NOTHROW(settings.Validate(dim));
                const C::Json encoded(settings);
                const auto decoded = encoded.get<C::CartesianMeshSettings>();
                CHECK(C::Json(decoded) == encoded);
                CHECK(decoded.periodicAxes == settings.periodicAxes);
                auto geometry = C::PrepareCartesianDomainGeometry(dim, decoded, F::Communication());
                auto retained = geometry;
                auto moved = std::move(geometry);
                CHECK_FALSE(geometry.IsCurrent());
                CHECK(moved.SameDomain(retained));
                F::Visit<dim>(moved, [&](const auto &source)
                              {
                    const auto &mesh = source.space.Mesh();
                    unsigned expectedMask = 0;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        if (settings.periodicAxes[size_t(axis)]) expectedMask |= 1u << axis;
                        CHECK(mesh.Periodic().enabled[size_t(axis)] == settings.periodicAxes[size_t(axis)]);
                        for (int side = 0; side < 2; ++side)
                            CHECK(mesh.BoundaryZones()[size_t(2 * axis + side)] ==
                                  (settings.periodicAxes[size_t(axis)] ? 0 : settings.boundaryZones[size_t(2 * axis + side)]));
                    }
                    CHECK(mesh.Periodic().Mask() == expectedMask);
                    CHECK(F::Global(uint64_t(source.space.Cells().NumOwned())) == (uint64_t(1) << dim));
                    for (I row = 0; row < mesh.Topology().OwnedCount(); ++row)
                        CHECK(mesh.Topology().OwnedNode(row).level == 1); });
                CHECK_NOTHROW(retained.Validate());
            }
    }

    template <int dim>
    void LabeledSeamWall()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        // Axis zero is the most significant Morton bit. Its opposite root
        // sides occupy different contiguous rank intervals at np=2/4/8, so
        // every active seam face queries a remote wholly interior hole.
        constexpr int axis = 0;
        for (int holeSide = 0; holeSide < 2; ++holeSide)
        {
            P::Fixture<dim> grid(P::D::SfcOrdering::Morton, 2);
            const auto &root = grid.space.Mesh().Root();
            Point lo = Point::Zero(), hi = Point::Zero();
            for (int component = 0; component < dim; ++component)
            {
                lo[component] = root.origin[size_t(component)] - root.side;
                hi[component] = root.origin[size_t(component)] + 2 * root.side;
            }
            lo[axis] = root.origin[size_t(axis)] + (holeSide == 0 ? -.125 : .625) * root.side;
            hi[axis] = root.origin[size_t(axis)] + (holeSide == 0 ? .375 : 1.125) * root.side;
            BoundaryWallTest::Fixture file(mpi, dim, {{lo, hi, 37}}, dim == 3);
            const auto boundary = file.Read(G::BoundaryDistribution::ReaderOwned);
            T::WallBodyZones zones{37, 99, {}};
            int lowerPatchZone = -1, upperPatchZone = -1;
            for (const auto &label : boundary.Labels())
                if (label.kind == G::BoundaryLabelKind::BoundaryCondition)
                {
                    const int patch = label.name.back() - '0';
                    zones.patches.emplace_back(label.id, int32_t(100 + label.id));
                    const int patchAxis = dim == 2 ? (patch == 0 || patch == 2 ? 1 : 0) : patch / 2;
                    const bool upper = dim == 2 ? patch == 1 || patch == 2 : patch % 2;
                    if (patchAxis == axis)
                        (upper ? upperPatchZone : lowerPatchZone) = int(100 + label.id);
                }
            REQUIRE(lowerPatchZone > 0);
            REQUIRE(upperPatchZone > 0);
            CHECK(lowerPatchZone != upperPatchZone);
            G::BoundaryQuerySettings querySettings;
            querySettings.maximumRequestsPerRound = 2;
            const auto query = G::PreparedBoundaryQueries::Prepare(boundary, boundary.DistributionContext(), querySettings);
            const auto prepared = T::PreparedCartesianWall<dim>::Prepare(grid.space, query, {zones}, {}, {1, 1});
            const auto contacts = prepared.Contacts().Read();
            I interiorHoles = 0;
            const auto &tree = grid.space.Mesh().Topology();
            for (I row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                const double q = std::ldexp(double(key.anchor[axis]), -int(P::Height));
                if (holeSide == 0 ? q < .25 : q >= .75)
                {
                    ++interiorHoles;
                    CHECK(contacts.View()[row].size() == 0);
                }
            }
            CHECK(P::Global(interiorHoles) == (I(1) << (2 * (dim - 1))));
            // Building the mask exercises the prepared lookup for body-frame
            // keys. The inactive seam cells above touch no imported facet;
            // preparing only contact-leaf keys cannot satisfy this request.
            const auto solid = T::CartesianSolidMask<dim>::Prepare(grid.space, prepared.Certificates());
            const auto meshRead = grid.space.Mesh().AcquireRead();
            const auto mesh = meshRead.HostView();
            const auto solidRead = solid.AcquireRead();
            const auto mask = solidRead.HostView();
            I seam = 0, remote = 0, ordinary = 0;
            for (I cell = 0; cell < tree.OwnedCount(); ++cell)
                for (const auto &face : mask.faces.CellFaces(cell))
                    if (face.kind == G::TreeOverset::ActiveFaceKind::PhysicalSolid)
                    {
                        const bool periodic = mesh.IsPeriodicFace(face.face);
                        CHECK(face.zone == (periodic ? (holeSide == 0 ? lowerPatchZone : upperPatchZone)
                                                     : (holeSide == 0 ? upperPatchZone : lowerPatchZone)));
                        if (!periodic)
                        {
                            ++ordinary;
                            continue;
                        }
                        ++seam;
                        const auto parents = mesh.FaceCells(face.face);
                        const I other = parents[0] == cell ? parents[1] : parents[0];
                        CHECK(mask.Record(other).kind == T::SolidCellKind::Hole);
                        const auto otherKey = mesh.CellKey(other);
                        const double otherLow = std::ldexp(double(otherKey.anchor[axis]), -int(P::Height));
                        CHECK(otherLow == doctest::Approx(holeSide == 0 ? 0. : .75));
                        remote += other >= mesh.ownedCells;
                    }
            const I globalSeam = P::Global(seam);
            CHECK(globalSeam == (I(1) << (2 * (dim - 1))));
            CHECK(P::Global(ordinary) == (I(1) << (2 * (dim - 1))));
            const I globalRemote = P::Global(remote);
            if (mpi.size > 1)
            {
                CHECK(globalRemote > 0);
                CHECK(globalRemote == globalSeam);
            }
            else
                CHECK(globalRemote == 0);
            CHECK(prepared.Counters().nearest.peakReceivedRequests <= 2);
            CHECK(prepared.Counters().peakReceivedFacets <= 1);

            const C::PreparedDomainGeometry source(grid.space, solid);
            for (int reconstruction = 0; reconstruction < 3; ++reconstruction)
            {
                auto settings = F::SpatialSettings(dim);
                settings.boundaries.clear();
                settings.boundaries[std::to_string(lowerPatchZone)].kind = "slipWall";
                settings.boundaries[std::to_string(upperPatchZone)].kind = "slipWall";
                settings.numerics.reconstruction = reconstruction == 2 ? "variational" : reconstruction == 1 ? "gradient"
                                                                                                             : "constant";
                settings.numerics.cfv.maxOrder = 1;
                settings.numerics.cfv.intOrder = reconstruction == 2 ? 2 : 1;
                settings.numerics.metricOrder = 1;
                const C::FiniteVolume fv(source, settings, C::EquationSystem::Resolve(settings.equation));
                for (bool centers : {true, false})
                {
                    const auto points = centers ? fv.BoundaryFaces() : fv.BoundaryPoints();
                    if (!centers && reconstruction != 2)
                    {
                        CHECK(points.empty());
                        continue;
                    }
                    I seamSamples = 0;
                    for (const auto &sample : points)
                    {
                        const bool periodic = mesh.IsPeriodicFace(sample.face);
                        const double normalized = (sample.point[size_t(axis)] - root.origin[size_t(axis)]) / root.side;
                        const double expected = periodic ? (holeSide == 0 ? 1. : 0.) : (holeSide == 0 ? .25 : .75);
                        CHECK(normalized == doctest::Approx(expected).epsilon(2e-12).scale(1));
                        CHECK(sample.zone == (periodic ? (holeSide == 0 ? lowerPatchZone : upperPatchZone)
                                                       : (holeSide == 0 ? upperPatchZone : lowerPatchZone)));
                        const double sign = (periodic == (holeSide == 0)) ? 1. : -1.;
                        for (int component = 0; component < 3; ++component)
                            CHECK(sample.normal[size_t(component)] == doctest::Approx(component == axis ? sign : 0.).epsilon(2e-12).scale(1));
                        CHECK(mask.IsActive(fv.PreparedGeometry().CartesianNumbering().CellToLeaf(sample.cell)));
                        seamSamples += periodic;
                    }
                    CHECK(P::Global(seamSamples) > 0);
                }
            }
        }
    }
}

TEST_CASE("Prepared Cartesian periodic settings round trip and normalize ignored root zones in both dimensions")
{
    FactoryPeriodic<2>();
    FactoryPeriodic<3>();
    auto settings = F::Settings();
    settings.periodicAxes = {true, true, false};
    const C::Json encoded(settings);
    const C::Json input{{"defaults", {{"mesh", {{"kind", "cartesian"}, {"dimension", 2}, {"cartesian", encoded}}}, {"numerics", {{"reconstruction", "constant"}, {"limiter", "none"}}}, {"implicit", {{"nIterCellSmoothScale", 0}}}}}};
    const auto config = C::SimulationConfig::Resolve(input, 1);
    CHECK(config.Domains()[0].settings.mesh.cartesian.periodicAxes == settings.periodicAxes);
    const auto schema = C::SimulationConfig::InputSchema();
    CHECK(schema["properties"]["defaults"]["properties"]["mesh"]["properties"]["cartesian"]["properties"].contains("periodicAxes"));
    settings.periodicAxes[2] = true;
    CHECK_THROWS(settings.Validate(2));
    CHECK_NOTHROW(settings.Validate(3));
}

TEST_CASE("Cartesian periodic ingress coordinates invalid and rank-mismatched axes then accepts a same-communicator retry")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto communication = F::Communication();
    auto settings = F::Settings();
    if (mpi.rank == 0)
        settings.periodicAxes[2] = true;
    CHECK_THROWS(C::PrepareCartesianDomainGeometry(2, settings, communication));
    settings = F::Settings();
    if (mpi.size > 1)
    {
        settings.periodicAxes[0] = mpi.rank == 0;
        CHECK_THROWS(C::PrepareCartesianDomainGeometry(2, settings, communication));
    }
    settings.periodicAxes = {true, true, false};
    const auto valid = C::PrepareCartesianDomainGeometry(2, settings, communication);
    CHECK(valid.IsCurrent());
    F::Visit<2>(valid, [](const auto &source)
                { CHECK(source.space.Mesh().Periodic().Mask() == 3); });
}

TEST_CASE("Periodic prepared labeled walls resolve a remote interior body frame separately from active BC sample frames")
{
    LabeledSeamWall<2>();
    LabeledSeamWall<3>();
}
