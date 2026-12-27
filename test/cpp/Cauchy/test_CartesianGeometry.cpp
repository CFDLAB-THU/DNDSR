#define DOCTEST_CONFIG_IMPLEMENT
#include "CartesianGeometryCases.hpp"

namespace T = CartesianGeometryTest;

TEST_CASE("Prepared domain owners reject stale geometry and retain independent move destinations")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    auto mesh = CauchyTest::PeriodicQuads(mpi, 2);
    T::C::PreparedDomainGeometry original(mesh);
    auto copy = original;
    auto moved = std::move(original);
    CHECK_FALSE(original.IsCurrent());
    CHECK_THROWS(original.Validate());
    CHECK(moved.IsCurrent());
    CHECK(copy.IsCurrent());
    CHECK(moved.SameDomain(copy));
    CHECK(moved.UnstructuredOwner() == mesh);
    CHECK(moved.Dimension() == 2);
    CHECK_FALSE(moved.IsCartesian());
    CHECK_NOTHROW(moved.MeshFacade().AcquireRead());
    mesh->ApplyGeometryTransform(Eigen::Matrix3d::Identity(), 1.5);
    CHECK_FALSE(moved.IsCurrent());
    CHECK_FALSE(copy.IsCurrent());
    CHECK_FALSE(moved.SameDomain(copy));
    CHECK_THROWS(moved.Dimension());
    CHECK_THROWS(copy.UnstructuredOwner());
    static_assert(!std::is_default_constructible_v<T::C::PreparedDomainGeometry>);
    CHECK_NOTHROW(static_cast<void>(T::C::PreparedDomainGeometry{mesh}));
    CHECK_THROWS(static_cast<void>(T::C::PreparedDomainGeometry{std::shared_ptr<T::G::UnstructuredMesh>{}}));
}

TEST_CASE("Prepared Cartesian owners reject masks from an equal but independently published space")
{
    const auto settings = T::Settings();
    auto first = T::C::PrepareCartesianDomainGeometry(2, settings, T::Communication());
    auto second = T::C::PrepareCartesianDomainGeometry(2, settings, T::Communication());
    T::Visit<2>(first, [&](const auto &a)
                { T::Visit<2>(second, [&](const auto &b)
                              {
            CHECK_THROWS(static_cast<void>(T::C::PreparedDomainGeometry{a.space, b.solid}));
            CHECK_THROWS(static_cast<void>(T::C::PreparedDomainGeometry{b.space, a.solid}));
            CHECK_NOTHROW(static_cast<void>(T::C::PreparedDomainGeometry{a.space, a.solid})); }); });
    auto moved = std::move(first);
    CHECK_FALSE(first.IsCurrent());
    CHECK_THROWS(first.Validate());
    CHECK(moved.IsCurrent());
    CHECK(second.IsCurrent());
    CHECK_FALSE(moved.SameDomain(second));
    T::Visit<2>(moved, [&](const auto &source)
                {
        const auto mask = T::T::CartesianSolidMask<2>::Prepare(source.space, {});
        const T::C::PreparedDomainGeometry same(source.space, source.solid), changed(source.space, mask);
        CHECK(moved.SameDomain(same));
        CHECK_FALSE(moved.SameDomain(changed)); });
}

TEST_CASE("Unstructured ingress coordinates one-rank null ownership using the admitted communicator")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 2);
    const auto selected = mpi.rank == 0 ? std::shared_ptr<T::G::UnstructuredMesh>{} : mesh;
    CHECK_THROWS(T::C::PrepareUnstructuredDomainGeometry(selected, mpi.comm, true));
    const auto prepared = T::C::PrepareUnstructuredDomainGeometry(mesh, mpi.comm, true);
    CHECK(prepared.IsCurrent());
    CHECK(prepared.UnstructuredOwner() == mesh);
}

TEST_CASE("Prepared unstructured ownership rejects a one-rank stale stamp collectively and permits a fresh retry")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 2);
    const T::C::PreparedDomainGeometry prepared(mesh);
    // A local epoch change models a stale facade without incorrectly calling
    // a collective geometry transformation on only one rank.
    if (mpi.rank == 0)
        mesh->versions.BeginMutation(T::R::Change::Geometry).Commit();
    CHECK(prepared.IsCurrent() == (mpi.rank != 0));
    CHECK(prepared.Communicator() != MPI_COMM_NULL);
    int relation = MPI_UNEQUAL;
    REQUIRE(MPI_Comm_compare(prepared.Communicator(), mpi.comm, &relation) == MPI_SUCCESS);
    CHECK((relation == MPI_IDENT || relation == MPI_CONGRUENT));
    auto settings = T::SpatialSettings(2);
    settings.mesh.kind = "unstructured";
    settings.boundaries.clear(); // The periodic fixture has no physical BCs.
    const auto equation = T::C::EquationSystem::Resolve(settings.equation);
    CHECK_THROWS(T::C::FiniteVolume(prepared, settings, equation));
    // Direct epoch invalidation also invalidates the mesh's native snapshot.
    // A fresh wrapper cannot repair that; publish a new valid mesh on all ranks.
    const auto rebuilt = CauchyTest::PeriodicQuads(mpi, 2);
    const T::C::PreparedDomainGeometry fresh(rebuilt);
    CHECK(fresh.IsCurrent());
    CHECK_NOTHROW(T::C::FiniteVolume(fresh, settings, equation));
}

namespace
{
    template <int dim>
    void FactorySizing()
    {
        for (const std::string order : {"morton", "hilbert"})
        {
            auto settings = T::Settings();
            settings.ordering = order;
            settings.boundaryZones = {2, 3, 4, 5, 6, 7};
            if (order == "hilbert")
            {
                settings.origin[0] = -.4;
                settings.origin[1] = .1;
                settings.axes[0][0] = settings.axes[1][1] = std::cos(.37);
                settings.axes[1][0] = std::sin(.37);
                settings.axes[0][1] = -std::sin(.37);
            }
            auto constant = T::C::PrepareCartesianDomainGeometry(dim, settings, T::Communication());
            T::Uniform<dim>(constant, 1, settings);
            for (const auto &leaf : T::Leaves<dim>(constant))
                CHECK(leaf.solid.kind == T::T::SolidCellKind::Fluid);

            // The final cap is the minimum of independently supplied providers.
            // All three represented bodies cover the unit root, so the answer
            // is analytically a uniform level-three tree without distance calls.
            T::C::CartesianSizeRegionSettings box{T::Box(dim, -1, 2), .25};
            T::C::CartesianSizeRegionSettings sphere;
            sphere.region.kind = "sphere";
            for (int a = 0; a < dim; ++a)
                sphere.region.center[size_t(a)] = .5;
            sphere.region.radius = 2;
            sphere.size = .125;
            T::C::CartesianSizeRegionSettings cylinder = sphere;
            cylinder.region.kind = "cylinder";
            cylinder.region.halfLength = 2;
            cylinder.size = .375;
            settings.sizeRegions = {box, cylinder, sphere};
            settings.balance = order == "morton" ? "faceEdge" : "full";
            auto blended = T::C::PrepareCartesianDomainGeometry(dim, settings, T::Communication());
            T::Uniform<dim>(blended, 3, settings);
            for (const auto &leaf : T::Leaves<dim>(blended))
                CHECK(leaf.solid.kind == T::T::SolidCellKind::Fluid);
            std::reverse(settings.sizeRegions.begin(), settings.sizeRegions.end());
            auto reordered = T::C::PrepareCartesianDomainGeometry(dim, settings, T::Communication());
            T::Uniform<dim>(reordered, 3, settings);
        }
        auto local = T::Settings();
        local.balance = "full";
        T::C::CartesianSizeRegionSettings region;
        for (int a = 0; a < dim; ++a)
            region.region.center[size_t(a)] = .23;
        region.region.radius = .12;
        region.size = .125;
        local.sizeRegions = {region};
        auto adaptive = T::C::PrepareCartesianDomainGeometry(dim, local, T::Communication());
        uint64_t near = 0, far = 0;
        for (const auto &leaf : T::Leaves<dim>(adaptive))
        {
            bool containsNear = true, containsFar = true;
            for (int a = 0; a < dim; ++a)
            {
                containsNear = containsNear && leaf.lower[a] <= .23 && leaf.upper[a] > .23;
                containsFar = containsFar && leaf.lower[a] <= .87 && leaf.upper[a] > .87;
            }
            if (containsNear)
            {
                ++near;
                CHECK(leaf.level == 3);
            }
            if (containsFar)
            {
                ++far;
                CHECK(leaf.level < 3);
            }
            CHECK(leaf.solid.kind == T::T::SolidCellKind::Fluid);
        }
        CHECK(T::Global(near) == 1);
        CHECK(T::Global(far) == 1);
    }

    template <int dim>
    void FactorySolids()
    {
        auto settings = T::Settings();
        settings.baseSize = .125;
        settings.solids.push_back({42, 23, T::Box(dim, .08, .42)});
        std::array<double, 3> outside{};
        for (int a = 0; a < dim; ++a)
            outside[size_t(a)] = .8;
        settings.requiredFluidProbes = {outside};
        auto prepared = T::C::PrepareCartesianDomainGeometry(dim, settings, T::Communication());
        T::Uniform<dim>(prepared, 3, settings);
        uint64_t holes = 0;
        for (const auto &leaf : T::Leaves<dim>(prepared))
        {
            bool inside = true;
            for (int a = 0; a < dim; ++a)
                inside = inside && leaf.lower[a] >= .08 && leaf.upper[a] <= .42;
            CHECK((leaf.solid.kind == T::T::SolidCellKind::Hole) == inside);
            if (inside)
            {
                ++holes;
                CHECK(leaf.solid.body == 42);
                CHECK(leaf.solid.zone == 23);
            }
        }
        CHECK(T::Global(holes) == (uint64_t(1) << dim));
        auto bad = settings;
        bad.maximumHoleVolumeFraction = 0;
        CHECK_THROWS(T::C::PrepareCartesianDomainGeometry(dim, bad, T::Communication()));
        bad = settings;
        bad.minimumActiveVolumeFraction = 1;
        CHECK_THROWS(T::C::PrepareCartesianDomainGeometry(dim, bad, T::Communication()));
        bad = settings;
        for (int a = 0; a < dim; ++a)
            bad.requiredFluidProbes[0][size_t(a)] = .25;
        CHECK_THROWS(T::C::PrepareCartesianDomainGeometry(dim, bad, T::Communication()));
        CHECK(prepared.IsCurrent());
    }

    template <int dim>
    void FactoryWall()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        T::Point lowA = T::Point::Zero(), highA = T::Point::Zero(), lowB = T::Point::Zero(), highB = T::Point::Zero();
        for (int a = 0; a < dim; ++a)
        {
            lowA[a] = .08;
            highA[a] = .42;
            lowB[a] = .58;
            highB[a] = .92;
        }
        BoundaryWallTest::Fixture file(mpi, dim, {{lowA, highA, 42}, {lowB, highB, 43}}, dim == 3);
        auto settings = T::Settings();
        settings.baseSize = .125;
        settings.wall.file = file.path;
        settings.wall.readerRank = mpi.size - 1;
        settings.wall.maximumRequestsPerRound = 2;
        settings.wall.maximumFacetsPerRound = 2;
        settings.wall.bodies.push_back({42, 23, "selected", {{-1, "Box0"}}, .0625, 0});
        std::array<double, 3> unselected{};
        for (int a = 0; a < dim; ++a)
            unselected[size_t(a)] = .75;
        settings.requiredFluidProbes = {unselected};
        auto prepared = T::C::PrepareCartesianDomainGeometry(dim, settings, T::Communication());
        uint64_t holes = 0, refined = 0, unselectedFluid = 0;
        for (const auto &leaf : T::Leaves<dim>(prepared))
        {
            bool insideA = true, insideB = true;
            for (int a = 0; a < dim; ++a)
            {
                insideA = insideA && leaf.lower[a] > lowA[a] && leaf.upper[a] < highA[a];
                insideB = insideB && leaf.lower[a] > lowB[a] && leaf.upper[a] < highB[a];
            }
            if (leaf.solid.kind == T::T::SolidCellKind::Hole)
            {
                ++holes;
                CHECK(insideA);
                CHECK(leaf.solid.body == 42);
                CHECK(leaf.solid.zone == 23);
            }
            if (insideA)
                CHECK(leaf.solid.kind == T::T::SolidCellKind::Hole);
            if (insideB)
            {
                ++unselectedFluid;
                CHECK(leaf.solid.kind == T::T::SolidCellKind::Fluid);
            }
            refined += leaf.level == 4;
        }
        CHECK(T::Global(holes) > 0);
        CHECK(T::Global(refined) > 0);
        CHECK(T::Global(unselectedFluid) > 0);
        // A bulk cap also covers the solid. Only certified interior leaves
        // may stay coarse, including after intermediate SFC redistribution.
        settings.excludeSolidInteriorFromSizing = true;
        settings.wallResolution = .0625;
        settings.wall.bodies[0].size = 0;
        settings.wall.bodies[0].band = .25;
        settings.sizeRegions.push_back({T::Box(dim, -1, 2), .0625});
        for (bool imported : {true, false})
        {
            auto selected = settings;
            if (!imported)
            {
                selected.wall = {};
                selected.solids.push_back({42, 23, T::Box(dim, .08, .42)});
            }
            auto contactOnly = selected;
            contactOnly.sizeRegions.clear();
            if (imported)
                contactOnly.wall.bodies[0].band = 0;
            auto surface = T::C::PrepareCartesianDomainGeometry(dim, contactOnly, T::Communication());
            uint64_t contactCount = 0, coarseFluid = 0;
            for (const auto &leaf : T::Leaves<dim>(surface))
            {
                if (leaf.solid.kind == T::T::SolidCellKind::ForcingBand)
                {
                    CHECK(leaf.level == 4);
                    ++contactCount;
                }
                coarseFluid += leaf.solid.IsActive() && leaf.level < 4;
            }
            CHECK(T::Global(contactCount) > 0);
            CHECK(T::Global(coarseFluid) > 0);
            auto adapted = T::C::PrepareCartesianDomainGeometry(dim, selected, T::Communication());
            uint64_t coarse = 0, volume = 0, band = 0;
            for (const auto &leaf : T::Leaves<dim>(adapted))
            {
                if (leaf.solid.IsActive())
                    CHECK(leaf.level == 4);
                else
                {
                    coarse += leaf.level < 4;
                    volume += uint64_t(1) << (dim * (4 - leaf.level));
                }
                band += leaf.solid.kind == T::T::SolidCellKind::ForcingBand;
            }
            CHECK(T::Global(coarse) > 0);
            CHECK(T::Global(volume) == (dim == 2 ? 16 : 64));
            CHECK(T::Global(band) > 0);
        }
        // Selecting only one of the square/cube's boundary patches is open.
        // Ingress must reject it instead of silently making a broad solid.
        settings.wall.bodies[0].patches = {{-1, "b0s0"}};
        CHECK_THROWS(T::C::PrepareCartesianDomainGeometry(dim, settings, T::Communication()));
    }
}

TEST_CASE("Cartesian factory min blends analytic sizes independently of solid geometry in 2D and 3D")
{
    FactorySizing<2>();
    FactorySizing<3>();
}
TEST_CASE("Cartesian factory enforces independent whole-solid certificates and fluid guards")
{
    FactorySolids<2>();
    FactorySolids<3>();
}
TEST_CASE("Cartesian factory selects closed bare-BC lines and shells and prepares wall sizing")
{
    FactoryWall<2>();
    FactoryWall<3>();
}

TEST_CASE("Cartesian configuration round trips through the canonical mesh schema and rejects incompatible controls")
{
    auto settings = T::Settings();
    settings.excludeSolidInteriorFromSizing = true;
    settings.wallResolution = .0625;
    settings.sizeRegions.push_back({T::Box(2, .1, .4), .125});
    settings.solids.push_back({42, 23, T::Box(2, .1, .4)});
    const T::C::Json encoded(settings);
    const auto decoded = encoded.get<T::C::CartesianMeshSettings>();
    CHECK(T::C::Json(decoded) == encoded);
    T::C::Json input{{"defaults", {{"mesh", {{"kind", "cartesian"}, {"dimension", 2}, {"cartesian", encoded}}}, {"numerics", {{"reconstruction", "constant"}, {"limiter", "none"}}}, {"implicit", {{"nIterCellSmoothScale", 0}}}}}};
    const auto config = T::C::SimulationConfig::Resolve(input, 1);
    CHECK(config.Domains()[0].settings.mesh.kind == "cartesian");
    CHECK(T::C::Json(config.Domains()[0].settings.mesh.cartesian) == encoded);
    const auto schema = T::C::SimulationConfig::InputSchema();
    const auto &mesh = schema["properties"]["defaults"]["properties"]["mesh"];
    CHECK(mesh["properties"].contains("cartesian"));
    CHECK(mesh["properties"]["kind"]["enum"] == T::C::Json::array({"unstructured", "cartesian"}));
    for (const auto &entry : std::vector<std::pair<std::string, T::C::Json>>{
             {"/defaults/mesh/cartesian/wallResolution", .03125}, {"/defaults/mesh/cartesian/wallResolution", -1}, {"/defaults/mesh/cartesian/baseSize", -1}, {"/defaults/mesh/cartesian/ordering", "peano"}, {"/defaults/mesh/cartesian/balance", "vertexOnly"}, {"/defaults/mesh/cartesian/maximumLevel", 7}, {"/defaults/mesh/cartesian/minimumSide", .25}, {"/defaults/mesh/cartesian/axes/0/0", 2}, {"/defaults/mesh/cartesian/origin/2", .1}, {"/defaults/mesh/cartesian/maximumHoleVolumeFraction", 1.1}, {"/defaults/mesh/file", "ignored.cgns"}, {"/defaults/mesh/elevation", 1}, {"/defaults/mesh/periodicLengths/0", 1}})
    {
        auto invalid = input;
        invalid[T::C::Json::json_pointer(entry.first)] = entry.second;
        CHECK_THROWS(T::C::SimulationConfig::Resolve(invalid, 1));
    }
    auto duplicate = settings;
    duplicate.solids.push_back(duplicate.solids.front());
    CHECK_THROWS(duplicate.Validate(2));
    auto ambiguous = settings;
    ambiguous.wall.file = "unused.cgns";
    ambiguous.wall.bodies.push_back({43, 23, "body", {{1, "also-a-name"}}, 0, 0});
    CHECK_THROWS(ambiguous.Validate(2));
    CHECK_NOTHROW(settings.Validate(2));
}

TEST_CASE("Passive mesh sizing configuration completes entries and validates controls")
{
    using Json = T::C::Json;
    Json input{{"defaults", {{"mesh", {{"kind", "cartesian"}, {"dimension", 2}, {"cartesian", {{"meshSizeSources", Json::array({{{"file", "source.cgns"}, {"boundaryIds", {{"WALL", 7}}}, {"motion", "body"}}})}}}}}, {"numerics", {{"reconstruction", "constant"}, {"limiter", "none"}}}, {"implicit", {{"nIterCellSmoothScale", 0}}}}}};
    const auto config = T::C::SimulationConfig::Resolve(input, 1);
    const auto &cart = config.Domains()[0].settings.mesh.cartesian;
    REQUIRE(cart.meshSizeSources.size() == 1);
    const auto &source = cart.meshSizeSources.front();
    CHECK(source.file == "source.cgns");
    CHECK(source.metric == "volume");
    CHECK(source.motion == "body");
    CHECK(source.boundaryIds.at("WALL") == 7);
    CHECK(source.averageMinPasses == 0);
    CHECK(source.multiplier == 1);
    CHECK(source.padding == 0);
    CHECK_FALSE(source.repartition);
    CHECK(cart.sizingRoute == "backgroundOwner");
    CHECK(cart.construction.imbalanceTolerance == doctest::Approx(.4));
    for (const auto &entry : std::vector<std::pair<std::string, Json>>{
             {"metric", "bad"}, {"averageMinPasses", -1}, {"multiplier", 0}, {"padding", -1}})
    {
        auto bad = input;
        bad["defaults"]["mesh"]["cartesian"]["meshSizeSources"][0][entry.first] = entry.second;
        CHECK_THROWS(T::C::SimulationConfig::Resolve(bad, 1));
    }
}

TEST_CASE("Cartesian setup coordinates rank-local failures and admits a subsequent valid factory operation")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto context = T::Communication();
    auto settings = T::Settings();
    if (mpi.rank == 0)
        settings.baseSize = -1;
    CHECK_THROWS(T::C::PrepareCartesianDomainGeometry(2, settings, context));
    settings = T::Settings();
    if (mpi.size > 1)
    {
        settings.ordering = mpi.rank == 0 ? "morton" : "hilbert";
        CHECK_THROWS(T::C::PrepareCartesianDomainGeometry(2, settings, context));
    }
    settings = T::Settings();
    auto valid = T::C::PrepareCartesianDomainGeometry(2, settings, context);
    T::Uniform<2>(valid, 1, settings);
}

TEST_CASE("Cartesian Domain admits valid physics after a failed setup on the same geometry")
{
    auto geometry = T::C::PrepareCartesianDomainGeometry(2, T::Settings(), T::Communication());
    auto settings = T::SpatialSettings(2);
    int events = 0;
    DNDS::Diagnostics::SetupProgress progress([&](const auto &)
                                              { ++events; });
    settings.equation.system = "invalid-before-physics";
    CHECK_THROWS(T::C::Domain("tree", geometry, settings, T::C::TimeSettings{}, progress));
    REQUIRE(geometry.IsCurrent());
    settings.equation.system = "compressible";
    events = 0;
    T::C::Domain domain("tree", geometry, settings, T::C::TimeSettings{}, progress);
    CHECK(events > 0);
    CHECK(domain.Discretization().PreparedGeometry().IsCartesian());
    CHECK(domain.Time() == 0);
    CHECK(geometry.IsCurrent());
    // Compile the actual legacy lambda and the explicit empty argument. Neither
    // creates a second setup/evolution driver or executes a hidden simulation.
    const auto legacy = [](T::I, const T::C::DomainConfig &, const DNDS::MPIInfo &)
    { return std::shared_ptr<T::G::UnstructuredMesh>{}; };
    static_assert(std::is_constructible_v<T::C::Simulation, T::C::SimulationConfig, MPI_Comm, decltype(legacy)>);
    static_assert(std::is_same_v<decltype(T::C::Simulation(std::declval<T::C::SimulationConfig>(), std::declval<MPI_Comm>(), {})), T::C::Simulation>);
    const auto typed = [&](T::I, const T::C::DomainConfig &, const DNDS::MPIInfo &)
    { return geometry; };
    static_assert(std::is_constructible_v<T::C::Simulation, T::C::SimulationConfig, MPI_Comm, decltype(typed)>);
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
