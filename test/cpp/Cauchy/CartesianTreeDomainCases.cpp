#include "CartesianTreeCellFixture.hpp"
#include "CartesianGeometryCases.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Input/StateInput.hpp"
#include "Cauchy/Geometry/DomainGeometryAdmission.hpp"
#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/IO/DomainGeometryArchive.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include <hdf5.h>
#include <filesystem>
#include <map>
#include <unistd.h>

namespace
{
    namespace X = CartesianTreeCellTest;
    namespace G = CartesianGeometryTest;
    namespace C = DNDS::Cauchy;
    namespace T = DNDS::Geom::Cartesian;
    namespace D = DNDS::Geom::DyadicTree;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;

    std::string ArchivePath(const char *label)
    {
        int pid = int(getpid());
        MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        return (std::filesystem::temp_directory_path() / (std::string(label) + std::to_string(pid) + ".h5")).string();
    }
    void RemoveArchive(const std::string &path)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        if (mpi.rank == 0)
            CHECK(std::filesystem::remove(path));
        MPI_Barrier(MPI_COMM_WORLD);
    }
    C::DomainSettings DomainSettings(const X::Geometry &geometry, bool acm)
    {
        auto settings = X::Settings(geometry, acm);
        settings.mesh.kind = "cartesian";
        settings.checkpointFullMesh = true;
        settings.implicit.linear.preconditioner = "jacobi";
        settings.numerics.viscousGradient = "polynomial";
        settings.implicit.rejectUnconvergedStages = true;
        if (acm)
        {
            settings.implicit.diagonal = "block";
            settings.implicit.jacobianAction = "assembled";
            settings.initialState = {{"type", "primUP"}, {"state", {0, 0, 0, 3.25}}};
            settings.equation.acmPressureMean = .7;
        }
        if (X::TestDevice() != R::Device::Host())
        {
            settings.execution.device = "cuda";
            settings.execution.deviceOrdinal = X::TestDevice().ordinal;
        }
        return settings;
    }

    void CompareByCellId(const C::Domain &reference, const C::Domain &candidate)
    {
        // Independent tiny-fixture oracle: collect only test values/IDs and
        // compare after sorting by persistent key. Production recovery uses
        // sparse ID routing and must not replicate this global test table.
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        const auto ids = C::CheckpointMetadata::CellIds(reference);
        const auto keys = ids.Read();
        const auto values = X::Read(reference.Dofs().CoupledField().Owned());
        const int count = int(values.rows()), width = int(values.cols());
        std::vector<int> counts(size_t(mpi.size)), offsets(size_t(mpi.size), 0);
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi.comm);
        int total = 0;
        for (int rank = 0; rank < mpi.size; ++rank)
        {
            offsets[size_t(rank)] = total;
            total += counts[size_t(rank)];
        }
        std::vector<I> localIds(size_t(count), 0), allIds(size_t(total), 0);
        std::vector<double> localValues(size_t(count * width)), allValues(size_t(total * width));
        for (int row = 0; row < count; ++row)
        {
            localIds[size_t(row)] = keys.View()(row, 0);
            for (int col = 0; col < width; ++col)
                localValues[size_t(row * width + col)] = values(row, col);
        }
        MPI_Allgatherv(localIds.data(), count, MPI_INT64_T, allIds.data(), counts.data(), offsets.data(), MPI_INT64_T, mpi.comm);
        for (int rank = 0; rank < mpi.size; ++rank)
        {
            counts[size_t(rank)] *= width;
            offsets[size_t(rank)] *= width;
        }
        MPI_Allgatherv(localValues.data(), count * width, MPI_DOUBLE, allValues.data(), counts.data(), offsets.data(), MPI_DOUBLE, mpi.comm);
        std::map<I, int> rows;
        for (int row = 0; row < total; ++row)
            REQUIRE(rows.emplace(allIds[size_t(row)], row).second);
        const auto targetIds = C::CheckpointMetadata::CellIds(candidate);
        const auto targetKeys = targetIds.Read();
        const auto target = X::Read(candidate.Dofs().CoupledField().Owned());
        REQUIRE(target.cols() == width);
        for (I row = 0; row < target.rows(); ++row)
        {
            const auto found = rows.find(targetKeys.View()(row, 0));
            REQUIRE(found != rows.end());
            for (int col = 0; col < width; ++col)
            {
                const double expected = allValues[size_t(found->second * width + col)];
                if (std::isnan(expected))
                    CHECK(std::isnan(target(row, col)));
                else
                    CHECK(target(row, col) == doctest::Approx(expected).epsilon(2e-10).scale(1));
            }
        }
    }

    template <int dim>
    void StaticDomain()
    {
        for (bool acm : {false, true})
        {
            // One root leaf deliberately leaves ranks empty at np>1. The
            // adaptive wall fixture also contains ForcingBand and Hole rows.
            for (bool holes : {false, true})
            {
                X::Fixture<dim> fixture(holes, holes ? X::Solid::Low : X::Solid::None,
                                        dim - 1, false, false, 0);
                auto settings = DomainSettings(fixture.geometry, acm);
                settings.statistics.enabled = true;
                settings.statistics.timeScale = .01;
                C::TimeSettings time;
                time.method = acm ? "bdf2" : "ssprk3";
                C::Domain domain("cartesian", C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, time);
                auto means = X::Read(domain.Dofs().CoupledField().Owned());
                const auto &numbering = domain.Discretization().PreparedGeometry().CartesianNumbering();
                CHECK(means.rows() == X::ActiveCount(fixture.geometry));
                for (I cell = 0; cell < means.rows(); ++cell)
                {
                    const I leaf = numbering.CellToLeaf(cell);
                    CHECK(fixture.geometry.active[size_t(leaf)]);
                    CHECK(numbering.LeafToCell(leaf) == cell);
                }
                for (I leaf = 0; leaf < fixture.geometry.physical.owned; ++leaf)
                    CHECK((numbering.LeafToCell(leaf) != DNDS::UnInitIndex) == bool(fixture.geometry.active[size_t(leaf)]));
                X::Upload(domain.Dofs().CoupledField().Owned(), means, {domain.Discretization().Device(), nullptr});
                CHECK(domain.StableStep(.2) > 0);
                if (acm)
                    CHECK(domain.CaptureStateSnapshot(false).PressureGauge() == std::optional<double>(.7));
                REQUIRE(domain.Advance(.0001).accepted);
                REQUIRE(domain.Advance(.00015).accepted);
                CHECK(domain.Time() == doctest::Approx(.00025));
                CHECK(domain.Epoch().acceptedStep == 2);
                const auto stats = *domain.ReadStatistics();
                CHECK(stats.metadata.at("volume").at("samples") == 2);
                CHECK(stats.cellNames.at(1) == (acm ? "mean_u" : "favre_u"));
                const auto cells = stats.cells.Read();
                for (I cell = 0; cell < means.rows(); ++cell)
                    CHECK(cells.View()(cell, 1) == doctest::Approx(acm ? means(cell, 0) : means(cell, 1) / means(cell, 0)).scale(1));
                const auto after = X::Read(domain.Dofs().CoupledField().Owned());
                for (I cell = 0; cell < after.rows(); ++cell)
                    for (I col = 0; col < after.cols(); ++col)
                        CHECK(after(cell, col) == doctest::Approx(means(cell, col)).epsilon(3e-11).scale(1));
            }
        }
    }

    template <int dim>
    void RestartDomain(bool volume = true)
    {
        for (bool acm : {false, true})
        {
            const auto path = ArchivePath("cartesian-domain-restart-");
            X::Fixture<dim> fixture(true, X::Solid::Low, dim - 1);
            auto settings = DomainSettings(fixture.geometry, acm);
            settings.statistics.enabled = true;
            settings.statistics.timeScale = .001;
            settings.statistics.volume = volume;
            settings.visualizationSharedMesh = false;
            C::TimeSettings time;
            time.method = "bdf2";
            C::Domain direct("restart", C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, time);
            auto values = X::Read(direct.Dofs().CoupledField().Owned());
            const auto centers = G::CompactCenters(direct.Discretization());
            for (I row = 0; row < values.rows(); ++row)
            {
                // A nonconstant, zero-velocity pressure wave exercises
                // accepted BDF history rather than only file roundtrip.
                values.row(row) = X::State(centers[size_t(row)], acm, 0, false, true).transpose();
            }
            X::Upload(direct.Dofs().CoupledField().Owned(), values, {direct.Discretization().Device(), nullptr});
            REQUIRE(direct.Advance(.00001).accepted);
            REQUIRE(direct.Advance(.000015).accepted);
            auto io = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
            auto prepared = direct.PrepareCheckpoint(io, {true, true});
            prepared.Write(path, C::Json::object());
            auto reader = std::make_shared<DNDS::Serializer::SerializerH5>(DNDS::MPIInfo(MPI_COMM_WORLD));
            reader->OpenFile(path, true);
            const auto sections = reader->ListCurrentPath();
            CHECK(sections.count("cartesian_tree"));
            CHECK(sections.count("cartesian_solid"));
            CHECK_FALSE(sections.count("native_mesh"));
            auto recovered = C::DomainGeometryArchive::ReadCartesian(dim, R::CommunicationContext::Duplicate(MPI_COMM_WORLD), reader);
            reader->CloseFile();
            // The recovered solid has no geometry callback or external wall
            // owner; its complete cell and physical patch records are enough.
            C::Domain resumed("restart", std::move(recovered), settings, time);
            resumed.ReadCheckpoint(path, C::Json::object());
            // The instantaneous flux is stale immediately after restore.
            // Saved face statistics must still be available for output.
            CHECK_FALSE(resumed.VisualizationFluxOrigin(false));
            resumed.WriteVisualization(path, 0);
            const auto verify = [&](const std::string &file, const char *field, bool expected)
            {
                const auto data = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
                REQUIRE(data >= 0);
                CHECK(H5Lexists(data, field, H5P_DEFAULT) == int(expected));
                H5Fclose(data);
                RemoveArchive(file);
            };
            verify(path + ".vtkhdf", acm ? "VTKHDF/CellData/mean_u" : "VTKHDF/CellData/favre_u", volume);
            verify(path + "_bnd.vtkhdf", "VTKHDF/CellData/mean_shear_x", true);
            CHECK(resumed.PreviousTimeStep() == .000015);
            CHECK(resumed.Time() == direct.Time());
            const auto expected = C::CheckpointMetadata::GlobalMeshHashes(C::CheckpointMetadata::DescribeMesh(direct), DNDS::MPIInfo(MPI_COMM_WORLD));
            const auto actual = C::CheckpointMetadata::GlobalMeshHashes(C::CheckpointMetadata::DescribeMesh(resumed), DNDS::MPIInfo(MPI_COMM_WORLD));
            CHECK(actual == expected);
            REQUIRE(direct.Advance(.000012).accepted);
            REQUIRE(resumed.Advance(.000012).accepted);
            const auto restored = *resumed.ReadStatistics(), uninterrupted = *direct.ReadStatistics();
            CHECK(restored.metadata.at("volume") == uninterrupted.metadata.at("volume"));
            CHECK(restored.metadata.at("boundary") == uninterrupted.metadata.at("boundary"));
            CHECK(restored.metadata.at("volume").at("samples") == (volume ? 3 : 0));
            CHECK(restored.metadata.at("boundary").at("samples") == 3);
            CHECK(restored.metadata.at("lastStep") == 3);
            CHECK(restored.metadata.at("fluxTrial") == resumed.Epoch().trial);
            CompareByCellId(direct, resumed);
            RemoveArchive(path);
        }
    }
}

TEST_CASE("Cartesian Domain admits empty local ranks and stores only active cells through accepted time steps")
{
    StaticDomain<2>();
    StaticDomain<3>();
}

TEST_CASE("Cartesian Domain BDF history and complete solid checkpoint replay preserve subsequent updates")
{
    RestartDomain<2>();
    RestartDomain<3>();
    RestartDomain<2>(false);
}

TEST_CASE("Cartesian Domain rejects global empty fluid while standalone FV remains valid")
{
    X::Fixture<2> fixture(false, X::Solid::All);
    for (bool acm : {false, true})
    {
        auto settings = DomainSettings(fixture.geometry, acm);
        const C::PreparedDomainGeometry geometry(fixture.space, fixture.mask);
        const auto equation = C::EquationSystem::Resolve(settings.equation);
        const auto physical = C::ResolvePhysicalStateInputs(settings, equation, {});
        C::FiniteVolume plan(geometry, physical.settings, equation);
        CHECK_THROWS(C::ValidateDomainGeometry(plan, plan.Equation()));
        CHECK_THROWS(C::Domain("empty", geometry, settings));
    }
}

TEST_CASE("Cartesian checkpoint identity ignores SFC ownership order but binds levels and solid semantics")
{
    X::Fixture<2> morton(false, X::Solid::Low, 1, false, false, 2, D::SfcOrdering::Morton);
    X::Fixture<2> hilbert(false, X::Solid::Low, 1, false, false, 2, D::SfcOrdering::Hilbert);
    auto settings = DomainSettings(morton.geometry, false);
    settings.statistics.enabled = true;
    settings.statistics.method = "cumulative";
    C::Domain a("identity", C::PreparedDomainGeometry(morton.space, morton.mask), settings);
    C::Domain b("identity", C::PreparedDomainGeometry(hilbert.space, hilbert.mask), settings);
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto hashA = C::CheckpointMetadata::GlobalMeshHashes(C::CheckpointMetadata::DescribeMesh(a), mpi);
    const auto hashB = C::CheckpointMetadata::GlobalMeshHashes(C::CheckpointMetadata::DescribeMesh(b), mpi);
    CHECK(hashA == hashB);
    const auto path = ArchivePath("cartesian-sfc-restart-");
    auto values = X::Read(a.Dofs().CoupledField().Owned());
    const auto centers = G::CompactCenters(a.Discretization());
    for (I row = 0; row < values.rows(); ++row)
        values.row(row) = X::State(centers[size_t(row)], false, 1).transpose();
    X::Upload(a.Dofs().CoupledField().Owned(), values, {a.Discretization().Device(), nullptr});
    a.WriteCheckpoint(path, C::Json::object());
    b.ReadCheckpoint(path, C::Json::object());
    const auto restored = X::Read(b.Dofs().CoupledField().Owned());
    const auto targetCenters = G::CompactCenters(b.Discretization());
    for (I row = 0; row < restored.rows(); ++row)
    {
        const Eigen::VectorXd expected = X::State(targetCenters[size_t(row)], false, 1);
        for (I col = 0; col < restored.cols(); ++col)
            CHECK(restored(row, col) == expected[col]);
    }
    const auto bounds = X::Fixture<2>::Bounds(morton.space, X::Solid::Low, 1);
    DNDS::Geom::AnalyticFrame frame;
    frame.origin = .5 * (bounds.first + bounds.second);
    auto changedMask = T::CartesianSolidMask<2>::Prepare(morton.space, {T::SolidBodyCertificate::Analytic(
                                                                           38, X::WallZone, DNDS::Geom::AnalyticRegion::Box(2, .5 * (bounds.second - bounds.first), frame))});
    C::Domain changed("identity", C::PreparedDomainGeometry(morton.space, changedMask), settings);
    CHECK_THROWS(changed.ReadCheckpoint(path, C::Json::object(), C::CheckpointLoadMode::MeansOnly));
    CHECK_THROWS(changed.ReadCheckpoint(path, C::Json::object()));
    X::Fixture<2> refined(true, X::Solid::Low, 1, false, false, 2);
    C::Domain adapted("identity", C::PreparedDomainGeometry(refined.space, refined.mask), settings);
    CHECK_THROWS(adapted.ReadCheckpoint(path, C::Json::object()));
    RemoveArchive(path);
}
