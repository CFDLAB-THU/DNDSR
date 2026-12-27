#include "CartesianTreeCellFixture.hpp"
#include "CartesianGeometryCases.hpp"
#include "../Geom/CartesianPeriodicFixture.hpp"
#include "Cauchy/IO/OutputFields.hpp"
#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include <hdf5.h>
#include <filesystem>
#include <future>
#include <unistd.h>

namespace
{
    namespace T = CartesianTreeCellTest;
    namespace G = CartesianGeometryTest;
    namespace P = CartesianPeriodicTest;
    namespace C = DNDS::Cauchy;
    namespace R = DNDS::Runtime;
    using T::I;
    using T::Matrix;
    using T::Point;

    std::string Prefix()
    {
        static int sequence = 0;
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        int token = getpid();
        MPI_Bcast(&token, 1, MPI_INT, 0, mpi.comm);
        return (std::filesystem::temp_directory_path() /
                ("dnds-cartesian-output-" + std::to_string(token) + "-" + std::to_string(sequence++)))
            .string();
    }
    template <class Value>
    std::vector<Value> Dataset(const std::string &path, const std::string &name, hid_t type)
    {
        const auto file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE(file >= 0);
        const auto data = H5Dopen(file, ("VTKHDF/" + name).c_str(), H5P_DEFAULT);
        REQUIRE(data >= 0);
        const auto space = H5Dget_space(data);
        const auto count = H5Sget_simple_extent_npoints(space);
        REQUIRE(count >= 0);
        std::vector<Value> values(size_t(count), Value{});
        if (count)
            REQUIRE(H5Dread(data, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
        H5Sclose(space);
        H5Dclose(data);
        H5Fclose(file);
        return values;
    }
    std::vector<double> Gather(const std::vector<double> &local)
    {
        // Small independent test oracle only; not a production gather.
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        const int n = int(local.size());
        std::vector<int> counts(size_t(mpi.size)), starts(size_t(mpi.size + 1));
        MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi.comm);
        for (int rank = 0; rank < mpi.size; ++rank)
            starts[size_t(rank + 1)] = starts[size_t(rank)] + counts[size_t(rank)];
        std::vector<double> result(size_t(starts.back()));
        MPI_Allgatherv(local.data(), n, MPI_DOUBLE, result.data(), counts.data(), starts.data(), MPI_DOUBLE, mpi.comm);
        return result;
    }
    void Remove(const std::string &prefix)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        if (DNDS::MPIInfo(MPI_COMM_WORLD).rank == 0)
        {
            std::filesystem::remove(prefix + ".vtkhdf");
            std::filesystem::remove(prefix + "_bnd.vtkhdf");
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    template <int dim>
    void Fields()
    {
        T::Fixture<dim> fixture(true, T::Solid::Low, dim - 1, true);
        for (bool acm : {false, true})
        {
            const auto settings = T::Settings(fixture.geometry, acm);
            C::FiniteVolume host(C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, C::EquationSystem::Resolve(settings.equation));
            T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int layout)
                        {
                auto field = T::Field(plan, layout);
                auto means = G::CompactRows(T::Means(fixture.geometry, acm), plan.PreparedGeometry().CartesianNumbering());
                T::Upload(field.CoupledField().Owned(), means, lane.Context());
                const auto output = C::OutputFields::Submit(engine, lane, plan.Metrics(), field, plan.Equation());
                engine.Synchronize();
                const auto actual = T::Read(output.CopyToHost(lane.Context()));
                REQUIRE(actual.cols() == means.cols() + (acm ? 0 : 6));
                for (I row = 0; row < means.rows(); ++row)
                {
                    for (I j = 0; j < means.cols(); ++j)
                        CHECK(std::memcmp(&actual(row, j), &means(row, j), sizeof(double)) == 0);
                    if (!acm)
                    {
                        const double rho = means(row, 0);
                        const Point velocity = means.template block<1, 3>(row, 1).transpose() / rho;
                        const double pressure = (settings.equation.gamma - 1) * (means(row, 4) - .5 * rho * velocity.squaredNorm());
                        CHECK(actual(row, 5) == doctest::Approx(pressure).epsilon(2e-13));
                        CHECK(actual(row, 6) == doctest::Approx(pressure / (rho * plan.Equation().Gas().gasConstant)).epsilon(2e-13));
                        for (int d = 0; d < 3; ++d) CHECK(actual(row, 7 + d) == doctest::Approx(velocity[d]).epsilon(2e-13));
                        CHECK(actual(row, 10) == doctest::Approx(velocity.norm() / std::sqrt(settings.equation.gamma * pressure / rho)).epsilon(2e-13));
                    }
                }
                auto changed = means;
                bool bad = false;
                if (means.rows())
                {
                    changed(0, 0) = T::Poison;
                    bad = true;
                }
                T::Upload(field.CoupledField().Owned(), changed, lane.Context());
                const auto invalid = C::OutputFields::Submit(engine, lane, plan.Metrics(), field, plan.Equation());
                engine.Synchronize();
                if (bad) CHECK_THROWS(invalid.CopyToHost(lane.Context()));
                else CHECK_NOTHROW(invalid.CopyToHost(lane.Context()));
                T::Upload(field.CoupledField().Owned(), means, lane.Context());
                const auto retry = C::OutputFields::Submit(engine, lane, plan.Metrics(), field, plan.Equation());
                engine.Synchronize();
                CHECK_NOTHROW(retry.CopyToHost(lane.Context())); });
        }
    }

    C::PreparedVisualization Capture(const C::PreparedDomainGeometry &source, C::DomainSettings settings,
                                     const Matrix &means, bool device)
    {
        settings.execution.device = device ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = device ? T::TestDevice().ordinal : 0;
        settings.execution.layout = "aos";
        settings.visualizationSharedMesh = false;
        C::DomainExecutionContext execution(settings.execution);
        C::FiniteVolume host(source, settings, C::EquationSystem::Resolve(settings.equation));
        const auto plan = device ? host.Placed(T::TestDevice(), execution.ComputeStream().Context()) : host;
        auto state = C::EquationDofs::Coupled(plan.Equation().Schema(), plan.Metrics().BuildField(R::RowLayout::Dense(0, means.cols())));
        auto residual = C::EquationDofOperations::NewVector(state);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state, {}, C::FiniteVolume::WorkspaceOptions(C::FiniteVolume::RHSKernelPolicy::Auto, true));
        const auto compact = G::CompactRows(means, plan.PreparedGeometry().CartesianNumbering());
        T::Upload(state.CoupledField().Owned(), compact, execution.ComputeStream().Context());
        T::Upload(state.CoupledField().Ghost(), Matrix::Constant(state.CoupledField().Ghost().RowCount(), means.cols(), T::Poison), execution.ComputeStream().Context());
        plan.Execute(state, *reconstruction, *workspace, execution, C::FiniteVolumeEvaluation::Spatial(residual, .375));
        auto result = plan.PrepareVisualization(state, *reconstruction, *workspace, .375, 0, {});
        // Capture must be detached from numerical values as well as lifetime.
        T::Upload(state.CoupledField().Owned(), Matrix::Constant(compact.rows(), compact.cols(), 99), execution.ComputeStream().Context());
        return result;
    }

    template <int dim>
    void Detached()
    {
        for (bool includeHoles : {false, true})
            for (bool acm : {false, true})
            {
                const bool device = T::TestDevice() != R::Device::Host();
                std::optional<C::PreparedVisualization> prepared;
                std::vector<double> expectedCells, expectedFaces;
                {
                    T::Fixture<dim> fixture(true, T::Solid::Low, 0, true, false, 2,
                                            includeHoles ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton);
                    auto settings = T::Settings(fixture.geometry, acm, true);
                    settings.visualizationIncludeHoles = includeHoles;
                    Matrix means(fixture.geometry.physical.owned, acm ? 4 : 5);
                    for (I row = 0; row < means.rows(); ++row)
                    {
                        const auto &point = fixture.geometry.physical.centers[size_t(row)];
                        means.row(row) = T::State(point, acm, 0, false, true).transpose();
                        expectedCells.insert(expectedCells.end(), {point[0], point[1], point[2], double(fixture.geometry.active[size_t(row)])});
                        for (const auto &face : fixture.geometry.physical.cells[size_t(row)])
                            if (face.other == DNDS::UnInitIndex)
                            {
                                const double pressure = acm ? means(row, 3) : .4 * means(row, 4);
                                expectedFaces.insert(expectedFaces.end(), {face.center[0], face.center[1], face.center[2],
                                                                           face.normal[0] * face.area, face.normal[1] * face.area, face.normal[2] * face.area,
                                                                           double(face.zone), pressure});
                            }
                    }
                    prepared.emplace(Capture(C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, means, device));
                    CHECK(T::Global(fixture.geometry.parentOneWalls) > 0);
                    CHECK(T::Global(fixture.geometry.splitWalls) > 0);
                }
                expectedCells = Gather(expectedCells);
                expectedFaces = Gather(expectedFaces);
                const auto prefix = Prefix();
                const auto io = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
                const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
                if (mpi.size > 1)
                {
                    MPI_Comm reversed = MPI_COMM_NULL;
                    MPI_Comm_split(mpi.comm, 0, mpi.size - 1 - mpi.rank, &reversed);
                    const auto wrong = R::CommunicationContext::Duplicate(reversed);
                    MPI_Comm_free(&reversed);
                    CHECK_THROWS(prepared->Write(prefix, wrong));
                }
                int thread = MPI_THREAD_SINGLE;
                MPI_Query_thread(&thread);
                if (thread == MPI_THREAD_MULTIPLE)
                {
                    auto write = std::async(std::launch::async, [&]
                                            { prepared->Write(prefix, io); });
                    int count = 1;
                    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, mpi.comm);
                    CHECK(count == mpi.size);
                    write.get();
                }
                else
                    prepared->Write(prefix, io);
                const auto points = Dataset<double>(prefix + ".vtkhdf", "Points", H5T_NATIVE_DOUBLE);
                const auto holes = Dataset<uint8_t>(prefix + ".vtkhdf", "CellData/Hole", H5T_NATIVE_UCHAR);
                const auto values = Dataset<double>(prefix + ".vtkhdf", acm ? "CellData/p" : "CellData/rho", H5T_NATIVE_DOUBLE);
                REQUIRE(holes.size() * 4 == expectedCells.size());
                REQUIRE(points.size() == holes.size() * (1 << dim) * 3);
                REQUIRE(values.size() == holes.size());
                std::vector<uint8_t> hidden;
                if (!includeHoles)
                    hidden = Dataset<uint8_t>(prefix + ".vtkhdf", "CellData/vtkGhostType", H5T_NATIVE_UCHAR);
                for (size_t row = 0; row < holes.size(); ++row)
                {
                    Point center = Point::Zero();
                    for (int vertex = 0; vertex < (1 << dim); ++vertex)
                        for (int d = 0; d < 3; ++d)
                            center[d] += points[(row * (1 << dim) + size_t(vertex)) * 3 + size_t(d)] / (1 << dim);
                    for (int d = 0; d < 3; ++d)
                        CHECK(center[d] == doctest::Approx(expectedCells[row * 4 + size_t(d)]).epsilon(2e-12).scale(1));
                    CHECK(holes[row] == !bool(expectedCells[row * 4 + 3]));
                    if (!includeHoles)
                        CHECK(hidden[row] == (holes[row] ? 32 : 0));
                    if (holes[row])
                        CHECK(std::isnan(values[row]));
                    else
                        CHECK(values[row] == doctest::Approx(T::State(center, acm, 0, false, true)[acm ? 3 : 0]).epsilon(2e-12));
                }
                const auto boundaryPoints = Dataset<double>(prefix + "_bnd.vtkhdf", "Points", H5T_NATIVE_DOUBLE);
                const auto zones = Dataset<int>(prefix + "_bnd.vtkhdf", "CellData/bnd_zone_id", H5T_NATIVE_INT);
                const auto normals = Dataset<double>(prefix + "_bnd.vtkhdf", "CellData/norm", H5T_NATIVE_DOUBLE);
                const auto tangent = Dataset<double>(prefix + "_bnd.vtkhdf", "CellData/force_tangential", H5T_NATIVE_DOUBLE);
                std::array<std::vector<double>, 3> momentum;
                for (int d = 0; d < 3; ++d)
                    momentum[size_t(d)] = Dataset<double>(prefix + "_bnd.vtkhdf", std::string("CellData/flux_") + (acm ? std::array<const char *, 3>{"u", "v", "w"}[size_t(d)] : std::array<const char *, 3>{"rhou", "rhov", "rhow"}[size_t(d)]) + "_facial", H5T_NATIVE_DOUBLE);
                REQUIRE(zones.size() * 8 == expectedFaces.size());
                REQUIRE(boundaryPoints.size() == zones.size() * (1 << (dim - 1)) * 3);
                for (size_t row = 0; row < zones.size(); ++row)
                {
                    Point center = Point::Zero();
                    for (int vertex = 0; vertex < (1 << (dim - 1)); ++vertex)
                        for (int d = 0; d < 3; ++d)
                            center[d] += boundaryPoints[(row * (1 << (dim - 1)) + size_t(vertex)) * 3 + size_t(d)] / (1 << (dim - 1));
                    size_t found = expectedFaces.size();
                    for (size_t k = 0; k < expectedFaces.size(); k += 8)
                        if ((center - Point(expectedFaces[k], expectedFaces[k + 1], expectedFaces[k + 2])).norm() < 2e-12)
                            found = k;
                    REQUIRE(found < expectedFaces.size());
                    CHECK(zones[row] == int(expectedFaces[found + 6]));
                    const Point area(expectedFaces[found + 3], expectedFaces[found + 4], expectedFaces[found + 5]);
                    for (int d = 0; d < 3; ++d)
                    {
                        CHECK(normals[3 * row + size_t(d)] == doctest::Approx(area[d]).epsilon(2e-12).scale(1));
                        CHECK(momentum[size_t(d)][row] == doctest::Approx(-expectedFaces[found + 7] * area[d] / area.norm()).epsilon(2e-11).scale(1));
                        CHECK(std::abs(tangent[3 * row + size_t(d)]) < 2e-11);
                    }
                }
                Remove(prefix);
            }
    }

    template <int dim>
    void PeriodicWalls()
    {
        for (int holeSide = 0; holeSide < 2; ++holeSide)
        {
            std::optional<C::PreparedVisualization> prepared;
            double origin = 0, side = 0;
            {
                P::Fixture<dim> fixture(P::D::SfcOrdering::Morton, 2);
                const auto &root = fixture.space.Mesh().Root();
                origin = root.origin[0];
                side = root.side;
                Point lo = Point::Zero(), hi = Point::Zero();
                for (int a = 0; a < dim; ++a)
                {
                    lo[a] = root.origin[size_t(a)] - side;
                    hi[a] = root.origin[size_t(a)] + 2 * side;
                }
                lo[0] = origin + (holeSide ? .625 : -.125) * side;
                hi[0] = origin + (holeSide ? 1.125 : .375) * side;
                T::G::AnalyticFrame frame;
                frame.origin = .5 * (lo + hi);
                auto body = T::T::SolidBodyCertificate::Analytic(37, 101, T::G::AnalyticRegion::Box(dim, .5 * (hi - lo), frame));
                body.faceZoneDefinition = "output-test-periodic-material-face-" + std::to_string(holeSide);
                body.faceZone = [origin, side, holeSide](I, const auto &, const auto &center)
                {
                    const double q = (center.Approximate().value[0] - origin) / side;
                    return int32_t(holeSide ? (q > .9 ? 101 : 102) : (q < .1 ? 101 : 102));
                };
                const auto mask = T::T::CartesianSolidMask<dim>::Prepare(fixture.space, {body});
                C::DomainSettings settings;
                settings.mesh.dimension = dim;
                settings.numerics.reconstruction = "constant";
                settings.numerics.limiter = settings.numerics.p1Limiter = "none";
                settings.numerics.cfv.intOrder = settings.numerics.metricOrder = 1;
                settings.implicit.nIterCellSmoothScale = 0;
                settings.equation.transport = "inviscid";
                settings.boundaries["101"].kind = settings.boundaries["102"].kind = "slipWall";
                const auto &tree = fixture.space.Mesh().Topology();
                Matrix means = Matrix::Zero(tree.OwnedCount(), 5);
                for (I row = 0; row < means.rows(); ++row)
                {
                    const double q = std::ldexp(double(tree.OwnedNode(row).anchor[0]), -int(tree.Topology().Height()));
                    if (holeSide ? q >= .75 : q < .25)
                        means.row(row).setConstant(T::Poison);
                    else
                    {
                        means(row, 0) = 1;
                        means(row, 4) = 2.5;
                    }
                }
                prepared.emplace(Capture(C::PreparedDomainGeometry(fixture.space, mask), settings, means,
                                         T::TestDevice() != R::Device::Host()));
            }
            const auto prefix = Prefix();
            prepared->Write(prefix, R::CommunicationContext::Duplicate(MPI_COMM_WORLD));
            const auto points = Dataset<double>(prefix + "_bnd.vtkhdf", "Points", H5T_NATIVE_DOUBLE);
            const auto zones = Dataset<int>(prefix + "_bnd.vtkhdf", "CellData/bnd_zone_id", H5T_NATIVE_INT);
            const auto normals = Dataset<double>(prefix + "_bnd.vtkhdf", "CellData/norm", H5T_NATIVE_DOUBLE);
            REQUIRE(zones.size() == size_t(2 * (1 << (2 * (dim - 1)))));
            REQUIRE(points.size() == zones.size() * (1 << (dim - 1)) * 3);
            size_t seam = 0;
            for (size_t row = 0; row < zones.size(); ++row)
            {
                CHECK((zones[row] == 101 || zones[row] == 102));
                const bool periodic = zones[row] == 101;
                seam += periodic;
                const double q = periodic ? (holeSide ? 0. : 1.) : (holeSide ? .75 : .25);
                for (int vertex = 0; vertex < (1 << (dim - 1)); ++vertex)
                    CHECK(points[(row * (1 << (dim - 1)) + size_t(vertex)) * 3] == doctest::Approx(origin + side * q).epsilon(2e-12).scale(1));
                const double sign = periodic == (holeSide == 0) ? 1 : -1;
                for (int d = 0; d < 3; ++d)
                    CHECK(normals[3 * row + size_t(d)] == doctest::Approx(d == 0 ? sign * std::pow(side / 4, dim - 1) : 0).epsilon(2e-12).scale(1));
            }
            CHECK(seam * 2 == zones.size());
            Remove(prefix);
        }
    }

    void CompactCheckpointStatistics()
    {
        T::Fixture<2> first(true, T::Solid::Low, 0, true, false, 2, T::D::SfcOrdering::Morton);
        T::Fixture<2> second(true, T::Solid::Low, 0, true, false, 2, T::D::SfcOrdering::Hilbert);
        auto settings = T::Settings(first.geometry, false, true);
        settings.mesh.kind = "cartesian";
        settings.statistics.enabled = true;
        settings.statistics.timeScale = .01;
        settings.visualizationSharedMesh = false;
        C::TimeSettings time;
        time.method = "ssprk3";
        C::Domain source("compact", C::PreparedDomainGeometry(first.space, first.mask), settings, time);
        C::Domain target("compact", C::PreparedDomainGeometry(second.space, second.mask), settings, time);
        auto initial = T::Read(source.Dofs().CoupledField().Owned());
        const auto &sourceNumbering = source.Discretization().PreparedGeometry().CartesianNumbering();
        for (I cell = 0; cell < initial.rows(); ++cell)
        {
            const auto &point = first.geometry.physical.centers[size_t(sourceNumbering.CellToLeaf(cell))];
            initial.row(cell) = T::State(point, false, 0, false, true).transpose();
        }
        T::Upload(source.Dofs().CoupledField().Owned(), initial, {source.Discretization().Device(), nullptr});
        REQUIRE(source.Advance(.00001).accepted);
        const auto path = Prefix() + ".h5";
        source.WriteCheckpoint(path, C::Json::object(), true);
        {
            auto reader = std::make_shared<DNDS::Serializer::SerializerH5>(DNDS::MPIInfo(MPI_COMM_WORLD));
            reader->OpenFile(path, true);
            std::string encoded;
            reader->ReadString("metadata_json", encoded);
            CHECK(C::Json::parse(encoded).at("cartesian_field_rows") == "compact_morton_v1");
            const auto entries = reader->ListCurrentPath();
            CHECK(entries.count("cartesian_tree"));
            CHECK(entries.count("cartesian_solid"));
            const auto stored = C::CheckpointMetadata::StoredRows(reader, "cell_ids");
            const auto active = T::Global(I(initial.rows()));
            CHECK(stored == active);
            CHECK(stored < T::Global(first.geometry.physical.owned));
            reader->CloseFile();
        }
        target.ReadCheckpoint(path, C::Json::object());
        const auto before = T::Read(source.Dofs().CoupledField().Owned());
        const auto after = T::Read(target.Dofs().CoupledField().Owned());
        const auto sourceStats = source.ReadStatistics(), targetStats = target.ReadStatistics();
        REQUIRE(sourceStats);
        REQUIRE(targetStats);
        CHECK(sourceStats->metadata.at("volume").at("samples") == 1);
        CHECK(targetStats->metadata.at("volume") == sourceStats->metadata.at("volume"));
        const auto saved = sourceStats->cells.Read();
        std::vector<double> local;
        for (I cell = 0; cell < before.rows(); ++cell)
        {
            const auto &point = first.geometry.physical.centers[size_t(sourceNumbering.CellToLeaf(cell))];
            local.insert(local.end(), {point[0], point[1], before(cell, 0), saved.View()(cell, 0)});
        }
        const auto expected = Gather(local);
        const auto &targetNumbering = target.Discretization().PreparedGeometry().CartesianNumbering();
        const auto restored = targetStats->cells.Read();
        for (I cell = 0; cell < after.rows(); ++cell)
        {
            const auto &point = second.geometry.physical.centers[size_t(targetNumbering.CellToLeaf(cell))];
            size_t match = expected.size();
            for (size_t i = 0; i < expected.size(); i += 4)
                if (std::abs(expected[i] - point[0]) < 1e-12 && std::abs(expected[i + 1] - point[1]) < 1e-12)
                    match = i;
            REQUIRE(match < expected.size());
            CHECK(after(cell, 0) == doctest::Approx(expected[match + 2]).epsilon(2e-12));
            CHECK(restored.View()(cell, 0) == doctest::Approx(expected[match + 3]).epsilon(2e-12));
        }
        const auto prefix = Prefix();
        target.WriteVisualization(prefix, 0);
        const auto points = Dataset<double>(prefix + ".vtkhdf", "Points", H5T_NATIVE_DOUBLE);
        const auto holes = Dataset<uint8_t>(prefix + ".vtkhdf", "CellData/Hole", H5T_NATIVE_UCHAR);
        const auto pressure = Dataset<double>(prefix + ".vtkhdf", "CellData/mean_p", H5T_NATIVE_DOUBLE);
        REQUIRE(points.size() == holes.size() * 12);
        REQUIRE(pressure.size() == holes.size());
        for (size_t row = 0; row < holes.size(); ++row)
        {
            if (holes[row])
            {
                CHECK(std::isnan(pressure[row]));
                continue;
            }
            double x = 0, y = 0;
            for (size_t vertex = 0; vertex < 4; ++vertex)
            {
                x += points[row * 12 + vertex * 3] / 4;
                y += points[row * 12 + vertex * 3 + 1] / 4;
            }
            size_t match = expected.size();
            for (size_t i = 0; i < expected.size(); i += 4)
                if (std::abs(expected[i] - x) < 1e-12 && std::abs(expected[i + 1] - y) < 1e-12)
                    match = i;
            REQUIRE(match < expected.size());
            CHECK(pressure[row] == doctest::Approx(expected[match + 3]).epsilon(2e-12));
        }
        Remove(prefix);
        MPI_Barrier(MPI_COMM_WORLD);
        if (DNDS::MPIInfo(MPI_COMM_WORLD).rank == 0)
            std::filesystem::remove(path);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    void CompactInternalCheckpoint()
    {
        T::Fixture<2> fixture(true, T::Solid::Low, 0, true, false, 2);
        auto settings = T::Settings(fixture.geometry, false, true);
        settings.mesh.kind = "cartesian";
        settings.implicit.iterations = settings.implicit.minIterations = 3;
        settings.implicit.relativeTolerance = 1;
        settings.statistics.enabled = true;
        settings.statistics.timeScale = .01;
        C::TimeSettings time;
        time.method = "bdf2";
        C::Domain direct("compact-internal", C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, time);
        C::Domain resumed("compact-internal", C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, time);
        C::OutputSettings output;
        output.implicit.exactCheckpoint = true;
        const C::Json config{{"test", "compact internal"}, {"output", output}};
        const auto path = Prefix() + ".h5";
        bool written = false;
        direct.SetQuiescentObserver([&](const C::NonlinearSolveState &cursor)
                                    {
            if (!written && !cursor.terminal)
            {
                direct.WriteInternalCheckpoint(path, config, cursor);
                written = true;
            } });
        REQUIRE(direct.Advance(.00001).accepted);
        REQUIRE(written);
        resumed.ReadCheckpoint(path, config);
        REQUIRE(resumed.Advance(.00001).accepted);
        const auto a = T::Read(direct.Dofs().CoupledField().Owned());
        const auto b = T::Read(resumed.Dofs().CoupledField().Owned());
        REQUIRE(a.rows() == b.rows());
        REQUIRE(a.cols() == b.cols());
        for (I row = 0; row < a.rows(); ++row)
            for (I column = 0; column < a.cols(); ++column)
                CHECK(a(row, column) == doctest::Approx(b(row, column)).epsilon(2e-12).scale(1));
        REQUIRE(direct.ReadStatistics());
        REQUIRE(resumed.ReadStatistics());
        CHECK(direct.ReadStatistics()->metadata.at("volume") == resumed.ReadStatistics()->metadata.at("volume"));
        MPI_Barrier(MPI_COMM_WORLD);
        if (DNDS::MPIInfo(MPI_COMM_WORLD).rank == 0)
            std::filesystem::remove(path);
        MPI_Barrier(MPI_COMM_WORLD);
    }
}

TEST_CASE("Cartesian compact checkpoint and statistics survive a changed tree ordering")
{
    CompactCheckpointStatistics();
}

TEST_CASE("Cartesian compact exact internal checkpoint resumes its nonlinear solve")
{
    CompactInternalCheckpoint();
}

TEST_CASE("Cartesian output fields evaluate compact active rows on CPU and CUDA")
{
    Fields<2>();
    Fields<3>();
}
TEST_CASE("Detached Cartesian VTKHDF snapshots retain physical patches masks fields and duplicate I/O contexts")
{
    Detached<2>();
    Detached<3>();
}
TEST_CASE("Common output configuration defaults to hiding holes and round trips its visibility option")
{
    for (bool show : {false, true})
    {
        C::OutputSettings settings;
        CHECK_FALSE(settings.visualizationIncludeHoles);
        settings.visualizationIncludeHoles = show;
        CHECK(C::Json(settings).get<C::OutputSettings>().visualizationIncludeHoles == show);
        const C::Json input{{"output", {{"visualizationIncludeHoles", show}}}};
        const auto resolved = C::SimulationConfig::ResolveCollective(input, MPI_COMM_WORLD);
        CHECK(resolved.Domains()[0].settings.visualizationIncludeHoles == show);
    }
}
TEST_CASE("Cartesian boundary output separates material-frame periodic wall positions and body-frame zones")
{
    PeriodicWalls<2>();
    PeriodicWalls<3>();
}
