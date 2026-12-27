#include "CartesianTreeFixture.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include <set>

namespace CartesianTreeCauchyTest
{
    namespace
    {
        constexpr double Gamma = 1.4, Alpha = .35, Beta2 = 2.3;
        R::RowLayout Layout(int kind, I width)
        {
            if (kind == 1)
                return R::RowLayout::ColMajor(0, width, {8, 1});
            if (kind == 2)
                return R::RowLayout::TiledColMajor(0, width, 32);
            return R::RowLayout::Dense(0, width, width + 3);
        }
        void Upload(R::Array<double> &array, const Matrix &values, R::ExecutionContext context)
        {
            REQUIRE(array.RowCount() == values.rows());
            REQUIRE(array.Layout().Width() == size_t(values.cols()));
            R::Array<double> host(array.Layout());
            {
                auto write = host.Write();
                for (I row = 0; row < values.rows(); ++row)
                    for (I col = 0; col < values.cols(); ++col)
                        write.View()(row, col) = values(row, col);
            }
            array.CopyFrom(host, context).Wait();
        }
        Matrix Read(const R::Array<double> &array)
        {
            const auto host = array.To(R::Device::Host());
            const auto read = host.Read();
            Matrix result(host.RowCount(), host.Layout().Width());
            for (I row = 0; row < result.rows(); ++row)
                for (I col = 0; col < result.cols(); ++col)
                    result(row, col) = read.View()(row, col);
            return result;
        }
        Eigen::VectorXd Exterior(Eigen::VectorXd value, const Point &normal, bool acm)
        {
            const int first = acm ? 0 : 1;
            const double density = acm ? 1 : value[0];
            const double speed = value.segment<3>(first).dot(normal) / density;
            for (int d = 0; d < 3; ++d)
                value[first + d] -= 2 * density * speed * normal[d];
            // A stationary reflection preserves kinetic energy and pressure.
            return value;
        }
    }

    C::DomainSettings Settings(const Geometry &geometry, bool acm, bool closed, int variant)
    {
        C::DomainSettings settings;
        settings.mesh.dimension = geometry.physical.dim;
        settings.numerics.reconstruction = "constant";
        settings.numerics.flux = "rusanov";
        settings.numerics.limiter = "none";
        settings.numerics.p1Limiter = "none";
        settings.numerics.characteristicLimiter = false;
        settings.numerics.cfv.maxOrder = 1;
        settings.numerics.cfv.intOrder = 1;
        settings.numerics.metricOrder = 1;
        settings.numerics.cfv.cacheDiffBase = variant != 1;
        settings.execution.overlap = variant != 1;
        settings.execution.haloFreshnessChecks = true;
        settings.execution.layout = variant == 1 ? "soa" : variant == 2 ? "aosoa32"
                                                                        : "aos";
        settings.execution.kernels.rhsMapping = variant == 2 ? "auto" : "thread";
        settings.implicit.nIterCellSmoothScale = 0;
        settings.equation.transport = "inviscid";
        settings.equation.source = "none";
        settings.equation.gamma = Gamma;
        if (acm)
        {
            settings.equation.system = "incompressibleACM";
            settings.equation.eos = "none";
            settings.equation.acmAlpha = Alpha;
            settings.equation.acmBeta2 = Beta2;
            settings.equation.acmEntropyFixRatio = 0;
            settings.equation.referenceScales = {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 1}};
        }
        // Strict BC validation rejects unused zones. Build the global union
        // from the independent active geometry, never production BC packets.
        std::set<int> local;
        for (const auto &faces : geometry.physical.cells)
            for (const auto &face : faces)
                if (face.other == DNDS::UnInitIndex)
                    local.insert(face.zone);
        const std::vector<int> localZones(local.begin(), local.end());
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        const int count = int(localZones.size());
        std::vector<int> counts(size_t(mpi.size)), starts(size_t(mpi.size + 1), 0);
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi.comm);
        for (int rank = 0; rank < mpi.size; ++rank)
            starts[size_t(rank + 1)] = starts[size_t(rank)] + counts[size_t(rank)];
        std::vector<int> zones(size_t(starts.back()));
        MPI_Allgatherv(localZones.data(), count, MPI_INT, zones.data(), counts.data(), starts.data(), MPI_INT, mpi.comm);
        std::sort(zones.begin(), zones.end());
        zones.erase(std::unique(zones.begin(), zones.end()), zones.end());
        for (int zone : zones)
            settings.boundaries[std::to_string(zone)].kind = closed || zone == WallZone ? "slipWall" : "extrapolate";
        return settings;
    }

    Eigen::VectorXd State(const Point &point, bool acm, int pass, bool constant, bool rest)
    {
        const Point x = constant ? Point::Zero() : point;
        const double shift = constant ? 0 : .013 * pass;
        const double rho = 1.17 + .025 * x[0] - .014 * x[1] + .007 * x[2] + shift;
        const double pressure = 1.09 + .019 * x[1] + .008 * x[0] * x[2] + 2 * shift;
        Point velocity{.19 + .031 * x[1] + shift, -.13 + .022 * x[0] - shift, .07 + .017 * x[2]};
        if (rest)
            velocity.setZero();
        Eigen::VectorXd result(acm ? 4 : 5);
        if (acm)
        {
            result.head<3>() = velocity;
            result[3] = pressure;
        }
        else
        {
            result[0] = rho;
            result.segment<3>(1) = rho * velocity;
            result[4] = pressure / (Gamma - 1) + .5 * rho * velocity.squaredNorm();
        }
        return result;
    }

    Eigen::VectorXd Flux(const Eigen::VectorXd &left, const Eigen::VectorXd &right, const Point &normal, bool acm)
    {
        if (acm)
        {
            const double ul = left.head<3>().dot(normal), ur = right.head<3>().dot(normal);
            const double un = .5 * (ul + ur), half = .5 * (1 - Alpha) * un;
            const double radius = std::max(std::abs(un), std::abs(half) + std::sqrt(half * half + Beta2));
            const double dp = radius * (right[3] - left[3]) / Beta2;
            Eigen::VectorXd result(4);
            for (int d = 0; d < 3; ++d)
                result[d] = .5 * (ul * left[d] + ur * right[d] + (left[3] + right[3]) * normal[d] -
                                  radius * (right[d] - left[d]) - (1 + Alpha) * .5 * (left[d] + right[d]) * dp);
            result[3] = .5 * (ul + ur - dp);
            return result;
        }
        const auto physical = [&](const Eigen::VectorXd &value)
        {
            const Point velocity = value.segment<3>(1) / value[0];
            const double pressure = (Gamma - 1) * (value[4] - .5 * value[0] * velocity.squaredNorm());
            const double speed = velocity.dot(normal);
            Eigen::VectorXd flux(5);
            flux[0] = value[0] * speed;
            flux.segment<3>(1) = value.segment<3>(1) * speed + pressure * normal;
            flux[4] = (value[4] + pressure) * speed;
            return std::make_pair(flux, std::abs(speed) + std::sqrt(Gamma * pressure / value[0]));
        };
        const auto a = physical(left), b = physical(right);
        return .5 * (a.first + b.first - std::max(a.second, b.second) * (right - left));
    }

    Matrix Expected(const Geometry &geometry, bool acm, int pass, bool constant, bool rest, bool closed)
    {
        const auto &g = geometry.physical;
        const I activeOwned = std::count(geometry.active.begin(), geometry.active.begin() + g.owned, uint8_t(1));
        Matrix result = Matrix::Zero(activeOwned, acm ? 4 : 5);
        I row = 0;
        for (I cell = 0; cell < g.owned; ++cell)
            if (geometry.active[size_t(cell)])
            {
                const auto left = State(g.centers[size_t(cell)], acm, pass, constant, rest);
                for (const auto &face : g.cells[size_t(cell)])
                {
                    Eigen::VectorXd right = left;
                    if (face.other != DNDS::UnInitIndex)
                        right = State(g.centers[size_t(face.other)], acm, pass, constant, rest);
                    else if (closed || face.zone == WallZone)
                        right = Exterior(left, face.normal, acm);
                    result.row(row) -= face.area * Flux(left, right, face.normal, acm).transpose();
                }
                ++row;
            }
        return result;
    }

    void Check(const Matrix &actual, const Matrix &expected, double tolerance)
    {
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        for (I row = 0; row < actual.rows(); ++row)
            for (I col = 0; col < actual.cols(); ++col)
            {
                INFO("row=", row, ", component=", col);
                CHECK(std::isfinite(actual(row, col)));
                CHECK(actual(row, col) == doctest::Approx(expected(row, col)).epsilon(tolerance).scale(1));
            }
    }

    void CheckBoundary(const C::FiniteVolume &fv, const Geometry &geometry)
    {
        const auto &g = geometry.physical;
        I expected = 0;
        for (const auto &faces : g.cells)
            for (const auto &face : faces)
                expected += face.other == DNDS::UnInitIndex;
        for (bool centers : {false, true})
        {
            const auto points = centers ? fv.BoundaryFaces() : fv.BoundaryPoints();
            // P0 has a maintained center packet and no separate quadrature
            // packet. A single geometric integration point is not a second BC row.
            if (!centers)
            {
                CHECK(points.empty());
                continue;
            }
            REQUIRE(I(points.size()) == expected);
            std::set<I> seen;
            for (const auto &point : points)
            {
                REQUIRE(point.cell >= 0);
                REQUIRE(point.cell < fv.Metrics().NumCell());
                const auto leaf = fv.PreparedGeometry().CartesianNumbering().CellToLeaf(point.cell);
                REQUIRE(leaf < g.owned);
                CHECK(geometry.active[size_t(leaf)]);
                const auto &faces = g.cells[size_t(leaf)];
                const auto found = std::find_if(faces.begin(), faces.end(), [&](const auto &face)
                                                { return face.id == point.face; });
                REQUIRE(found != faces.end());
                CHECK(found->other == DNDS::UnInitIndex);
                CHECK(point.zone == found->zone);
                CHECK_FALSE(point.interface);
                CHECK((Point{point.point[0], point.point[1], point.point[2]} - found->center).norm() < 2e-12);
                CHECK((Point{point.normal[0], point.normal[1], point.normal[2]} - found->normal).norm() < 2e-12);
                CHECK(seen.insert(point.face).second);
            }
        }
        const auto evaluated = fv.AuxiliaryFaces();
        for (const auto face : geometry.ghostOnlyActiveFaces)
            CHECK(std::find(evaluated.begin(), evaluated.end(), face) == evaluated.end());
    }

    std::vector<Point> Centers(const C::FiniteVolume &fv)
    {
        // The domain may have placed its metrics on a GPU. Evaluate the
        // reference centers on the original host geometry for the oracle.
        const auto read = fv.PreparedGeometry().MeshFacade().AcquireRead();
        const auto mesh = read.HostView();
        std::vector<Point> result;
        for (I cell = 0; cell < fv.Metrics().NumCellProc(); ++cell)
        {
            const auto leaf = fv.Metrics().IsCartesian() ? fv.Metrics().CartesianNumbering().CellToLeaf(cell) : cell;
            const G::Elem::Quadrature rule(G::Elem::Element{mesh.CellType(leaf)}, 1);
            result.push_back(mesh.CellMap(leaf, std::get<0>(rule.GetQuadraturePointInfo(0))).point);
        }
        return result;
    }

    Result Run(const C::FiniteVolume &host, const std::vector<Point> &centers, const std::vector<uint8_t> &active,
               bool acm, int layout, int backend, bool capture, bool auxiliary, bool constant, bool rest)
    {
        const auto device = backend == 2 ? TestDevice() : R::Device::Host();
        const R::ExecutionContext copy{device, nullptr};
        const auto plan = device == R::Device::Host() ? host : host.Placed(device, copy);
        if (plan.PreparedGeometry().IsCartesian())
            CHECK_FALSE(bool(plan.Metrics().WallDistance()));
        const auto &equation = plan.Equation();
        const I width = acm ? 4 : 5, owned = plan.Metrics().NumCell();
        std::vector<Point> numericalCenters;
        std::vector<uint8_t> numericalActive;
        if (host.PreparedGeometry().IsCartesian())
        {
            const auto &numbering = host.PreparedGeometry().CartesianNumbering();
            REQUIRE(centers.size() == active.size());
            for (I cell = 0; cell < plan.Metrics().NumCellProc(); ++cell)
            {
                const auto leaf = numbering.CellToLeaf(cell);
                REQUIRE(leaf >= 0);
                REQUIRE(size_t(leaf) < centers.size());
                CHECK(active[size_t(leaf)]);
                numericalCenters.push_back(centers[size_t(leaf)]);
                numericalActive.push_back(active[size_t(leaf)]);
            }
        }
        else
        {
            numericalCenters = centers;
            numericalActive = active;
        }
        REQUIRE(I(numericalCenters.size()) == plan.Metrics().NumCellProc());
        REQUIRE(numericalActive.size() == numericalCenters.size());
        // The shared CUDA RHS requires compact AoS at this entry. CPU runs
        // retain padded AoS and the separate SoA/AoSoA layout coverage.
        auto state = C::EquationDofs::Coupled(equation.Schema(), plan.Metrics().BuildField(
                                                                     backend == 2 ? R::RowLayout::Dense(0, width) : Layout(layout, width)));
        auto residual = C::EquationDofOperations::NewVector(state);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state, {}, C::FiniteVolume::WorkspaceOptions(backend == 0 ? C::FiniteVolume::RHSKernelPolicy::Generic : C::FiniteVolume::RHSKernelPolicy::Auto, capture));
        const auto storage = plan.InspectReconstructionStorage(*reconstruction);
        CHECK_FALSE(storage.polynomialPlan);
        CHECK(storage.coefficientFields == 0);
        CHECK(storage.coefficientOwnedBytes == 0);
        CHECK(storage.coefficientGhostBytes == 0);
        auto execution = host.Settings().execution;
        execution.device = device == R::Device::Host() ? "cpu" : "cuda";
        execution.deviceOrdinal = device == R::Device::Host() ? 0 : device.ordinal;
        execution.hostThreads = backend == 1 ? 1 : 0;
        C::DomainExecutionContext context(execution);
        C::AuxiliaryRequest request;
        request.meanThermodynamics = auxiliary;
        auto values = plan.BuildAuxiliaryValues(request);
        Result result;
        for (int pass = 0; pass < 2; ++pass)
        {
            INFO("backend=", backend, ", layout=", layout, ", pass=", pass, ", acm=", acm);
            Matrix means(owned, width);
            for (I cell = 0; cell < owned; ++cell)
                if (numericalActive[size_t(cell)])
                    means.row(cell) = State(numericalCenters[size_t(cell)], acm, pass, constant, rest).transpose();
                else
                    means.row(cell).setConstant(std::numeric_limits<double>::quiet_NaN());
            Upload(state.CoupledField().Owned(), means, copy);
            Upload(state.CoupledField().Ghost(), Matrix::Constant(state.CoupledField().Ghost().RowCount(), width, std::numeric_limits<double>::quiet_NaN()), copy);
            Upload(residual.CoupledField().Owned(), Matrix::Constant(owned, width, Sentinel), copy);
            if (values.meanThermodynamics)
                Upload(*values.meanThermodynamics, Matrix::Constant(values.meanThermodynamics->RowCount(), values.meanThermodynamics->Layout().Width(), std::numeric_limits<double>::quiet_NaN()), copy);
            // The only scheduling entry used here is the same public request
            // used by Domain. Repeated input publication forces fresh halos.
            plan.Execute(state, *reconstruction, *workspace, context,
                         C::FiniteVolumeEvaluation::Spatial(residual, .1 * pass,
                                                            auxiliary ? DNDS::OptionalRef<C::AuxiliaryValues>(values) : DNDS::OptionalRef<C::AuxiliaryValues>{}));
            result.residual.push_back(Read(residual.CoupledField().Owned()));
            for (I cell = 0; cell < owned; ++cell)
                if (!numericalActive[size_t(cell)])
                    for (I col = 0; col < width; ++col)
                        CHECK(result.residual.back()(cell, col) == 0);
            std::vector<int> zones;
            for (const auto &entry : host.Settings().boundaries)
                zones.push_back(std::stoi(entry.first));
            const auto boundary = plan.LastBoundaryFluxIntegrals(*workspace, zones, context.ComputeStream());
            if (capture)
            {
                REQUIRE(boundary.size() == zones.size());
                Eigen::VectorXd integrated = result.residual.back().colwise().sum().transpose();
                MPI_Allreduce(MPI_IN_PLACE, integrated.data(), int(width), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                Eigen::VectorXd outward = Eigen::VectorXd::Zero(width);
                for (const auto &entry : boundary)
                {
                    REQUIRE(I(entry.flux.size()) == width);
                    for (I col = 0; col < width; ++col)
                        outward[col] += entry.flux[size_t(col)];
                }
                // Both quantities use Cauchy's negative-outward integrated
                // convention. There is no second multiplication by cell volume.
                Check(integrated, outward, 2e-10);
            }
            else
                CHECK(boundary.empty());
        }
        return result;
    }

    I Global(I value)
    {
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        return value;
    }
}
