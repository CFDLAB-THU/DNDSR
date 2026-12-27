#include "CartesianTreeCellFixture.hpp"
#include "CartesianGeometryCases.hpp"
#include "../Geom/CartesianPeriodicFixture.hpp"

namespace
{
    namespace X = CartesianTreeCellTest;
    namespace G = CartesianGeometryTest;
    namespace P = CartesianPeriodicTest;
    namespace C = DNDS::Cauchy;
    namespace T = DNDS::Geom::Cartesian;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;
    using Point = Eigen::Vector3d;
    using Matrix = Eigen::MatrixXd;

    template <int dim>
    Point Logical(const T::CartesianRoot<dim> &root, const Point &point)
    {
        Point origin = Point::Zero();
        for (int axis = 0; axis < dim; ++axis)
            origin[axis] = root.origin[size_t(axis)];
        return P::Axes(root).transpose() * (point - origin) / root.side;
    }

    template <int dim>
    Eigen::VectorXd Sample(const T::CartesianRoot<dim> &root, const Point &point, bool acm, int pass, bool constant)
    {
        const Point q = Logical(root, point);
        const double pi = std::acos(-1.);
        const auto wave = [&](int axis, double phase)
        { return constant ? 0. : std::sin(2 * pi * q[axis] + phase + .17 * pass); };
        const double density = 1.2 + .07 * wave(0, .2), pressure = 1.1 + .05 * wave(1, .6);
        const Point velocity = P::Axes(root) * Point{.18 + .04 * wave(1, .3), -.09 + .03 * wave(0, .8),
                                                     .06 + (dim == 3 ? .02 * wave(2, .4) : 0.)};
        Eigen::VectorXd result(acm ? 4 : 5);
        if (acm)
        {
            result.head<3>() = velocity;
            result[3] = pressure;
        }
        else
        {
            result[0] = density;
            result.segment<3>(1) = density * velocity;
            result[4] = pressure / .4 + .5 * density * velocity.squaredNorm();
        }
        return result;
    }

    C::DomainSettings Settings(int dim, bool acm, int reconstruction, bool walls = false)
    {
        X::Geometry geometry;
        geometry.physical.dim = dim;
        auto result = X::Settings(geometry, acm);
        if (reconstruction)
        {
            result.numerics.reconstruction = "gradient";
            result.numerics.gradient = reconstruction == 1 ? "leastSquares" : "greenGauss";
        }
        if (reconstruction >= 3)
        {
            result.numerics.reconstruction = "variational";
            result.numerics.cfv.maxOrder = reconstruction == 3 ? 2 : 3;
            result.numerics.cfv.intOrder = reconstruction == 3 ? 4 : 6;
            result.numerics.cfv.SORInstead = false;
            result.numerics.cfv.jacobiRelax = .7;
            result.numerics.reconstructionIterations = 2;
            result.numerics.reconstructionTolerance = 0;
            result.numerics.limiter = reconstruction == 4 ? "WBAP" : "none";
            result.execution.reconstructionKernel = "fp64";
        }
        result.numerics.positivity = false;
        result.numerics.faceFallback = false;
        if (walls)
            for (int zone : {21, 22})
                result.boundaries[std::to_string(zone)].kind = "slipWall";
        return result;
    }

    template <int dim>
    std::vector<Matrix> Execute(const C::PreparedDomainGeometry &source, const T::CartesianRoot<dim> &root,
                                C::DomainSettings settings, const std::vector<uint8_t> &active,
                                bool acm, bool constant, int backend)
    {
        const bool cuda = backend == 2 && X::TestDevice() != R::Device::Host();
        settings.execution.device = cuda ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = cuda ? X::TestDevice().ordinal : 0;
        settings.execution.hostThreads = backend == 1 ? 1 : 0;
        settings.execution.overlap = backend != 1;
        settings.numerics.cfv.cacheDiffBase = backend != 1;
        settings.execution.layout = cuda ? "aos" : backend == 1 ? "soa"
                                               : backend == 2   ? "aosoa32"
                                                                : "aos";
        C::DomainExecutionContext execution(settings.execution);
        const auto &lane = execution.ComputeStream();
        C::FiniteVolume plan(source, settings, C::EquationSystem::Resolve(settings.equation));
        const auto centers = source.IsCartesian() ? G::CompactCenters(plan) : X::Centers(plan);
        if (cuda)
            plan = plan.Placed(X::TestDevice(), lane.Context());
        const I owned = plan.Metrics().NumCell(), width = acm ? 4 : 5;
        if (source.IsCartesian())
        {
            const auto &numbering = plan.PreparedGeometry().CartesianNumbering();
            REQUIRE(I(active.size()) == numbering.Leaves().NumOwned());
            I expected = 0;
            for (I leaf = 0; leaf < I(active.size()); ++leaf)
            {
                const auto cell = numbering.LeafToCell(leaf);
                if (active[size_t(leaf)])
                {
                    CHECK(cell == expected);
                    ++expected;
                }
                else
                    CHECK(cell == DNDS::UnInitIndex);
            }
            REQUIRE(owned == expected);
        }
        else
            REQUIRE(I(active.size()) == owned);
        auto state = X::Field(plan, backend), residual = C::EquationDofOperations::NewVector(state);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state);
        if (plan.PolynomialReconstruction())
        {
            auto initial = C::EquationDofOperations::NewVector(plan.ReconstructionGuess(*reconstruction));
            X::Upload(initial.CoupledField().Owned(), Matrix::Zero(owned, initial.ComponentNumber()), lane.Context());
            plan.RestoreReconstructionGuess(*reconstruction, initial, {}, lane);
        }
        C::AuxiliaryRequest request;
        request.meanThermodynamics = true;
        auto auxiliary = plan.BuildAuxiliaryValues(request);
        std::vector<Matrix> result;
        for (int pass = 0; pass < 2; ++pass)
        {
            INFO("periodic Execute dim=", dim, ", ACM=", acm, ", backend=", backend, ", pass=", pass,
                 ", reconstruction=", settings.numerics.reconstruction, ", gradient=", settings.numerics.gradient);
            Matrix values(owned, width);
            for (I row = 0; row < owned; ++row)
                values.row(row) = Sample(root, centers[size_t(row)], acm, pass, constant).transpose();
            X::Upload(state.CoupledField().Owned(), values, lane.Context());
            X::Upload(state.CoupledField().Ghost(), Matrix::Constant(state.CoupledField().Ghost().RowCount(), width, X::Poison), lane.Context());
            X::Upload(residual.CoupledField().Owned(), Matrix::Constant(owned, width, X::Sentinel), lane.Context());
            plan.Execute(state, *reconstruction, *workspace, execution,
                         C::FiniteVolumeEvaluation::Spatial(residual, .13 * pass, std::ref(auxiliary)));
            execution.Engine().Synchronize();
            result.push_back(X::Read(residual.CoupledField().Owned()));
            const auto retained = X::Read(state.CoupledField().Owned());
            for (I row = 0; row < owned; ++row)
                for (I col = 0; col < width; ++col)
                {
                    CHECK(std::isfinite(result.back()(row, col)));
                    CHECK(std::memcmp(&retained(row, col), &values(row, col), sizeof(double)) == 0);
                }
        }
        return result;
    }

    template <int dim>
    Matrix P0Oracle(const P::Fixture<dim> &fixture, bool acm, int pass, bool constant,
                    int holeSide = -1)
    {
        const auto &tree = fixture.space.Mesh().Topology();
        const auto &root = fixture.space.Mesh().Root();
        const auto inactive = [&](const auto &key)
        {
            const double lo = std::ldexp(double(key.anchor[0]), -int(P::Height));
            const double hi = lo + std::ldexp(1., -int(key.level));
            return holeSide == 0 ? hi <= .25 : holeSide == 1 && lo >= .75;
        };
        Matrix result = Matrix::Zero(tree.OwnedCount(), acm ? 4 : 5);
        for (I row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            if (inactive(key))
                continue;
            const auto left = Sample(root, P::Center(root, key), acm, pass, constant);
            // The oracle enumerates integer-box contacts, including images
            // and separate self occurrences. No production face or FV table
            // supplies its neighbors, normals or integration areas.
            for (const auto &face : P::Contacts(key, fixture.keys, fixture.space.Mesh().Periodic()))
            {
                const Point normal = (face.side % 2 ? 1. : -1.) * P::Axes(root).col(face.side / 2);
                auto right = Sample(root, P::Center(root, face.other), acm, pass, constant);
                if (inactive(face.other))
                {
                    right = left;
                    const int first = acm ? 0 : 1;
                    right.template segment<3>(first) -= 2 * left.template segment<3>(first).dot(normal) * normal;
                }
                result.row(row) -= face.Area(root) * X::Flux(left, right, normal, acm).transpose();
            }
        }
        return result;
    }

    void Compare(const std::vector<Matrix> &a, const std::vector<Matrix> &b, double tolerance = 3e-10)
    {
        REQUIRE(a.size() == b.size());
        for (size_t pass = 0; pass < a.size(); ++pass)
            X::Check(a[pass], b[pass], tolerance);
    }

    template <int dim>
    void PairedPeriodic()
    {
        for (auto order : {P::D::SfcOrdering::Morton, P::D::SfcOrdering::Hilbert})
        {
            const bool rotated = order == P::D::SfcOrdering::Morton;
            P::Fixture<dim> fixture(order, 2, false, rotated);
            const auto mask = T::CartesianSolidMask<dim>::Prepare(fixture.space, {});
            const C::PreparedDomainGeometry cartesian(fixture.space, mask), stored(P::Unstructured(fixture));
            const auto &root = fixture.space.Mesh().Root();
            const std::vector<uint8_t> active(size_t(fixture.space.Cells().NumOwned()), 1);
            for (bool acm : {false, true})
                for (int method = 0; method < 5; ++method)
                    for (bool constant : {true, false})
                    {
                        // Modal WBAP is coordinate-wise. Its cross-mesh
                        // comparison uses identical axes, while unfiltered P2
                        // retains the independently rotated torus witness.
                        if (method == 4 && rotated)
                            continue;
                        const auto settings = Settings(dim, acm, method);
                        const auto cpu = Execute(cartesian, root, settings, active, acm, constant, 0);
                        const auto reference = Execute(stored, root, settings, active, acm, constant, 0);
                        Compare(cpu, reference, method >= 3 ? 4e-7 : 3e-10);
                        for (int pass = 0; pass < 2; ++pass)
                        {
                            if (method == 0)
                                X::Check(cpu[size_t(pass)], P0Oracle(fixture, acm, pass, constant));
                            if (constant)
                                X::Check(cpu[size_t(pass)], Matrix::Zero(cpu[size_t(pass)].rows(), acm ? 4 : 5));
                            auto sum = cpu[size_t(pass)].colwise().sum().eval();
                            MPI_Allreduce(MPI_IN_PLACE, sum.data(), int(sum.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                            X::Check(sum, Matrix::Zero(1, acm ? 4 : 5), 3e-10);
                        }
                        Compare(Execute(cartesian, root, settings, active, acm, constant, 1), cpu, method >= 3 ? 5e-9 : 3e-10);
                        if (X::TestDevice() != R::Device::Host())
                        {
                            Compare(Execute(cartesian, root, settings, active, acm, constant, 2), cpu, method >= 3 ? 2e-7 : 8e-10);
                            Compare(Execute(stored, root, settings, active, acm, constant, 2), reference, method >= 3 ? 2e-7 : 8e-10);
                        }
                    }
        }
    }

    template <int dim>
    void SmallAndAdaptive()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            // Level zero has self faces and empty ranks, level one repeats
            // the same neighbor on opposite sides; variant two splits seams.
            P::Fixture<dim> fixture(P::D::SfcOrdering::Hilbert, variant == 2 ? 1 : unsigned(variant), variant == 2, true);
            const auto mask = T::CartesianSolidMask<dim>::Prepare(fixture.space, {});
            const C::PreparedDomainGeometry source(fixture.space, mask);
            const std::vector<uint8_t> active(size_t(fixture.space.Cells().NumOwned()), 1);
            for (bool acm : {false, true})
                for (bool constant : {false, true})
                {
                    const auto settings = Settings(dim, acm, 0);
                    const auto cpu = Execute(source, fixture.space.Mesh().Root(), settings, active, acm, constant, 0);
                    for (int pass = 0; pass < 2; ++pass)
                        X::Check(cpu[size_t(pass)], P0Oracle(fixture, acm, pass, constant));
                    Compare(Execute(source, fixture.space.Mesh().Root(), settings, active, acm, constant, 1), cpu);
                    if (X::TestDevice() != R::Device::Host())
                        Compare(Execute(source, fixture.space.Mesh().Root(), settings, active, acm, constant, 2), cpu, 8e-10);
                }
        }
    }

    template <int dim>
    void SeamHoles()
    {
        for (int holeSide = 0; holeSide < 2; ++holeSide)
        {
            P::Fixture<dim> fixture(P::D::SfcOrdering::Morton, 2);
            const auto &root = fixture.space.Mesh().Root();
            Point lo = Point::Zero(), hi = Point::Zero();
            for (int axis = 0; axis < dim; ++axis)
            {
                lo[axis] = root.origin[size_t(axis)] - 2 * root.side;
                hi[axis] = root.origin[size_t(axis)] + 3 * root.side;
            }
            if (holeSide == 0)
                hi[0] = root.origin[0] + .3 * root.side;
            else
                lo[0] = root.origin[0] + .7 * root.side;
            DNDS::Geom::AnalyticFrame frame;
            frame.origin = .5 * (lo + hi);
            auto body = T::SolidBodyCertificate::Analytic(37, 21, DNDS::Geom::AnalyticRegion::Box(dim, .5 * (hi - lo), frame));
            body.faceZoneDefinition = "periodic-test-body-frame:lower=21:upper=22";
            body.faceZone = [cut = root.origin[0] + .5 * root.side](I id, const auto &bounds, const auto &point)
            {
                CHECK(id == 37);
                CHECK(point.InBox(bounds));
                return int32_t(point.Approximate().value[0] < cut ? 21 : 22);
            };
            const auto mask = T::CartesianSolidMask<dim>::Prepare(fixture.space, {body});
            const C::PreparedDomainGeometry source(fixture.space, mask);
            const auto &tree = fixture.space.Mesh().Topology();
            std::vector<uint8_t> active(size_t(tree.OwnedCount()), 1);
            for (I row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                const double low = std::ldexp(double(key.anchor[0]), -int(P::Height));
                active[size_t(row)] = !(holeSide == 0 ? low < .25 : low >= .75);
            }
            for (bool acm : {false, true})
            {
                auto settings = Settings(dim, acm, 0, true);
                // Strict validation accepts only the one material body zone.
                settings.boundaries.erase(std::to_string(holeSide == 0 ? 22 : 21));
                const C::FiniteVolume plan(source, settings, C::EquationSystem::Resolve(settings.equation));
                I seam = 0;
                for (const auto &sample : plan.BoundaryFaces())
                {
                    const Point point{sample.point[0], sample.point[1], sample.point[2]};
                    const Point normal{sample.normal[0], sample.normal[1], sample.normal[2]};
                    const Point q = Logical(root, point);
                    CHECK(sample.zone == (holeSide == 0 ? 21 : 22));
                    CHECK(active[size_t(plan.PreparedGeometry().CartesianNumbering().CellToLeaf(sample.cell))]);
                    if (std::abs(q[0] - (holeSide == 0 ? 1. : 0.)) < 1e-12)
                    {
                        ++seam;
                        CHECK((normal - (holeSide == 0 ? 1. : -1.) * Point::UnitX()).norm() < 1e-12);
                    }
                    else
                    {
                        CHECK(q[0] == doctest::Approx(holeSide == 0 ? .25 : .75));
                        CHECK((normal - (holeSide == 0 ? -1. : 1.) * Point::UnitX()).norm() < 1e-12);
                    }
                }
                CHECK(P::Global(seam) == (I(1) << (2 * (dim - 1))));
                const auto cpu = Execute(source, root, settings, active, acm, false, 0);
                for (int pass = 0; pass < 2; ++pass)
                {
                    const auto full = P0Oracle(fixture, acm, pass, false, holeSide);
                    Matrix expected(cpu[size_t(pass)].rows(), full.cols());
                    I cell = 0;
                    for (I leaf = 0; leaf < I(active.size()); ++leaf)
                        if (active[size_t(leaf)])
                            expected.row(cell++) = full.row(leaf);
                    REQUIRE(cell == expected.rows());
                    X::Check(cpu[size_t(pass)], expected);
                }
                Compare(Execute(source, root, settings, active, acm, false, 1), cpu);
                if (X::TestDevice() != R::Device::Host())
                    Compare(Execute(source, root, settings, active, acm, false, 2), cpu, 8e-10);
            }
        }
    }
}

TEST_CASE("Cartesian periodic public Execute pairs constant and smooth ACM and gas with genuine unstructured tori")
{
    PairedPeriodic<2>();
    PairedPeriodic<3>();
}

TEST_CASE("Cartesian periodic public Execute preserves distinct self and repeated face occurrences and adaptive seams")
{
    SmallAndAdaptive<2>();
    SmallAndAdaptive<3>();
}

TEST_CASE("Cartesian periodic seam holes use compact means and sample BCs in the active material frame")
{
    SeamHoles<2>();
    SeamHoles<3>();
}
