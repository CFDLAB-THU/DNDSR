#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include "CartesianSplitPatchFixture.hpp"
#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include <Eigen/Eigenvalues>
#include <map>

namespace
{
    namespace P = CartesianPolynomialTest;
    namespace F = P::F;
    namespace R = P::R;
    using I = DNDS::index;

    template <int dim>
    R::Array<double> BankRule(int order)
    {
        // Production quadrature is only the bank input. The oracle separately
        // supplies explicit Gauss nodes and weights in physical coordinates.
        const DNDS::Geom::Elem::Quadrature rule(
            DNDS::Geom::Elem::Element{dim == 2 ? DNDS::Geom::Elem::Line2 : DNDS::Geom::Elem::Quad4}, order);
        R::Array<double> result(R::RowLayout::Dense(rule.GetNumPoints(), 4));
        {
            auto write = result.Write();
            for (int q = 0; q < rule.GetNumPoints(); ++q)
            {
                const auto [point, weight] = rule.GetQuadraturePointInfo(q);
                for (int axis = 0; axis < 3; ++axis)
                    write.View()(q, axis) = point[axis];
                write.View()(q, 3) = weight;
            }
        }
        return result;
    }

    template <class Actual, class Expected>
    void Near(const Actual &actual, const Expected &expected, double tolerance = 3e-10)
    {
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        CHECK(actual.allFinite());
        CHECK(expected.allFinite());
        CHECK((actual - expected).norm() <= tolerance * std::max(1., expected.norm()));
    }

    template <int dim>
    void CheckBank(const P::T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings)
    {
        const auto geometricRead = space.Mesh().AcquireRead();
        const auto mesh = geometricRead.View();
        const auto rule = BankRule<dim>(settings.intOrder);
        const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(mesh, settings, rule);
        const auto retained = bank.AcquireRead();
        const auto view = retained.View();
        const auto reference = P::Operators(space, settings);
        const int modes = int(P::Orders(dim, settings.maxOrder).size()) - 1;
        REQUIRE(view.modes == modes);
        REQUIRE(view.degree == settings.maxOrder);
        REQUIRE(reference.size() == size_t(mesh.ownedCells));
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            CAPTURE(cell);
            const auto selected = view.Select(mesh, cell);
            const auto &expected = reference[size_t(cell)];
            Eigen::MatrixXd matrix(modes, modes), inverse(modes, modes), coupling(modes, modes);
            Eigen::VectorXd mean(modes);
            for (int i = 0; i < modes; ++i)
                for (int j = 0; j < modes; ++j)
                {
                    matrix(i, j) = view.Matrix(selected, i, j);
                    inverse(i, j) = view.Inverse(selected, i, j);
                }
            Near(matrix, expected.matrix);
            Near(inverse, expected.inverse);
            CHECK(view.Rank(selected) == expected.rank);
            for (const auto &face : expected.faces)
            {
                CAPTURE(face.face);
                const auto ordinal = view.RawFaceOrdinal(selected, mesh, cell, face.face);
                for (int i = 0; i < modes; ++i)
                {
                    mean[i] = view.Mean(selected, ordinal, i);
                    for (int j = 0; j < modes; ++j)
                        coupling(i, j) = view.Coupling(selected, ordinal, i, j);
                }
                Near(coupling, face.coupling);
                Near(mean, face.mean);
            }
        }
    }

    template <int dim>
    void CheckSampling(const P::T::C::CartesianCellSpace<dim> &space,
                       const F::VariationalReconstructionPlan &plan, const P::Polynomial &polynomial,
                       F::FVField &means, F::FVField &coefficients)
    {
        plan.BindHalo(coefficients).Begin().Wait();
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const auto axes = P::V::Axes(space.Mesh().Root());
        // Two distinct interior points per local cell exercise higher powers
        // and mixed physical derivatives, including face-neighbor ghost rows.
        const I queries = 2 * mesh.localCells;
        R::Array<I> ids(R::RowLayout::Dense(queries, 1));
        R::Array<double> points(R::RowLayout::Dense(queries, 3));
        R::Array<double> values(R::RowLayout::Dense(queries, P::Components));
        {
            auto id = ids.Write();
            auto point = points.Write();
            for (I row = 0; row < queries; ++row)
            {
                const I cell = row / 2;
                id.View()(row, 0) = cell;
                auto coordinate = P::V::Center(mesh, cell);
                for (int axis = 0; axis < dim; ++axis)
                    coordinate.template head<dim>() += axes.col(axis) *
                                                       ((row % 2 ? -.11 : .13) * (axis + 1) * mesh.CellSide(cell));
                for (int axis = 0; axis < 3; ++axis)
                    point.View()(row, axis) = coordinate[axis];
            }
        }
        const auto coordinates = points.Read();
        for (int derivative = 0; derivative <= polynomial.Modes(); ++derivative)
        {
            CAPTURE(derivative);
            plan.EvaluateDerivative(means, coefficients, ids, points, values, derivative);
            const auto result = values.Read();
            for (I row = 0; row < queries; ++row)
            {
                P::G::tPoint point;
                for (int axis = 0; axis < 3; ++axis)
                    point[axis] = coordinates.View()(row, axis);
                for (int component = 0; component < P::Components; ++component)
                    CHECK(result.View()(row, component) ==
                          doctest::Approx(polynomial.Evaluate(point, component, derivative)).epsilon(5e-9).scale(1));
            }
        }
    }

    template <int dim>
    void CheckPlan(const P::T::C::CartesianCellSpace<dim> &space, int degree, int integrationOrder)
    {
        const auto settings = P::Settings(degree, integrationOrder);
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto polynomial = P::MakePolynomial(space, degree);
        REQUIRE(plan.NRecDOF() == polynomial.Modes());
        auto means = metrics.BuildField(P::Components), coefficients = plan.BuildCoefficients(P::Components);
        auto boundary = plan.BuildBoundaryValues(P::Components);
        auto work = plan.BuildWorkspace(P::Components);
        CheckBank(space, settings);
        P::Fill(space, plan, polynomial, means, coefficients, boundary, true);
        const auto expected = P::Sweep(space, settings, polynomial, means, coefficients);
        plan.DoReconstructionIter(means, coefficients, work, boundary);
        P::CheckField(coefficients, expected);

        // The same variable-width operator must serve the established split
        // execution path while the halo owns ghost-array writers.
        P::Fill(space, plan, polynomial, means, coefficients, boundary, true);
        {
            auto meanBinding = metrics.BindHalo(means), recBinding = plan.BindHalo(coefficients);
            auto meanTransfer = meanBinding.Begin(), recTransfer = recBinding.Begin();
            plan.DoReconstructionIterTo(means, coefficients, work, boundary, F::ReconstructionRegion::Core);
            meanTransfer.Wait();
            recTransfer.Wait();
        }
        plan.DoReconstructionIterTo(means, coefficients, work, boundary, F::ReconstructionRegion::HaloDependent);
        plan.CommitReconstruction(coefficients, work);
        P::CheckField(coefficients, expected);

        // Lower quadrature can make the discrete functional rank deficient.
        // Its filtered sweep is tested above; null modes need not be fixed.
        if (settings.intOrder < 2 * degree)
            return;
        P::Fill(space, plan, polynomial, means, coefficients, boundary, false);
        const auto original = coefficients.Owned().Clone();
        plan.DoReconstructionIter(means, coefficients, work, boundary);
        {
            const auto want = original.Read(), actual = coefficients.Owned().Read();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (int column = 0; column < polynomial.Modes() * P::Components; ++column)
                    CHECK(actual.View()(cell, column) == doctest::Approx(want.View()(cell, column)).epsilon(3e-10).scale(1));
        }
        CheckSampling(space, plan, polynomial, means, coefficients);
    }

    template <int dim>
    void CheckPlan(int degree, P::T::D::SfcOrdering ordering, bool adaptive, bool rotated,
                   int integrationOrder = -1, unsigned level = 1)
    {
        INFO("dimension=", dim, ", degree=", degree, ", ordering=", int(ordering),
             ", adaptive=", adaptive, ", rotated=", rotated, ", rule=", integrationOrder, ", level=", level);
        CheckPlan(P::T::Space<dim>(ordering, adaptive, rotated, level), degree, integrationOrder);
    }

    template <int dim>
    void CheckLevelCutoffAndStorage(int degree)
    {
        INFO("dimension=", dim, ", degree=", degree);
        std::map<std::string, uint64_t> coarseBytes;
        double absoluteCutoff = 0;
        int coarseRank = 0;
        for (unsigned level : {2u, 3u})
        {
            const auto space = P::T::Space<dim>(P::T::D::SfcOrdering::Morton, false, false, level, MPI_COMM_SELF);
            const auto read = space.Mesh().AcquireRead();
            const auto mesh = read.View();
            I interior = DNDS::UnInitIndex;
            for (I cell = 0; cell < mesh.ownedCells && interior == DNDS::UnInitIndex; ++cell)
            {
                bool inside = true;
                for (const I face : mesh.CellFaces(cell))
                    inside = inside && mesh.OtherCell(cell, face) != DNDS::UnInitIndex;
                if (inside)
                    interior = cell;
            }
            REQUIRE(interior != DNDS::UnInitIndex);
            auto settings = P::Settings(degree);
            settings.svdTolerance = 0;
            if (level == 2)
            {
                const auto operators = P::Operators(space, settings);
                const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(operators[size_t(interior)].matrix);
                REQUIRE(spectrum.info() == Eigen::Success);
                absoluteCutoff = .75 * spectrum.eigenvalues().maxCoeff();
                REQUIRE(std::isfinite(absoluteCutoff));
                REQUIRE(absoluteCutoff > 0);
            }
            settings.svdAbsoluteTolerance = absoluteCutoff;
            const auto operators = P::Operators(space, settings);
            const auto rule = BankRule<dim>(settings.intOrder);
            const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(mesh, settings, rule);
            const auto retained = bank.AcquireRead();
            const auto view = retained.View();
            const auto selected = view.Select(mesh, interior);
            const auto &expected = operators[size_t(interior)];
            CHECK(view.Rank(selected) == expected.rank);
            Eigen::MatrixXd inverse(view.modes, view.modes);
            for (int i = 0; i < view.modes; ++i)
                for (int j = 0; j < view.modes; ++j)
                    inverse(i, j) = view.Inverse(selected, i, j);
            Near(inverse, expected.inverse);
            if (level == 2)
            {
                coarseRank = view.Rank(selected);
                CHECK(coarseRank > 0);
                CHECK(coarseRank < view.modes);
            }
            else
            {
                CHECK(view.Rank(selected) == 0);
                CHECK(view.Rank(selected) < coarseRank);
            }
            std::map<std::string, uint64_t> bytes;
            for (const auto &table : bank.StorageReport().tables)
            {
                REQUIRE(table.allocated);
                bytes.emplace(table.name, table.payloadBytes);
            }
            REQUIRE(bytes.size() == 7);
            CHECK(bytes.at("Cartesian/rootBasis") == sizeof(F::Math::CartesianTaylorBasisParameters));
            CHECK(bytes.at("Cartesian/referenceFaceBasis") ==
                  uint64_t(view.FaceTemplates) * rule.RowCount() * view.modes * (view.modes + 1) * sizeof(double));
            if (level == 2)
                coarseBytes = bytes;
            else
                CHECK(bytes == coarseBytes);
        }
    }

    template <int dim>
    void CheckBoundaryPenalty(int degree, bool adaptive)
    {
        INFO("dimension=", dim, ", degree=", degree, ", adaptive=", adaptive);
        const auto space = P::T::Space<dim>(P::T::D::SfcOrdering::Hilbert, adaptive, true, 0);
        auto settings = P::Settings(degree);
        settings.bcWeight = 1.3;
        settings.boundaryDerivativeWeights = {.7, .4, .2, .1};
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto polynomial = P::MakePolynomial(space, degree);
        auto means = metrics.BuildField(P::Components), coefficients = plan.BuildCoefficients(P::Components);
        auto boundary = plan.BuildBoundaryValues(P::Components);
        auto work = plan.BuildWorkspace(P::Components);
        CheckBank(space, settings);
        P::Fill(space, plan, polynomial, means, coefficients, boundary, true);
        const auto expected = P::Sweep(space, settings, polynomial, means, coefficients);
        auto valueOnly = settings;
        valueOnly.boundaryDerivativeWeights = {.7, 0, 0, 0};
        const auto noDerivativePenalty = P::Sweep(space, valueOnly, polynomial, means, coefficients);
        const double localDifference = (expected - noDerivativePenalty).norm();
        double globalDifference = 0;
        MPI_Allreduce(&localDifference, &globalDifference, 1, MPI_DOUBLE, MPI_MAX, metrics.Communicator());
        CHECK(globalDifference > 1e-7);
        plan.DoReconstructionIter(means, coefficients, work, boundary);
        P::CheckField(coefficients, expected);

        P::Fill(space, plan, polynomial, means, coefficients, boundary, true);
        {
            auto meanBinding = metrics.BindHalo(means), recBinding = plan.BindHalo(coefficients);
            auto meanTransfer = meanBinding.Begin(), recTransfer = recBinding.Begin();
            plan.DoReconstructionIterTo(means, coefficients, work, boundary, F::ReconstructionRegion::Core);
            meanTransfer.Wait();
            recTransfer.Wait();
        }
        plan.DoReconstructionIterTo(means, coefficients, work, boundary, F::ReconstructionRegion::HaloDependent);
        plan.CommitReconstruction(coefficients, work);
        P::CheckField(coefficients, expected);
        // Boundary derivative targets are homogeneous. A nonconstant
        // manufactured polynomial is not required to be a fixed point here.
    }

    template <int dim>
    void CheckRelativeCutoff(int degree)
    {
        INFO("dimension=", dim, ", degree=", degree);
        double relativeCutoff = 0;
        int expectedRank = 0;
        for (unsigned level : {2u, 3u})
        {
            CAPTURE(level);
            const auto space = P::T::Space<dim>(P::T::D::SfcOrdering::Hilbert, false, true, level, MPI_COMM_SELF);
            const auto geometricRead = space.Mesh().AcquireRead();
            const auto mesh = geometricRead.View();
            I interior = DNDS::UnInitIndex;
            for (I cell = 0; cell < mesh.ownedCells && interior == DNDS::UnInitIndex; ++cell)
            {
                bool inside = true;
                for (const I face : mesh.CellFaces(cell))
                    inside = inside && mesh.OtherCell(cell, face) != DNDS::UnInitIndex;
                if (inside)
                    interior = cell;
            }
            REQUIRE(interior != DNDS::UnInitIndex);
            auto settings = P::Settings(degree);
            settings.svdAbsoluteTolerance = 0;
            const auto unfiltered = P::Operators(space, settings);
            const auto &matrix = unfiltered[size_t(interior)].matrix;
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(matrix);
            REQUIRE(spectrum.info() == Eigen::Success);
            const auto eigenvalues = spectrum.eigenvalues();
            const int modes = int(eigenvalues.size());
            REQUIRE(eigenvalues.minCoeff() > 0);
            if (level == 2)
            {
                // Choose a separated interior gap, not threshold equality or
                // a nearly repeated eigenvalue. Scaling h cannot change rank.
                Eigen::Index gap = 0;
                const double separation = (eigenvalues.tail(modes - 1) - eigenvalues.head(modes - 1)).maxCoeff(&gap);
                REQUIRE(separation > 1e-6 * eigenvalues.maxCoeff());
                relativeCutoff = .5 * (eigenvalues[gap] + eigenvalues[gap + 1]) / eigenvalues.maxCoeff();
                expectedRank = modes - int(gap) - 1;
                REQUIRE(expectedRank > 0);
                REQUIRE(expectedRank < modes);
            }
            settings.svdTolerance = relativeCutoff;
            const auto filtered = P::Operators(space, settings);
            const auto rule = BankRule<dim>(settings.intOrder);
            const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(mesh, settings, rule);
            const auto retained = bank.AcquireRead();
            const auto view = retained.View();
            const auto selected = view.Select(mesh, interior);
            REQUIRE(view.modes == modes);
            CHECK(filtered[size_t(interior)].rank == expectedRank);
            CHECK(view.Rank(selected) == expectedRank);
            Eigen::MatrixXd inverse(modes, modes);
            for (int i = 0; i < modes; ++i)
                for (int j = 0; j < modes; ++j)
                    inverse(i, j) = view.Inverse(selected, i, j);
            Near(inverse, filtered[size_t(interior)].inverse);
            const Eigen::MatrixXd projector = inverse * matrix;
            CHECK((projector * spectrum.eigenvectors().col(0)).norm() < 3e-10);
            CHECK((projector * spectrum.eigenvectors().col(modes - 1) - spectrum.eigenvectors().col(modes - 1)).norm() < 3e-10);
        }
    }
}

TEST_CASE("Cartesian P2 P3 shared operators match independent physical assembly and polynomial derivatives")
{
    for (int degree : {2, 3})
        for (auto ordering : {P::T::D::SfcOrdering::Morton, P::T::D::SfcOrdering::Hilbert})
            for (bool adaptive : {false, true})
                for (bool rotated : {false, true})
                {
                    CheckPlan<2>(degree, ordering, adaptive, rotated);
                    CheckPlan<3>(degree, ordering, adaptive, rotated);
                }
}

TEST_CASE("Cartesian cubic sweeps include all 24 patches of a fully split cell")
{
    CheckPlan(P::T::FullySplitSpace(), 3, 6);
}

TEST_CASE("Cartesian higher-degree underintegrated operators retain the declared discrete functional")
{
    for (int degree : {2, 3})
    {
        CheckPlan<2>(degree, P::T::D::SfcOrdering::Hilbert, true, true, 3);
        CheckPlan<3>(degree, P::T::D::SfcOrdering::Morton, true, true, 3);
    }
    CheckPlan<2>(3, P::T::D::SfcOrdering::Morton, true, false, 5);
    CheckPlan<3>(3, P::T::D::SfcOrdering::Hilbert, true, true, 5);
    // Eight boundary samples cannot determine all nine 2D cubic modes.
    // The baseline filtered SVD, rather than a full-rank assumption, applies.
    CheckPlan<2>(3, P::T::D::SfcOrdering::Morton, false, false, 3, 0);
}

TEST_CASE("Cartesian higher-degree reads and operators admit empty ranks")
{
    for (int degree : {2, 3})
    {
        CheckPlan<2>(degree, P::T::D::SfcOrdering::Morton, false, false, -1, 0);
        CheckPlan<3>(degree, P::T::D::SfcOrdering::Hilbert, false, true, -1, 0);
    }
}

TEST_CASE("Cartesian higher-degree physical absolute cutoffs change rank without per-cell bank growth")
{
    for (int degree : {2, 3})
    {
        CheckLevelCutoffAndStorage<2>(degree);
        CheckLevelCutoffAndStorage<3>(degree);
    }
}

TEST_CASE("Cartesian homogeneous boundary derivative penalties match the discrete operator")
{
    for (int degree : {2, 3})
        for (bool adaptive : {false, true})
        {
            CheckBoundaryPenalty<2>(degree, adaptive);
            CheckBoundaryPenalty<3>(degree, adaptive);
        }
}

TEST_CASE("Cartesian relative SVD filtering retains the same proper subspace across levels")
{
    for (int degree : {2, 3})
    {
        CheckRelativeCutoff<2>(degree);
        CheckRelativeCutoff<3>(degree);
    }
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
