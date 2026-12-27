#include "CartesianReconstructionAMGFixture.hpp"
#include <Eigen/LU>

namespace
{
    namespace T = CartesianReconstructionAMGTest;
    namespace F = T::F;
    namespace R = T::R;
    using T::I;
    using T::Matrix;

    void Exercise(T::Problem &problem)
    {
        const auto op = F::ReconstructionAMGPlan::ExportCartesianOperator(problem.plan);
        T::CheckOperator(op, problem);
        const auto expected = T::Defect(problem, problem.coefficients);
        R::Array<double> defect(R::RowLayout::Dense(problem.metrics.NumCell(), expected.cols()));
        T::S::Upload(defect, T::HeldRows(problem));
        T::EvaluateCPU(problem, defect);
        T::CheckValues(defect, expected, 5e-8);

        // A second, public-API witness uses the ordinary unit-relaxation sweep.
        // Physical quadrature above remains the independent primary oracle.
        auto work = problem.plan.BuildWorkspace(T::Components);
        const auto held = T::HeldRows(problem);
        T::S::Upload(work.temporary.Owned(), held);
        problem.plan.DoReconstructionIterTo(problem.mean, problem.input, work, problem.boundary);
        const Matrix observed = T::Values(work.temporary.Owned());
        for (I cell = 0; cell < observed.rows(); ++cell)
            if (problem.geometry.active[size_t(cell)])
                CHECK((observed.row(cell) - problem.coefficients.row(cell) - expected.row(cell)).norm() <=
                      5e-8 * std::max(1., expected.row(cell).norm()));
        T::CheckHeld(problem.geometry, work.temporary.Owned(), held);
    }

    template <int dim>
    void Physical()
    {
        for (int degree = 1; degree <= 3; ++degree)
            for (const auto order : {T::P::D::SfcOrdering::Morton, T::P::D::SfcOrdering::Hilbert})
            {
                INFO("dimension=", dim, ", degree=", degree, ", ordering=", int(order));
                const bool rotated = order == T::P::D::SfcOrdering::Hilbert;
                auto problem = T::Solid<dim>(degree, degree == 2 ? T::W::Profile::Power : T::W::Profile::Manual,
                                             true, rotated, T::S::SolidCase::Low, order);
                if (!rotated)
                {
                    REQUIRE(problem.geometry.parentOneWalls > 0);
                    REQUIRE(problem.geometry.splitWalls > 0);
                }
                REQUIRE(std::count(problem.geometry.leafActive.begin(), problem.geometry.leafActive.end(), uint8_t(0)) > 0);
                CHECK(problem.metrics.NumCell() < problem.geometry.leafPhysical.owned);
                REQUIRE(std::count(problem.geometry.active.begin(), problem.geometry.active.end(), uint8_t(0)) == 0);
                REQUIRE(std::count(problem.geometry.active.begin(), problem.geometry.active.end(), uint8_t(1)) > 0);
                Exercise(problem);
                auto unionProblem = T::Solid<dim>(degree, degree == 2 ? T::W::Profile::Power : T::W::Profile::Manual,
                                                  true, rotated, T::S::SolidCase::Low, order, true, MPI_COMM_SELF, true);
                REQUIRE(std::count(unionProblem.geometry.active.begin(), unionProblem.geometry.active.end(), uint8_t(0)) > 0);
                REQUIRE(std::count(unionProblem.geometry.active.begin(), unionProblem.geometry.active.end(), uint8_t(1)) > 0);
                CHECK(unionProblem.metrics.NumCell() == unionProblem.geometry.leafPhysical.owned);
                Exercise(unionProblem);
            }
        auto allHole = T::Solid<dim>(3, T::W::Profile::Manual, false, false, T::S::SolidCase::All,
                                     T::P::D::SfcOrdering::Morton);
        REQUIRE(std::count(allHole.geometry.active.begin(), allHole.geometry.active.end(), uint8_t(1)) == 0);
        CHECK(allHole.metrics.NumCell() == 0);
        REQUIRE(allHole.plan.NumBoundaryQuadrature() == 0);
        Exercise(allHole);
        auto allHoleUnion = T::Solid<dim>(3, T::W::Profile::Manual, false, false, T::S::SolidCase::All,
                                          T::P::D::SfcOrdering::Morton, true, MPI_COMM_SELF, true);
        REQUIRE(allHoleUnion.metrics.NumCell() > 0);
        REQUIRE(std::count(allHoleUnion.geometry.active.begin(), allHoleUnion.geometry.active.end(), uint8_t(1)) == 0);
        Exercise(allHoleUnion);
    }

    template <int dim>
    void Wrapped()
    {
        for (int degree = 1; degree <= 3; ++degree)
            for (unsigned level : {0u, 1u})
            {
                INFO("dimension=", dim, ", degree=", degree, ", periodic level=", level);
                auto problem = T::Periodic<dim>(degree, level, false, true, false, T::P::D::SfcOrdering::Hilbert);
                Exercise(problem);
                if (!level)
                {
                    REQUIRE(problem.metrics.NumCell() == 1);
                    REQUIRE(problem.projected.rows.front().size() == 1);
                    REQUIRE(problem.raw.front().faces.empty());
                    CHECK(problem.projected.rhs.norm() == 0);
                }
                else
                {
                    bool repeated = false;
                    for (const auto &row : problem.raw)
                    {
                        std::set<I> donors;
                        for (const auto &face : row.faces)
                            repeated |= !donors.insert(problem.material[size_t(face.other)]).second;
                    }
                    REQUIRE(repeated);
                }
            }
        auto adaptive = T::Periodic<dim>(3, 1, true, false, false, T::P::D::SfcOrdering::Morton);
        Exercise(adaptive);
        auto filtered = T::Periodic<dim>(3, 0, false, true, true, T::P::D::SfcOrdering::Morton);
        REQUIRE(filtered.plan.GetInverseDiagnostics().discardedModes > 0);
        const auto &raw = filtered.raw.front();
        // The fixed point uses a literal identity, even on discarded modes;
        // D*Aeff would be a projector and is a different linear system.
        CHECK((raw.inverse * raw.matrix - Matrix::Identity(raw.matrix.rows(), raw.matrix.cols())).norm() > .1);
        Exercise(filtered);
    }

    template <int dim>
    void RealUnstructuredPair(unsigned level, int degree)
    {
        T::P::Fixture<dim> fixture(T::P::D::SfcOrdering::Hilbert, level, false, true, (1u << dim) - 1, MPI_COMM_SELF);
        const auto unstructured = T::P::Unstructured(fixture);
        const auto geometry = T::N::MakeGeometry(fixture);
        auto settings = T::N::Settings(degree);
        settings.jacobiRelax = 1;
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto tree = F::FiniteVolumePlan::ConstructMetrics(T::P::G::MeshFacade(fixture.space), options);
        const auto stored = F::FiniteVolumePlan::ConstructMetrics(unstructured, options);
        T::Problem problem(tree, settings, geometry.expanded, T::N::Operators(geometry, settings),
                           T::N::Means(geometry), T::N::Coefficients(geometry, degree), geometry.material);
        const auto baseline = F::VariationalReconstructionPlan::ConstructRecCoeff(stored, settings);
        const I modes = baseline.NRecDOF();
        auto mean = stored.BuildField(T::Components), input = baseline.BuildCoefficients(T::Components);
        Matrix coefficients = problem.coefficients.topRows(stored.NumCell());
        std::vector<Matrix> transforms;
        for (I cell = 0; cell < stored.NumCell(); ++cell)
        {
            REQUIRE((stored.GetCellCent(cell) - geometry.expanded.physical.centers[size_t(cell)]).norm() < 3e-12);
            REQUIRE(problem.plan.GetCellInverseDiagnostics(cell).rank == modes);
            REQUIRE(baseline.GetCellInverseDiagnostics(cell).rank == modes);
            transforms.push_back(T::W::RootToWorldModes(dim, degree, T::P::Axes(fixture.space.Mesh().Root()),
                                                        std::ldexp(.5 * fixture.space.Mesh().Root().side, -int(level)), stored.GetCellScale(cell)));
            for (I c = 0; c < T::Components; ++c)
                coefficients.row(cell).segment(c * modes, modes) =
                    (coefficients.row(cell).segment(c * modes, modes) * transforms.back().transpose()).eval();
        }
        T::S::Upload(mean, problem.means.topRows(stored.NumCell()));
        T::S::Upload(input, coefficients);
        auto work = baseline.BuildWorkspace(T::Components);
        baseline.DoReconstructionIterTo(mean, input, work, baseline.BuildBoundaryValues(T::Components));
        const auto observed = T::Values(work.temporary.Owned());
        const auto expected = T::Defect(problem, problem.coefficients);
        for (I cell = 0; cell < stored.NumCell(); ++cell)
            for (I c = 0; c < T::Components; ++c)
            {
                const auto physical = ((observed.row(cell) - coefficients.row(cell)).segment(c * modes, modes) *
                                       transforms[size_t(cell)].inverse().transpose())
                                          .eval();
                CHECK((physical - expected.row(cell).segment(c * modes, modes)).norm() <= 5e-8 * std::max(1., physical.norm()));
            }
        T::CheckOperator(F::ReconstructionAMGPlan::ExportCartesianOperator(problem.plan), problem);
        CHECK_THROWS(F::ReconstructionAMGPlan::ExportCartesianOperator(baseline));
    }
}

TEST_CASE("Cartesian AMG host export and defect match independent physical quadrature with solid holes")
{
    Physical<2>();
    Physical<3>();
}

TEST_CASE("Cartesian AMG periodic projection folds self images once and accumulates repeated donors")
{
    Wrapped<2>();
    Wrapped<3>();
}

TEST_CASE("Cartesian AMG projected action pairs full-rank genuine Quad4 and Hex8 periodic meshes")
{
    for (int degree = 1; degree <= 3; ++degree)
        for (unsigned level : {0u, 1u})
        {
            RealUnstructuredPair<2>(level, degree);
            RealUnstructuredPair<3>(level, degree);
        }
}

TEST_CASE("Cartesian AMG export rejects unsupported publications and remains detached from owner lifetime")
{
    auto problem = T::Periodic<2>(2, 1, false, false, false, T::P::D::SfcOrdering::Morton);
    const auto sampling = F::VariationalReconstructionPlan::ConstructRecCoeff(problem.metrics, problem.settings,
                                                                              F::ReconstructionCapabilities{false, false, false, false, false});
    CHECK_THROWS(F::ReconstructionAMGPlan::ExportCartesianOperator(sampling));
    auto detached = [&]
    {
        auto source = T::Solid<2>(2, T::W::Profile::Power, true, true, T::S::SolidCase::Low, T::P::D::SfcOrdering::Hilbert);
        auto result = F::ReconstructionAMGPlan::ExportCartesianOperator(source.plan);
        T::CheckOperator(result, source);
        return result;
    }();
    const auto values = T::Values(detached.values);
    REQUIRE(values.rows() > 1);
    CHECK(values.allFinite());

    // The exporter deliberately rejects a distributed principal submatrix,
    // including empty ranks. A private communicator then remains usable.
    const DNDS::MPIInfo world(MPI_COMM_WORLD);
    T::P::Fixture<2> distributed(T::P::D::SfcOrdering::Morton, 0);
    F::FiniteVolumeMetricOptions options;
    options.integrationOrder = 6;
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(T::P::G::MeshFacade(distributed.space), options);
    const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, T::N::Settings(1));
    if (world.size > 1)
    {
        CHECK_THROWS(F::ReconstructionAMGPlan::ExportCartesianOperator(plan));
        int empty = metrics.NumCell() == 0;
        MPI_Allreduce(MPI_IN_PLACE, &empty, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        CHECK(empty == world.size - 1);
    }
    else
        CHECK_NOTHROW(F::ReconstructionAMGPlan::ExportCartesianOperator(plan));
    CHECK_NOTHROW(F::ReconstructionAMGPlan::ExportCartesianOperator(problem.plan));
}
