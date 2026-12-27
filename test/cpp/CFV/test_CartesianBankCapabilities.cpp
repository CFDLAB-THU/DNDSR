#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "CFV/Detail/CartesianSweepStorage.hpp"
#include "CFV/Detail/ImmersedRows.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include <Eigen/Eigenvalues>
#include <limits>
#include <map>

namespace
{
    namespace P = CartesianPolynomialTest;
    namespace F = P::F;
    namespace T = P::T;
    namespace R = P::R;
    using I = DNDS::index;

    F::ReconstructionCapabilities Capabilities(unsigned mask)
    {
        F::ReconstructionCapabilities result;
        result.sweeps = mask & 1u;
        result.wbap = mask & 2u;
        result.linearSystem = mask & 4u;
        result.localPreconditioner = mask & 8u;
        result.inverseDiagnostics = mask & 16u;
        return result;
    }

    template <int dim>
    R::Array<double> BankRule(int order)
    {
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
    void Near(const Actual &actual, const Expected &expected, double tolerance = 3e-9)
    {
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        CHECK(actual.allFinite());
        CHECK((actual - expected).norm() <= tolerance * std::max(1., expected.norm()));
    }

    template <int dim>
    void CheckStorage(const F::Detail::CartesianReconstructionBank<dim> &bank, const F::ReconstructionCapabilities &capabilities, I points)
    {
        const auto read = bank.AcquireRead();
        const auto view = read.View();
        const bool inverse = capabilities.sweeps || capabilities.localPreconditioner;
        const bool spectrum = inverse || capabilities.inverseDiagnostics;
        const bool coupling = capabilities.sweeps || capabilities.linearSystem;
        CHECK(view.hasMatrix == capabilities.linearSystem);
        CHECK(view.hasInverse == inverse);
        CHECK(view.hasCoupling == coupling);
        CHECK(view.hasSecondary == capabilities.wbap);
        CHECK(view.hasDiagnostics == capabilities.inverseDiagnostics);
        CHECK(view.matrix.RowCount() == (capabilities.linearSystem ? bank.CanonicalCount() : 0));
        CHECK(view.coupling.RowCount() == (coupling ? bank.InteractionCount() : 0));
        CHECK(view.secondary.RowCount() == (capabilities.wbap ? bank.InteractionCount() : 0));
        CHECK(view.inverse.RowCount() == bank.SpectrumCount());
        CHECK(bank.InverseCount() == (inverse ? bank.SpectrumCount() : 0));
        CHECK(view.lookup.Width() == view.InverseColumn() + (spectrum ? view.height + 1 : 0));
        CHECK(view.inverse.Width() == (spectrum ? (inverse ? view.modes * view.modes : 0) +
                                                      (capabilities.inverseDiagnostics ? 4 : 0)
                                                : view.modes * view.modes));
        if (!coupling)
            CHECK(view.rule.RowCount() == 0);
        if (!spectrum)
            CHECK(bank.SpectrumCount() == 0);
        std::map<std::string, uint64_t> expected, actual;
        const auto bytes = [](const auto &array)
        {
            using Value = typename std::decay_t<decltype(array)>::value_type;
            return uint64_t(array.RowCount()) * array.Width() * sizeof(Value);
        };
        expected["Cartesian/rootBasis"] = sizeof(F::Math::CartesianTaylorBasisParameters);
        expected["Cartesian/referenceFaceBasis"] = bytes(view.faceBasis);
        CHECK(view.faceBasis.Width() == view.modes * (view.modes + 1));
        CHECK(view.faceBasis.RowCount() == view.FaceTemplates * points);
        if (capabilities.Mask())
            expected["Cartesian/rawLookup"] = bytes(view.lookup);
        if (capabilities.linearSystem)
            expected["Cartesian/canonicalA"] = bytes(view.matrix);
        if (spectrum)
            expected[inverse ? "Cartesian/levelInverse" : "Cartesian/levelSpectrum"] = bytes(view.inverse);
        if (coupling)
        {
            expected["Cartesian/faceCoupling"] = bytes(view.coupling);
            expected["Cartesian/referenceRule"] = bytes(view.rule);
        }
        if (capabilities.wbap)
            expected["Cartesian/faceSecondary"] = bytes(view.secondary);
        const auto report = bank.StorageReport();
        uint64_t total = 0;
        for (const auto &table : report.tables)
        {
            CHECK(table.allocated);
            CHECK(actual.emplace(table.name, table.payloadBytes).second);
            total += table.payloadBytes;
        }
        CHECK(actual == expected);
        CHECK(report.retainedPayloadBytes == total);
        if (!capabilities.Mask())
        {
            CHECK(bank.RawCount() == 0);
            CHECK(bank.CanonicalCount() == 0);
            CHECK(bank.InteractionCount() == 0);
            CHECK(report.retainedAllocationBytes >= total);
        }
    }

    DNDS::HardEigen::SVDInverseDiagnostics Spectrum(const Eigen::MatrixXd &matrix, const F::ReconstructionSettings &settings)
    {
        // The assembly oracle is independent of the bank. Its symmetric
        // eigenspectrum independently checks the production SVD diagnostics.
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);
        REQUIRE(solver.info() == Eigen::Success);
        const auto values = solver.eigenvalues();
        REQUIRE(values.minCoeff() > 0);
        const double largest = values.maxCoeff();
        Eigen::Index rank = 0;
        double retainedMinimum = largest;
        for (Eigen::Index row = 0; row < values.size(); ++row)
            if (values[row] > settings.svdAbsoluteTolerance &&
                (settings.svdTolerance == 0 || values[row] / largest > settings.svdTolerance))
            {
                ++rank;
                retainedMinimum = std::min(retainedMinimum, values[row]);
            }
        return {values.size(), rank, std::max(settings.svdTolerance, settings.svdAbsoluteTolerance / largest),
                largest / values.minCoeff(), rank ? largest / retainedMinimum : std::numeric_limits<double>::infinity()};
    }

    void CheckDiagnostics(const DNDS::HardEigen::SVDInverseDiagnostics &actual,
                          const DNDS::HardEigen::SVDInverseDiagnostics &expected)
    {
        CHECK(actual.modes == expected.modes);
        CHECK(actual.rank == expected.rank);
        CHECK(actual.relativeCutoff == doctest::Approx(expected.relativeCutoff).epsilon(2e-9).scale(1));
        CHECK(actual.rawCondition == doctest::Approx(expected.rawCondition).epsilon(2e-9).scale(1));
        if (std::isinf(expected.retainedCondition))
            CHECK(std::isinf(actual.retainedCondition));
        else
            CHECK(actual.retainedCondition == doctest::Approx(expected.retainedCondition).epsilon(2e-9).scale(1));
    }

    template <int dim>
    void CheckProfiles(int degree, bool adaptive)
    {
        INFO("dimension=", dim, ", degree=", degree, ", adaptive=", adaptive);
        const auto space = T::Space<dim>(T::D::SfcOrdering::Hilbert, adaptive, true);
        const auto geometry = space.Mesh().AcquireRead();
        const auto mesh = geometry.View();
        auto settings = P::Settings(degree);
        settings.svdTolerance = .001;
        settings.svdAbsoluteTolerance = .015;
        const auto rule = BankRule<dim>(settings.intOrder);
        const auto operators = P::Operators(space, settings);
        const auto full = F::Detail::CartesianReconstructionBank<dim>::Build(mesh, settings, rule, true);
        const auto fullRead = full.AcquireRead();
        const auto fullView = fullRead.View();
        std::vector<DNDS::HardEigen::SVDInverseDiagnostics> spectra;
        for (const auto &cell : operators)
            spectra.push_back(Spectrum(cell.matrix, settings));
        for (unsigned mask = 0; mask < 32; ++mask)
        {
            CAPTURE(mask);
            const auto capabilities = Capabilities(mask);
            const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(mesh, settings, rule, capabilities);
            bank.ValidateFor(mesh);
            CheckStorage(bank, capabilities, rule.RowCount());
            const auto read = bank.AcquireRead();
            const auto view = read.View();
            if (!mask)
                continue;
            for (I cell = 0; cell < mesh.ownedCells; ++cell)
            {
                CAPTURE(cell);
                const auto selected = view.Select(mesh, cell), complete = fullView.Select(mesh, cell);
                uint8_t ordinals[F::Detail::CartesianReconstructionBankView<dim>::Capacity];
                const auto topology = F::CartesianNumericalTopologyView<dim>::AllActiveGeometry(mesh);
                const auto decoded = view.Select(topology, cell, ordinals);
                CHECK(decoded.raw == selected.raw);
                const auto faces = topology.Faces(cell);
                for (DNDS::rowsize slot = 0; slot < faces.size(); ++slot)
                    CHECK(ordinals[slot] == view.RawFaceOrdinal(selected, topology, cell, faces[slot], slot));
                CHECK(selected.raw == complete.raw);
                CHECK(selected.canonical == complete.canonical);
                CHECK(selected.measure == complete.measure);
                if (!view.hasInverse && !view.hasDiagnostics)
                    CHECK(selected.inverse == -1);
                else
                    CHECK(selected.inverse >= 0);
                Eigen::MatrixXd values(view.modes, view.modes), reference(view.modes, view.modes);
                if (view.hasMatrix)
                {
                    for (int j = 0; j < view.modes; ++j)
                        for (int i = 0; i < view.modes; ++i)
                            values(i, j) = view.Matrix(selected, i, j);
                    Near(values, operators[size_t(cell)].matrix);
                }
                if (view.hasInverse)
                {
                    for (int j = 0; j < view.modes; ++j)
                        for (int i = 0; i < view.modes; ++i)
                            values(i, j) = view.Inverse(selected, i, j);
                    Near(values, operators[size_t(cell)].inverse);
                }
                if (view.hasDiagnostics)
                {
                    CheckDiagnostics(view.Diagnostics(selected), spectra[size_t(cell)]);
                    CHECK(view.Rank(selected) == operators[size_t(cell)].rank);
                }
                for (const auto &face : operators[size_t(cell)].faces)
                {
                    const auto ordinal = view.RawFaceOrdinal(selected, mesh, cell, face.face);
                    const auto fullOrdinal = fullView.RawFaceOrdinal(complete, mesh, cell, face.face);
                    if (view.hasCoupling)
                    {
                        Eigen::VectorXd mean(view.modes);
                        for (int i = 0; i < view.modes; ++i)
                        {
                            mean[i] = view.Mean(selected, ordinal, i);
                            for (int j = 0; j < view.modes; ++j)
                                values(i, j) = view.Coupling(selected, ordinal, i, j);
                        }
                        Near(values, face.coupling);
                        Near(mean, face.mean);
                        if (mesh.OtherCell(cell, face.face) == DNDS::UnInitIndex)
                            for (I q = 0; q < view.rule.RowCount(); ++q)
                                for (int mode = 0; mode < view.modes; ++mode)
                                    CHECK(view.Injection(selected, ordinal, q, mode) == fullView.Injection(complete, fullOrdinal, q, mode));
                    }
                    if (view.hasSecondary)
                    {
                        for (int j = 0; j < view.modes; ++j)
                            for (int i = 0; i < view.modes; ++i)
                            {
                                values(i, j) = view.Secondary(selected, ordinal, i, j);
                                reference(i, j) = fullView.Secondary(complete, fullOrdinal, i, j);
                            }
                        Near(values, reference, 0);
                    }
                }
            }
        }
    }

    template <int dim>
    void CheckLevelStorage()
    {
        for (unsigned mask : {0u, 1u, 2u, 4u, 8u, 16u, 31u})
        {
            CAPTURE(mask);
            std::map<std::string, uint64_t> previous;
            I previousCells = 0;
            for (unsigned level : {2u, 3u})
            {
                const auto space = T::Space<dim>(T::D::SfcOrdering::Morton, false, false, level, MPI_COMM_SELF);
                const auto geometry = space.Mesh().AcquireRead();
                const auto settings = P::Settings(3);
                const auto rule = BankRule<dim>(settings.intOrder);
                const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(geometry.View(), settings, rule, Capabilities(mask));
                CheckStorage(bank, Capabilities(mask), rule.RowCount());
                std::map<std::string, uint64_t> bytes;
                for (const auto &table : bank.StorageReport().tables)
                    bytes.emplace(table.name, table.payloadBytes);
                if (level == 3)
                {
                    CHECK(geometry.View().ownedCells == (I(1) << dim) * previousCells);
                    CHECK(bytes == previous);
                }
                previous = std::move(bytes);
                previousCells = geometry.View().ownedCells;
            }
        }
    }
}

TEST_CASE("Prepared Cartesian sweep routes agree with geometric selection in numerical face order")
{
    for (const auto ordering : {T::D::SfcOrdering::Hilbert, T::D::SfcOrdering::Morton})
        for (const int degree : {2, 3})
        {
            CAPTURE(degree);
            const auto space = T::Space<3>(ordering, true, true, 2);
            const auto settings = P::Settings(degree);
            F::FiniteVolumeMetricOptions options;
            options.integrationOrder = settings.intOrder;
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
            const auto read = metrics.AcquireRead();
            read.VisitTyped([&](const auto &metric)
                            {
                if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, F::CartesianFiniteVolumeView<3>>)
                {
                    const auto topology = metric.NumericalTopology();
                    const auto bank = F::Detail::CartesianReconstructionBank<3>::Build(topology, settings, BankRule<3>(settings.intOrder), Capabilities(1));
                    const auto bankRead = bank.AcquireRead();
                    const auto &view = bankRead.View();
                    const auto maps = F::Detail::CartesianSweepStorage::Build(view, topology, settings.storage, false);
                    const auto access = maps.AcquireRead();
                    const auto &routes = access.View().routes;
                    I interior = 0;
                    for (I cell = 0; cell < metrics.NumCell(); ++cell)
                    {
                        const auto selected = view.Select(topology, cell);
                        const auto faces = topology.Faces(cell);
                        if (!maps.Regular().enabled)
                        {
                            REQUIRE(routes.rows);
                            REQUIRE(routes.rows[cell] >= 0);
                            const auto &group = routes.groups[routes.rows[cell]];
                            CHECK(group.entry.raw == selected.raw);
                            CHECK(group.entry.level == selected.level);
                            CHECK(group.entry.canonical == selected.canonical);
                            CHECK(group.entry.inverse == selected.inverse);
                            CHECK(group.first == access.View().FaceRow(selected, 0));
                        }
                        bool ordinary = true;
                        for (DNDS::rowsize slot = 0; slot < faces.size(); ++slot)
                        {
                            const auto other = topology.Other(cell, faces[slot], slot);
                            ordinary = ordinary && other != DNDS::UnInitIndex && other != cell;
                            const I ordinal = maps.Regular().enabled ? maps.Regular().row[slot]
                                : routes.ordinals[metric.activeFaces.faces.offsets[cell] + slot];
                            CHECK(ordinal == view.RawFaceOrdinal(selected, topology, cell, faces[slot], slot));
                        }
                        if (!maps.Regular().enabled)
                            CHECK(routes.Interior(cell) == ordinary);
                        interior += ordinary;
                    }
                    if (!maps.Regular().enabled)
                        CHECK(routes.interiorCount == interior);
                    else
                        CHECK_FALSE(routes.rows);
                    // A sparse constraint must override the geometric class
                    // even if its owner's faces look entirely ordinary.
                    if (interior)
                    {
                        I owner = 0;
                        while (owner < metrics.NumCell() && routes.rows && !routes.Interior(owner))
                            ++owner;
                        REQUIRE(owner < metrics.NumCell());
                        F::Detail::ImmersedRows wall{R::Array<F::Detail::ImmersedRow>(R::RowLayout::Dense(1, 1)),
                                                     R::Array<DNDS::real>(R::RowLayout::Dense(0, 1))};
                        {
                            auto write = wall.rows.Write();
                            write.View()(0, 0).cell = owner;
                        }
                        const auto masked = F::Detail::CartesianSweepStorage::Build(view, topology, settings.storage, false, &wall);
                        const auto maskedRead = masked.AcquireRead();
                        const auto &maskedRoutes = maskedRead.View().routes;
                        REQUIRE_FALSE(masked.Regular().enabled);
                        REQUIRE(maskedRoutes.rows);
                        CHECK(maskedRoutes.rows[owner] == -2);
                        CHECK_FALSE(maskedRoutes.Interior(owner));
                        CHECK(maskedRoutes.interiorCount == interior - 1);
                    }
                } });
        }
}

TEST_CASE("Cartesian bank independently selects every operator-capability combination")
{
    CheckProfiles<2>(2, true);
    CheckProfiles<3>(3, true);
    // A single root retains boundary operators while leaving other ranks empty.
    CheckProfiles<2>(1, false);
    CheckProfiles<3>(1, false);
}

TEST_CASE("Cartesian raw-only preparation never forms an unrepresentable inverse")
{
    const auto space = T::Space<2>(T::D::SfcOrdering::Morton, false, false, 0, MPI_COMM_SELF);
    const auto geometry = space.Mesh().AcquireRead();
    auto settings = P::Settings(1);
    // Configuration weights are unsquared. The functional squares this value,
    // producing a positive subnormal matrix, rather than underflowing to zero.
    settings.bcWeight = 1e-155;
    settings.svdTolerance = settings.svdAbsoluteTolerance = 0;
    const auto rule = BankRule<2>(settings.intOrder);
    const auto raw = F::Detail::CartesianReconstructionBank<2>::Build(geometry.View(), settings, rule, Capabilities(4));
    const auto read = raw.AcquireRead();
    const auto selected = read.View().Select(geometry.View(), 0);
    CHECK(selected.inverse == -1);
    const double diagonal = read.View().Matrix(selected, 0, 0);
    const double expected = (8. / 3.) * geometry.View().root.side * (settings.bcWeight * settings.bcWeight);
    // Integral of xi_x^2 over a square's four sides is (8/3)*h. Its
    // reciprocal is outside FP64 even though every raw entry is finite.
    CHECK(std::isfinite(diagonal));
    REQUIRE(diagonal > 0);
    CHECK(diagonal / expected == doctest::Approx(1).epsilon(1e-12));
    CHECK(diagonal * std::numeric_limits<double>::max() < 1);
    CHECK_THROWS(F::Detail::CartesianReconstructionBank<2>::Build(geometry.View(), settings, rule, Capabilities(8)));
}

TEST_CASE("Cartesian capability-specific storage scales with classes and levels instead of cell count")
{
    CheckLevelStorage<2>();
    CheckLevelStorage<3>();
}

TEST_CASE("Cartesian raw-only bank validates physical scales without an SVD")
{
    const auto space = T::Space<3>(T::D::SfcOrdering::Morton, true, false, 0, MPI_COMM_SELF);
    const auto geometry = space.Mesh().AcquireRead();
    const auto settings = P::Settings(3);
    const auto rule = BankRule<3>(settings.intOrder);
    // Deliberately corrupt only the borrowed scale descriptor, preserving
    // actual local keys/levels. No mesh or shared publication is mutated.
    for (double side : {1e200, 1e-200})
    {
        auto mesh = geometry.View();
        mesh.root.side = side;
        CHECK_THROWS(F::Detail::CartesianReconstructionBank<3>::Build(mesh, settings, rule, Capabilities(4)));
    }
    auto mesh = geometry.View();
    mesh.root.side = 2.1 * std::sqrt(std::numeric_limits<double>::denorm_min());
    const double coarse = std::ldexp(mesh.root.side, -1), fine = std::ldexp(mesh.root.side, -2);
    REQUIRE(coarse * coarse > 0);
    REQUIRE(fine * fine == 0);
    CHECK_THROWS(F::Detail::CartesianReconstructionBank<3>::Build(mesh, settings, rule, Capabilities(4)));

    mesh.root.side = 1e154;
    auto strong = settings;
    strong.bcWeight = 1e10;
    REQUIRE(std::isfinite(std::ldexp(mesh.root.side, -1) * std::ldexp(mesh.root.side, -1)));
    CHECK_THROWS(F::Detail::CartesianReconstructionBank<3>::Build(mesh, strong, rule, Capabilities(4)));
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
