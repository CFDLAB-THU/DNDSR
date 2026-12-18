#include "doctest.h"
#include "CartesianFunctionalFixture.hpp"
#include <Eigen/Eigenvalues>
#include <set>

namespace
{
    namespace T = CartesianFunctionalTest;
    namespace S = T::S;
    namespace F = T::F;
    namespace C = T::C;
    namespace D = T::D;
    namespace R = T::R;
    using I = T::I;

    template <int dim>
    void Profiles()
    {
        const std::array<T::Profile, 8> profiles{T::Profile::Factorial, T::Profile::HQM, T::Profile::Alias, T::Profile::Test,
                                                 T::Profile::Manual, T::Profile::Power, T::Profile::PowerNoBias, T::Profile::PowerScaleFree};
        for (int degree = 1; degree <= 3; ++degree)
            for (size_t i = 0; i < profiles.size(); ++i)
            {
                const auto length = T::Functional::LengthScale(1 + (i + size_t(degree)) % 3);
                const auto ordering = i % 2 ? D::SfcOrdering::Hilbert : D::SfcOrdering::Morton;
                const bool adaptive = i % 2 != 0, solid = i % 3 != 1, rotated = i % 3 != 0;
                INFO("dimension=", dim, ", degree=", degree, ", profile=", int(profiles[i]), ", length=", int(length),
                     ", adaptive=", adaptive, ", solid=", solid);
                T::Fixture<dim> fixture(ordering, adaptive, rotated, i % 2 != 0, solid, .7 + .35 * (i % 3), 2, i % 4 == 0);
                auto settings = T::Settings(degree, profiles[i], length);
                settings.SORInstead = i % 2 != 0;
                if (profiles[i] == T::Profile::PowerScaleFree)
                {
                    settings.functional.geomWeightPower1 = .35;
                    settings.functional.geomWeightPower2 = -(dim - 1) * .35;
                }
                T::Exercise(fixture.space, fixture.mask, fixture.geometry, settings, ordering,
                            profiles[i] == T::Profile::Power && degree == 2);
            }
    }

    template <int dim>
    void SplitWalls()
    {
        T::Fixture<dim> fixture(D::SfcOrdering::Morton, true, false, false, true, 1, 2, true);
        I parentOne = fixture.geometry.parentOneWalls, split = fixture.geometry.splitWalls;
        MPI_Allreduce(MPI_IN_PLACE, &parentOne, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &split, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        REQUIRE(parentOne > 0);
        REQUIRE(split > 0);
        for (auto length : {T::Functional::LengthScale::BaryDiff, T::Functional::LengthScale::MeanAACBB, T::Functional::LengthScale::CellMax})
        {
            const auto settings = T::Settings(3, T::Profile::Power, length);
            T::Exercise(fixture.space, fixture.mask, fixture.geometry, settings, D::SfcOrdering::Hilbert);
            F::FiniteVolumeMetricOptions options;
            options.integrationOrder = settings.intOrder;
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
            const auto metricRead = metrics.AcquireRead();
            metricRead.VisitTyped([&](const auto &view)
                                  {
                if constexpr (std::is_same_v<std::decay_t<decltype(view)>, F::CartesianFiniteVolumeView<dim>>)
                {
                    R::Array<double> rule(R::RowLayout::Dense(view.faceRule.RowCount(), 4));
                    {
                        auto write = rule.Write();
                        for (I q = 0; q < rule.RowCount(); ++q)
                            for (I col = 0; col < 4; ++col) write.View()(q, col) = view.faceRule(q, col);
                    }
                    const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(view.NumericalTopology(), settings, rule,
                        F::ReconstructionCapabilities{false, false, true, false, false});
                    const auto read = bank.AcquireRead();
                    const auto &shared = read.View();
                    REQUIRE(shared.rule.RowCount() == (dim == 2 ? 4 : 16));
                    for (I cell = 0; cell < metrics.NumCell(); ++cell)
                        if (fixture.geometry.active[size_t(cell)])
                        {
                            const auto selected = shared.Select(view.NumericalTopology(), cell);
                            const auto &faces = fixture.geometry.physical.cells[size_t(cell)];
                            for (size_t slot = 0; slot < faces.size(); ++slot)
                                if (faces[slot].other == DNDS::UnInitIndex)
                                {
                                    const auto ordinal = shared.RawFaceOrdinal(selected, view.NumericalTopology(), cell, faces[slot].id, DNDS::rowsize(slot));
                                    for (I q = 0; q < shared.rule.RowCount(); ++q)
                                    {
                                        const auto expected = T::Injection(fixture.geometry, cell, slot, int(q), settings);
                                        for (int mode = 0; mode < shared.modes; ++mode)
                                            CHECK(shared.Injection(selected, ordinal, q, mode) == doctest::Approx(expected[mode]).epsilon(3e-9).scale(1));
                                    }
                                }
                        }
                } });
        }
    }

    template <int dim>
    C::CartesianCellSpace<dim> RefinedBlocks(bool islands, bool several, MPI_Comm communicator)
    {
        const auto base = T::Space<dim>(D::SfcOrdering::Morton, false, false, false, 1, 3, false, communicator);
        auto tree = base.Mesh().Topology();
        std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
        for (I cell = 0; cell < tree.OwnedCount(); ++cell)
        {
            const auto key = tree.OwnedNode(cell);
            const auto step = uint32_t(1) << (tree.Topology().Height() - key.level);
            bool chosen = true;
            for (int axis = 0; axis < dim; ++axis)
            {
                const auto grid = key.anchor[axis] / step;
                chosen = chosen && (islands ? (grid == 2 || (several && grid == 5)) : (grid == 3 || grid == 4));
            }
            refine[size_t(cell)] = chosen;
        }
        tree = tree.RefineOwned(refine).Balance(5);
        return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, base.Mesh().Root(), nullptr, base.Mesh().BoundaryZones()));
    }

    template <int dim>
    void Cutoffs()
    {
        const auto space = RefinedBlocks<dim>(false, false, MPI_COMM_WORLD);
        const auto geometry = T::Fixture<dim>::MakeGeometry(space, false);
        const auto mask = C::CartesianSolidMask<dim>::Prepare(space, {});
        auto settings = T::Settings(2, T::Profile::Power, T::Functional::LengthScale::BaryDiff);
        settings.functional.geomWeightPower1 = .6;
        settings.functional.geomWeightPower2 = .4;
        settings.svdTolerance = settings.svdAbsoluteTolerance = 0;
        const auto operators = T::Operators(geometry, settings);
        std::array<double, 2> largest{};
        std::vector<int> interior(size_t(geometry.physical.owned), -1);
        const auto meshRead = space.Mesh().AcquireRead();
        const auto mesh = meshRead.HostView();
        for (I cell = 0; cell < geometry.physical.owned; ++cell)
        {
            const auto &faces = geometry.physical.cells[size_t(cell)];
            if (faces.size() != 2 * dim || !std::all_of(faces.begin(), faces.end(), [&](const auto &face)
                                                        { return face.other != DNDS::UnInitIndex && geometry.physical.side[size_t(face.other)] == geometry.physical.side[size_t(cell)]; }))
                continue;
            const int level = int(mesh.CellKey(cell).level) - 3;
            REQUIRE((level == 0 || level == 1));
            interior[size_t(cell)] = level;
            const Eigen::SelfAdjointEigenSolver<T::Matrix> spectrum(operators[size_t(cell)].matrix);
            REQUIRE(spectrum.info() == Eigen::Success);
            largest[size_t(level)] = std::max(largest[size_t(level)], spectrum.eigenvalues().maxCoeff());
        }
        MPI_Allreduce(MPI_IN_PLACE, largest.data(), 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        REQUIRE(largest[1] > 0);
        REQUIRE(largest[0] > largest[1] * 1.1);
        settings.svdAbsoluteTolerance = .5 * (largest[0] + largest[1]);
        const auto filtered = T::Operators(geometry, settings);
        std::array<I, 2> counts{};
        for (I cell = 0; cell < geometry.physical.owned; ++cell)
            if (interior[size_t(cell)] >= 0)
            {
                const auto diagnostic = T::Diagnostics(filtered[size_t(cell)].matrix, settings);
                const int level = interior[size_t(cell)];
                CHECK((level == 0 ? diagnostic.rank > 0 : diagnostic.rank == 0));
                ++counts[size_t(level)];
            }
        MPI_Allreduce(MPI_IN_PLACE, counts.data(), 2, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        REQUIRE(counts[0] > 0);
        REQUIRE(counts[1] > 0);
        T::Exercise(space, mask, geometry, settings, D::SfcOrdering::Hilbert, true);
    }

    template <int dim>
    void Storage()
    {
        std::map<std::string, uint64_t> previous;
        std::vector<std::vector<uint32_t>> previousKeys;
        std::array<I, 4> previousCounts{};
        I previousCells = 0;
        for (bool several : {false, true})
        {
            const auto space = RefinedBlocks<dim>(true, several, MPI_COMM_SELF);
            const auto mask = C::CartesianSolidMask<dim>::Prepare(space, {});
            const auto settings = T::Settings(3, T::Profile::Power, T::Functional::LengthScale::MeanAACBB);
            F::FiniteVolumeMetricOptions options;
            options.integrationOrder = settings.intOrder;
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(space, mask, options);
            const auto read = metrics.AcquireRead();
            read.VisitTyped([&](const auto &view)
                            {
                if constexpr (std::is_same_v<std::decay_t<decltype(view)>, F::CartesianFiniteVolumeView<dim>>)
                {
                    R::Array<double> rule(R::RowLayout::Dense(view.faceRule.RowCount(), 4));
                    {
                        auto write = rule.Write();
                        for (I row = 0; row < rule.RowCount(); ++row)
                            for (I col = 0; col < 4; ++col) write.View()(row, col) = view.faceRule(row, col);
                    }
                    const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(view.NumericalTopology(), settings, rule,
                        F::ReconstructionCapabilities{true, false, true, true, true});
                    const auto bankRead = bank.AcquireRead();
                    const auto &shared = bankRead.View();
                    std::vector<std::vector<uint32_t>> keys;
                    for (I row = 0; row < shared.lookup.RowCount(); ++row)
                    {
                        std::vector<uint32_t> key;
                        for (int col = 0; col < shared.KeyWidth; ++col) key.push_back(shared.lookup(row, col));
                        keys.push_back(std::move(key));
                    }
                    std::sort(keys.begin(), keys.end());
                    std::map<std::string, uint64_t> bytes;
                    for (const auto &table : bank.StorageReport().tables) bytes.emplace(table.name, table.payloadBytes);
                    const std::array<I, 4> counts{bank.RawCount(), bank.CanonicalCount(), bank.InteractionCount(), bank.SpectrumCount()};
                    if (several)
                    {
                        CHECK(metrics.NumCell() > previousCells);
                        CHECK(keys == previousKeys);
                        CHECK(counts == previousCounts);
                        CHECK(bytes == previous);
                    }
                    previous = std::move(bytes);
                    previousKeys = std::move(keys);
                    previousCounts = counts;
                    previousCells = metrics.NumCell();
                } });
        }
    }

    void Rejections()
    {
        // One cell leaves empty ranks at np>1; preparation failures must still
        // be collective and permit a subsequent valid preparation.
        const auto space = T::Space<2>(D::SfcOrdering::Morton, false, false, false, .2, 0);
        const auto mask = C::CartesianSolidMask<2>::Prepare(space, {});
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = 6;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(space, mask, options);
        const auto valid = T::Settings(2, T::Profile::Power, T::Functional::LengthScale::BaryDiff);
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        for (int kind : {0, 1, 2})
        {
            CAPTURE(kind);
            auto bad = valid;
            if (kind == 0 && mpi.rank == 0)
                bad.functional.geomWeightPower1 = std::numeric_limits<double>::quiet_NaN();
            if (kind == 1)
                bad.functional.geomWeightPower1 = -100000;
            if (kind == 2)
                bad.functional.geomWeightBias = -100;
            CHECK_THROWS(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, bad));
            const auto recovered = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, valid);
            CHECK(recovered.NRecDOF() == 5);
        }
    }

    template <int dim>
    void CompensatedWeights()
    {
        T::Fixture<dim> fixture(D::SfcOrdering::Morton, false, false, false, false, .2, 0);
        REQUIRE(fixture.space.Mesh().Root().side == .5);
        for (bool smallGeometry : {false, true})
        {
            auto settings = T::Settings(3, T::Profile::Power, T::Functional::LengthScale::BaryDiff);
            settings.functional.dirWeightScheme = T::Functional::DirectionalWeight::ManualDirWeight;
            settings.functional.manualDirWeights.fill(smallGeometry ? 1e180 : 1e-180);
            settings.functional.geomWeightPower1 = 0;
            settings.functional.geomWeightPower2 = smallGeometry ? 2 * std::log(1e-180) / std::log(.5) : 0;
            settings.functional.geomWeightBias = smallGeometry ? 0 : 1e180;
            // Every face is physical and D=h=.5. The combined order weights
            // are O(1), although squaring either separated factor would lose
            // representability. The physical oracle multiplies before squaring.
            T::Exercise(fixture.space, fixture.mask, fixture.geometry, settings, D::SfcOrdering::Morton, true);
        }
    }
}

TEST_CASE("Cartesian functional families match independent physical integration")
{
    Profiles<2>();
    Profiles<3>();
}
TEST_CASE("Cartesian biased SD weighting preserves level dependent absolute cutoffs and raw actions")
{
    Cutoffs<2>();
    Cutoffs<3>();
}
TEST_CASE("Cartesian shared boundary injection uses active coarse wall geometry and finite zone zero policy")
{
    SplitWalls<2>();
    SplitWalls<3>();
}
TEST_CASE("Cartesian SD shared storage depends on represented classes and levels rather than cells")
{
    Storage<2>();
    Storage<3>();
}
TEST_CASE("Cartesian functional preparation rejects invalid and overflowing weights collectively and recovers")
{
    Rejections();
}
TEST_CASE("Cartesian finite joint SD weights survive compensated factor overflow and underflow")
{
    CompensatedWeights<2>();
    CompensatedWeights<3>();
}
