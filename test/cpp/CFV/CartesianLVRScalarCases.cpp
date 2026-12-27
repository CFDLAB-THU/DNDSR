#include "doctest.h"
#include "CartesianFVFixture.hpp"
#include "CFV/Plans/LimitedVRPlan.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include <limits>

namespace CartesianLVRScalarTest
{
    DNDS::Runtime::Device TestDevice();
}

namespace
{
    namespace T = CartesianFVTest;
    namespace F = DNDS::CFV;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;
    using Row = std::array<double, 4>;

    struct Reference
    {
        std::vector<std::vector<I>> neighbors;
        std::vector<bool> boundary;
        std::vector<Row> scalars, gates, prior;
    };

    /// Test-only exhaustive integer-box adjacency, independent of prepared
    /// cell-face rows, their ordering and the scalar topology providers.
    template <int dim>
    Reference MakeReference(const T::C::CartesianCellSpace<dim> &space, const F::LimitedVRSettings &settings)
    {
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.HostView();
        Reference r;
        r.neighbors.resize(size_t(mesh.ownedCells));
        r.boundary.resize(size_t(mesh.ownedCells));
        r.scalars.resize(size_t(mesh.localCells));
        r.gates.resize(size_t(mesh.localCells));
        r.prior.resize(size_t(mesh.ownedCells));
        const uint64_t root = uint64_t(1) << mesh.height;
        for (I cell = 0; cell < mesh.localCells; ++cell)
        {
            const auto key = mesh.CellKey(cell);
            const uint64_t h = uint64_t(1) << (mesh.height - key.level);
            const int stripe = int((2 * uint64_t(key.anchor[0]) + h) * 4 / root);
            uint64_t code = stripe;
            for (int axis = 1; axis < dim; ++axis)
                code = 7 * code + key.anchor[axis];
            r.scalars[size_t(cell)] = {stripe % 3 == 1 ? 1.04 : 1., stripe % 3 == 1 ? 1.08 : 1., 0, 0};
            r.gates[size_t(cell)] = {(code % 3 ? .3 : 1.) * settings.alphaMax,
                                     (code % 4 ? .2 : 1.) * settings.contactAlphaMax,
                                     (code % 2 ? .4 : 1.) * settings.contactAlphaMax,
                                     (code % 3 ? .2 : 1.) * settings.weakAlphaMax};
            if (cell >= mesh.ownedCells)
                continue;
            r.prior[size_t(cell)] = {.6 * settings.alphaMax, .7 * settings.contactAlphaMax, .8 * settings.weakAlphaMax, 0};
            for (int axis = 0; axis < dim; ++axis)
                r.boundary[size_t(cell)] = r.boundary[size_t(cell)] || key.anchor[axis] == 0 || key.anchor[axis] + h == root;
            for (I other = 0; other < mesh.localCells; ++other)
            {
                if (other == cell)
                    continue;
                const auto next = mesh.CellKey(other);
                const uint64_t k = uint64_t(1) << (mesh.height - next.level);
                int touching = 0;
                bool intersects = true;
                for (int axis = 0; axis < dim; ++axis)
                {
                    const uint64_t lower = std::max(uint64_t(key.anchor[axis]), uint64_t(next.anchor[axis]));
                    const uint64_t upper = std::min(key.anchor[axis] + h, next.anchor[axis] + k);
                    intersects = intersects && lower <= upper;
                    touching += lower == upper;
                }
                if (intersects && touching == 1)
                    r.neighbors[size_t(cell)].push_back(other);
            }
        }
        return r;
    }

    double Ramp(double value, const std::array<double, 2> &threshold)
    {
        const double t = std::clamp((value - threshold[0]) / (threshold[1] - threshold[0]), 0., 1.);
        return t * t * (3 - 2 * t);
    }
    std::vector<Row> Seeds(const Reference &r, const F::LimitedVRSettings &s)
    {
        std::vector<Row> result(r.neighbors.size());
        for (size_t cell = 0; cell < result.size(); ++cell)
        {
            for (int column = 0; column < 2; ++column)
            {
                const double cap = column ? s.contactAlphaMax : s.alphaMax;
                if (r.boundary[cell] || cap == 0 || (column ? !s.contactUseExtremumCorrection : s.gateMode != "PressureExtremum"))
                    continue;
                const double value = r.scalars[cell][column];
                std::vector<double> lower, upper;
                size_t equal = 0;
                double support = 0;
                for (I other : r.neighbors[cell])
                {
                    const double neighbor = r.scalars[size_t(other)][column];
                    const double epsilon = s.equalityTolerance * std::max({std::abs(value), std::abs(neighbor), 1e-30});
                    if (neighbor < value - epsilon)
                        lower.push_back(neighbor);
                    else if (neighbor > value + epsilon)
                        upper.push_back(neighbor);
                    else
                        ++equal;
                    support = std::max(support, r.gates[size_t(other)][column ? 2 : 0]);
                }
                if (equal < size_t(s.minimumEqualNeighbors))
                    continue;
                double excess = 0;
                if (upper.empty() && !lower.empty())
                {
                    const double adjacent = *std::max_element(lower.begin(), lower.end());
                    excess = (value - adjacent) / std::max({std::abs(value), std::abs(adjacent), 1e-30});
                }
                if (lower.empty() && !upper.empty())
                {
                    const double adjacent = *std::min_element(upper.begin(), upper.end());
                    excess = (adjacent - value) / std::max({std::abs(value), std::abs(adjacent), 1e-30});
                }
                const double supported = Ramp(support / cap, column ? s.contactSupport : s.pressureSupport);
                const double response = cap * Ramp(excess, column ? s.contactExtremumThreshold : s.extremumThreshold);
                const double history = (column ? s.contactExtremumRetention : s.retention) * r.prior[cell][column];
                result[cell][column] = supported * std::max(response, history);
            }
            if (s.GateWidth() == 4)
            {
                result[cell][3] = r.gates[cell][3];
                if (s.weakHaloLayers > 0 && ((s.gateMode == "PressureExtremum" && s.alphaMax > 0) ||
                                             (s.contactUseExtremumCorrection && s.contactAlphaMax > 0)))
                    for (I other : r.neighbors[cell])
                        result[cell][3] = std::max(result[cell][3], r.gates[size_t(other)][3]);
            }
        }
        return result;
    }
    std::vector<Row> Maximum(const Reference &r, int width, std::array<bool, 4> active,
                             bool exclude, bool saturated, const std::array<double, 4> &caps, unsigned merge)
    {
        std::vector<Row> result(r.gates.begin(), r.gates.begin() + r.neighbors.size());
        for (size_t cell = 0; cell < result.size(); ++cell)
        {
            for (int column = 0; column < width; ++column)
                if (active[column] && (!exclude || !r.boundary[cell] || column == 3))
                    for (I other : r.neighbors[cell])
                    {
                        const double value = r.gates[size_t(other)][column];
                        const double candidate = !saturated ? value : value >= caps[column] * (1 - 1e-12) ? caps[column]
                                                                                                          : 0;
                        result[cell][column] = std::max(result[cell][column], candidate);
                    }
            for (int column = 0; column < 2; ++column)
                if (merge & (1u << column))
                    result[cell][column] = std::max(result[cell][column], r.prior[cell][column]);
        }
        return result;
    }
    void Fill(R::Array<double> &array, const std::vector<Row> &values)
    {
        auto write = array.Write();
        for (I row = 0; row < array.RowCount(); ++row)
            for (I column = 0; column < array.RowSize(row); ++column)
                write.View()(row, column) = values[size_t(row)][size_t(column)];
    }
    void Check(const R::Array<double> &array, const std::vector<Row> &expected)
    {
        const auto host = array.To(R::Device::Host());
        const auto read = host.Read();
        REQUIRE(host.RowCount() == I(expected.size()));
        for (I row = 0; row < host.RowCount(); ++row)
            for (I column = 0; column < host.RowSize(row); ++column)
                CHECK(read.View()(row, column) == doctest::Approx(expected[size_t(row)][size_t(column)]).epsilon(3e-13).scale(1));
    }

    template <int dim>
    void Run(T::D::SfcOrdering order, bool adaptive, unsigned level)
    {
        INFO("dimension=", dim, ", SFC=", int(order), ", adaptive=", adaptive, ", level=", level);
        const auto device = CartesianLVRScalarTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = T::Space<dim>(order, adaptive, true, level);
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space));
        const auto hostPlan = F::LimitedVRPlan::Prepare(metrics);
        const auto placed = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        for (int profile = 0; profile < 4; ++profile)
        {
            auto settings = F::LimitedVRSettings::ForVariant(profile == 0 ? "v2" : "v3");
            if (profile >= 2)
                settings.weakAlphaMax = .5;
            if (profile == 3)
                settings.weakHaloLayers = 0;
            const I width = settings.GateWidth();
            const auto shape = [&](I columns)
            {
                return order == T::D::SfcOrdering::Morton ? R::RowLayout::Dense(0, columns, columns + 2)
                                                          : R::RowLayout::TiledColMajor(0, columns, 16);
            };
            const auto reference = MakeReference(space, settings);
            auto scalar = metrics.BuildField(shape(2)), gates = metrics.BuildField(shape(width)), sync = metrics.BuildField(shape(width));
            R::Array<double> previous(R::RowLayout::Dense(metrics.NumCell(), width - 1));
            Fill(scalar.Owned(), reference.scalars);
            Fill(gates.Owned(), reference.gates);
            Fill(previous, reference.prior);
            metrics.BindHalo(scalar).Begin().Wait();
            metrics.BindHalo(gates).Begin().Wait();
            auto ds = placed.BuildField(shape(2)), dg = placed.BuildField(shape(width)), output = placed.BuildField(shape(width));
            ds.Owned().CopyFrom(scalar.Owned(), context).Wait();
            ds.Ghost().CopyFrom(scalar.Ghost(), context).Wait();
            dg.Owned().CopyFrom(gates.Owned(), context).Wait();
            dg.Ghost().CopyFrom(gates.Ghost(), context).Wait();
            auto prior = previous.To(device, context);
            const auto plan = hostPlan.Placed(placed, context);
            R::EagerEngine engine(2);
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            const auto seed = Seeds(reference, settings);
            hostPlan.BuildExtremumSeeds(scalar, gates, previous, sync, settings);
            Check(sync.Owned(), seed);
            {
                auto ghost = ds.Ghost().Write(context);
                plan.BuildExtremumSeeds(engine, stream, ds, dg, prior, output, settings, F::ReconstructionRegion::Core);
            }
            plan.BuildExtremumSeeds(engine, stream, ds, dg, prior, output, settings, F::ReconstructionRegion::HaloDependent);
            engine.Synchronize();
            Check(output.Owned(), seed);
            const std::array<double, 4> caps{settings.alphaMax, settings.contactAlphaMax, 1, settings.weakAlphaMax};
            const std::array<bool, 4> active{true, true, false, true};
            for (bool exclude : {false, true})
                for (bool saturated : {false, true})
                {
                    const auto maximum = Maximum(reference, int(width), active, exclude, saturated, caps, 0);
                    hostPlan.NeighborMaximum(gates, sync, active, exclude, saturated, caps);
                    Check(sync.Owned(), maximum);
                    {
                        auto ghost = dg.Ghost().Write(context);
                        plan.NeighborMaximum(engine, stream, dg, output, active, exclude, saturated, caps, F::ReconstructionRegion::Core);
                    }
                    plan.NeighborMaximum(engine, stream, dg, output, active, exclude, saturated, caps, F::ReconstructionRegion::HaloDependent);
                    engine.Synchronize();
                    Check(output.Owned(), maximum);
                }
            auto retained = std::make_unique<F::LimitedVRPlan>(F::LimitedVRPlan::Prepare(metrics).Placed(placed, context));
            retained->NeighborMaximum(engine, stream, dg, output, active, true, true, caps,
                                      F::ReconstructionRegion::Core, std::cref(prior), 3);
            retained->NeighborMaximum(engine, stream, dg, output, active, true, true, caps,
                                      F::ReconstructionRegion::HaloDependent, std::cref(prior), 3);
            retained.reset();
            engine.Synchronize();
            const auto merged = Maximum(reference, int(width), active, true, true, caps, 3);
            Check(output.Owned(), merged);
            R::Array<double> history(R::RowLayout::Dense(metrics.NumCell(), width - 1), device);
            R::Array<double> penalty(R::RowLayout::Dense(metrics.NumCell(), 1), device);
            for (const F::LimitedVRTemporalUpdate update : {F::LimitedVRTemporalUpdate{.4, .25, 0, false, true},
                                                            F::LimitedVRTemporalUpdate{1, 1, .6, false, true}, F::LimitedVRTemporalUpdate{1, 1, 0, true, false}})
            {
                history.CopyFrom(previous, context).Wait();
                plan.PublishNeighborMaximum(engine, stream, dg, active, true, true, caps, F::ReconstructionRegion::All,
                                            std::cref(prior), 3, history, penalty, update);
                engine.Synchronize();
                auto expectedHistory = reference.prior;
                std::vector<Row> expectedPenalty(expectedHistory.size());
                for (size_t cell = 0; cell < expectedHistory.size(); ++cell)
                {
                    for (int column = 0; column < 2; ++column)
                        expectedHistory[cell][column] = update.shockContactWeight * merged[cell][column] +
                                                        (1 - update.shockContactWeight) * reference.prior[cell][column];
                    if (width == 4 && update.refreshWeak)
                        expectedHistory[cell][2] = update.weakDecay ? merged[cell][3] + update.weakDecay *
                                                                                            std::max(reference.prior[cell][2] - merged[cell][3], 0.)
                                                                    : update.weakWeight * merged[cell][3] + (1 - update.weakWeight) * reference.prior[cell][2];
                    expectedPenalty[cell][0] = *std::max_element(expectedHistory[cell].begin(), expectedHistory[cell].begin() + width - 1);
                }
                Check(history, expectedHistory);
                Check(penalty, expectedPenalty);
            }
            const auto version = output.Owned().Version();
            auto badCaps = caps;
            badCaps[0] = std::numeric_limits<double>::quiet_NaN();
            CHECK_THROWS(plan.NeighborMaximum(engine, stream, dg, output, active, false, false, badCaps));
            CHECK(output.Owned().Version() == version);
            if (metrics.NumCell())
                CHECK_THROWS(plan.NeighborMaximum(engine, stream, dg, dg, active, false));
            CHECK_THROWS(plan.PublishNeighborMaximum(engine, stream, dg, active, true, true, caps,
                                                     F::ReconstructionRegion::All, std::cref(prior), 4, history, penalty, {}));
            // Failed entry validation does not poison the reusable plan/stream.
            plan.BuildExtremumSeeds(engine, stream, ds, dg, prior, output, settings);
            engine.Synchronize();
            Check(output.Owned(), seed);
        }
    }
}

TEST_CASE("Cartesian scalar LVR preserves seeds maximum and temporal publication through typed topology")
{
    for (auto order : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
        {
            Run<2>(order, adaptive, 3);
            Run<3>(order, adaptive, 2);
        }
}

TEST_CASE("Cartesian scalar LVR handles root-only boundary and empty ranks")
{
    Run<2>(T::D::SfcOrdering::Hilbert, false, 0);
    Run<3>(T::D::SfcOrdering::Morton, false, 0);
}
