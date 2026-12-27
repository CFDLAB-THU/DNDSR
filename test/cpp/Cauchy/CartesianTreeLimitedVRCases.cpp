#include "CartesianTreeModalFixture.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeLimitedVRKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeLimitedVRKernels.hpp"

namespace
{
    namespace T = CartesianTreeModalTest;
    namespace F = DNDS::CFV;
    using T::I;
    using T::Matrix;

    void SameRows(const Matrix &actual, const Matrix &expected, double tolerance = 2e-8)
    {
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        for (I row = 0; row < actual.rows(); ++row)
            for (I col = 0; col < actual.cols(); ++col)
                if (tolerance == 0)
                    CHECK(std::memcmp(&actual(row, col), &expected(row, col), sizeof(double)) == 0);
                else if (std::isnan(expected(row, col)))
                    CHECK(std::isnan(actual(row, col)));
                else
                    CHECK(actual(row, col) == doctest::Approx(expected(row, col)).epsilon(tolerance).scale(1));
    }

    T::C::DomainSettings LVRSettings(const T::Geometry &g, int profile = 0)
    {
        T::Mode mode;
        mode.degree = profile ? 3 : 2;
        mode.sweeps = 2;
        auto settings = T::Settings(g, false, mode);
        settings.numerics.limiter = "LVR";
        settings.numerics.p1Limiter = "Barth";
        settings.numerics.limitedVR = F::LimitedVRSettings::ForVariant(profile ? "v3" : "v2");
        settings.numerics.limitedVR.alphaMax = .7;
        settings.numerics.limitedVR.contactAlphaMax = profile ? .6 : 0;
        settings.numerics.limitedVR.weakAlphaMax = profile == 2 ? .8 : 0;
        settings.numerics.limitedVR.alphaUpdateRelaxation = .4;
        settings.numerics.limitedVR.weakAlphaUpdateRelaxation = .3;
        settings.numerics.limitedVR.weakFreezeWithinImplicitStage = profile == 2;
        settings.numerics.limitedVR.neighborLayers = profile ? 1 : 0;
        settings.numerics.limitedVR.contactLayers = profile ? 1 : 0;
        settings.numerics.limitedVR.weakHaloLayers = profile == 2 ? 1 : 0;
        if (!profile)
        {
            settings.numerics.limitedVR.gateMode = "ProductCubic";
            settings.numerics.limitedVR.contactUseExtremumCorrection = false;
        }
        return settings;
    }

    Matrix JumpMeans(const T::Geometry &g, bool constant = false)
    {
        Matrix values(g.physical.owned, 5);
        for (I cell = 0; cell < values.rows(); ++cell)
        {
            const T::Point x = g.physical.axes.transpose() * (g.physical.centers[size_t(cell)] - T::Point(-.6, -.6, g.physical.dim == 3 ? -.6 : 0));
            const bool left = x[0] < .9;
            const double rho = constant ? 1.2 : left ? 2.4
                                                     : 1.1;
            const double pressure = constant ? 1.1 : left ? 2.5
                                                          : 1.;
            const T::Point velocity = constant ? T::Point::Zero().eval() : ((left ? .35 : -.15) * g.physical.axes.col(0)).eval();
            values(cell, 0) = rho;
            values.block(cell, 1, 1, 3) = (rho * velocity).transpose();
            values(cell, 4) = pressure / .4 + .5 * rho * velocity.squaredNorm();
        }
        return T::PoisonHoles(g, std::move(values));
    }

    struct LVRRecord
    {
        Matrix residual, alpha, history, coefficients;
    };
    LVRRecord RunLVR(const T::C::PreparedDomainGeometry &source, const T::Geometry &g,
                     T::C::DomainSettings settings, int backend, bool constant = false)
    {
        const bool cuda = backend == 2 && T::TestDevice() != T::R::Device::Host();
        settings.execution.device = cuda ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = cuda ? T::TestDevice().ordinal : 0;
        settings.execution.hostThreads = backend == 1 ? 1 : 0;
        settings.execution.overlap = backend != 1;
        settings.execution.layout = cuda ? "aos" : backend == 1 ? "soa"
                                               : backend == 2   ? "aosoa32"
                                                                : "aos";
        T::C::DomainExecutionContext execution(settings.execution);
        auto &engine = execution.Engine();
        const auto &lane = execution.ComputeStream();
        T::C::FiniteVolume plan(source, settings, T::C::EquationSystem::Resolve(settings.equation));
        if (cuda)
            plan = plan.Placed(T::TestDevice(), lane.Context());
        auto state = T::Field(plan, backend), output = T::C::EquationDofOperations::NewVector(state);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state);
        const auto means = JumpMeans(g, constant);
        T::Upload(state.CoupledField().Owned(), means, lane.Context());
        T::Upload(state.CoupledField().Ghost(), Matrix::Constant(plan.Metrics().Cells().NumGhost(), 5, T::Poison), lane.Context());
        auto input = T::C::EquationDofOperations::NewVector(plan.ReconstructionGuess(*reconstruction));
        const Matrix coefficients = T::PoisonHoles(g, Matrix::Zero(g.physical.owned, input.ComponentNumber()));
        T::Upload(input.CoupledField().Owned(), coefficients, lane.Context());
        REQUIRE(plan.LimitedVRHistory(*reconstruction));
        const I historyWidth = settings.numerics.limitedVR.HistoryWidth();
        Matrix initialHistory = Matrix::Zero(g.physical.owned, historyWidth);
        for (I cell = 0; cell < initialHistory.rows(); ++cell)
            for (I col = 0; col < historyWidth; ++col)
                if (!g.active[size_t(cell)])
                {
                    if (col == 0)
                    {
                        const uint64_t payload = UINT64_C(0x7ff8000000000000) | uint64_t(cell + 1);
                        std::memcpy(&initialHistory(cell, col), &payload, sizeof(double));
                    }
                    else
                        initialHistory(cell, col) = col == 1 ? T::Sentinel : -0.0;
                }
        T::R::Array<double> history(T::R::RowLayout::Dense(g.physical.owned, historyWidth), lane.Context().device);
        T::Upload(history, initialHistory, lane.Context());
        plan.RestoreReconstructionGuess(*reconstruction, input, std::cref(history), lane);
        // One active invalid history on one rank must reject collectively,
        // without replacing any previously accepted coefficients/history.
        const auto before = T::Read(*plan.LimitedVRHistory(*reconstruction));
        const auto warmBefore = T::Read(plan.ReconstructionGuess(*reconstruction).CoupledField().Owned());
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        int badRank = T::ActiveCount(g) ? mpi.rank : mpi.size;
        MPI_Allreduce(MPI_IN_PLACE, &badRank, 1, MPI_INT, MPI_MIN, mpi.comm);
        if (badRank < mpi.size)
        {
            const std::vector<I> invalidColumns = historyWidth == 3 ? std::vector<I>{0, 2} : std::vector<I>{0};
            for (const I invalidColumn : invalidColumns)
            {
                INFO("invalid active LVR history column=", invalidColumn);
                Matrix invalid = initialHistory;
                if (mpi.rank == badRank)
                    for (I cell = 0; cell < g.physical.owned; ++cell)
                        if (g.active[size_t(cell)])
                        {
                            // The weak-only request has width one. Exceeding
                            // its own cap must reject without reading a fourth
                            // history column or invalidating other components.
                            invalid(cell, invalidColumn) = invalidColumn == 2 ? settings.numerics.limitedVR.weakAlphaMax + 1 : T::Poison;
                            break;
                        }
                T::Upload(history, invalid, lane.Context());
                CHECK_THROWS(plan.RestoreReconstructionGuess(*reconstruction, input, std::cref(history), lane));
                SameRows(T::Read(*plan.LimitedVRHistory(*reconstruction)), before, 0);
                SameRows(T::Read(plan.ReconstructionGuess(*reconstruction).CoupledField().Owned()), warmBefore, 0);
                T::Upload(history, initialHistory, lane.Context());
                CHECK_NOTHROW(plan.RestoreReconstructionGuess(*reconstruction, input, std::cref(history), lane));
            }
        }
        plan.BeginLimitedVRStage(*reconstruction);
        Matrix previous;
        for (int evaluation = 0; evaluation < 3; ++evaluation)
        {
            plan.Execute(state, *reconstruction, *workspace, execution, T::C::FiniteVolumeEvaluation::Spatial(output));
            engine.Synchronize();
            const auto current = T::Read(*plan.LimitedVRHistory(*reconstruction));
            const auto alpha = T::Read(*plan.LimitedVRAlpha(*workspace));
            for (I cell = 0; cell < g.physical.owned; ++cell)
            {
                if (!g.active[size_t(cell)])
                {
                    CHECK(alpha(cell, 0) == 0);
                    for (I col = 0; col < historyWidth; ++col)
                        CHECK(std::memcmp(&current(cell, col), &initialHistory(cell, col), sizeof(double)) == 0);
                    continue;
                }
                double maximum = 0;
                for (I col = 0; col < historyWidth; ++col)
                {
                    CHECK(std::isfinite(current(cell, col)));
                    CHECK(current(cell, col) >= 0);
                    const double cap = col == 0 ? settings.numerics.limitedVR.alphaMax : col == 1 ? settings.numerics.limitedVR.contactAlphaMax
                                                                                                  : settings.numerics.limitedVR.weakAlphaMax;
                    CHECK(current(cell, col) <= cap + 1e-13);
                    if (constant)
                        CHECK(current(cell, col) == doctest::Approx(0).epsilon(1e-13));
                    if (col == 2 && evaluation && settings.numerics.limitedVR.weakFreezeWithinImplicitStage)
                        CHECK(current(cell, col) == previous(cell, col));
                    maximum = std::max(maximum, current(cell, col));
                }
                CHECK(alpha(cell, 0) == maximum);
            }
            previous = current;
        }
        T::CheckHoleCopy(g, state.CoupledField().Owned(), means);
        const auto flux = plan.AcquireFinalizedReconstruction(*reconstruction);
        LVRRecord record{T::Read(output.CoupledField().Owned()), T::Read(*plan.LimitedVRAlpha(*workspace)), previous,
                         T::Read(flux.Values().CoupledField().Owned())};
        for (I cell = 0; cell < g.physical.owned; ++cell)
            for (I col = 0; col < 5; ++col)
            {
                CHECK(std::isfinite(record.residual(cell, col)));
                if (!g.active[size_t(cell)])
                    CHECK(record.residual(cell, col) == 0);
            }
        return record;
    }

    template <int dim>
    void TargetConversion()
    {
        for (const auto order : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        {
            T::Fixture<dim> fixture(true, T::Solid::Low, dim - 1, true, order == T::D::SfcOrdering::Hilbert, 2, order);
            const auto g = T::CompactGeometry(fixture.geometry);
            auto settings = LVRSettings(g);
            settings.numerics.cfv.maxOrder = 3;
            const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                          T::C::EquationSystem::Resolve(settings.equation));
            T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int)
                        {
                auto gradient = F::GradientPlan::Prepare(host.Metrics(), F::GradientMethod::GreenGauss);
                if (lane.Context().device != T::R::Device::Host()) gradient = gradient.Placed(lane.Context().device, lane.Context());
                const auto reconstruction = plan.PolynomialReconstruction();
                REQUIRE(bool(reconstruction));
                const I modes = reconstruction->NRecDOF();
                auto input = plan.Metrics().BuildField(5 * dim), output = plan.Metrics().BuildField(5 * modes);
                Matrix slopes(g.physical.owned, 5 * dim), expected = Matrix::Zero(g.physical.owned, 5 * modes);
                for (I cell = 0; cell < slopes.rows(); ++cell)
                    for (int component = 0; component < 5; ++component)
                    {
                        T::Point physical = T::Point::Zero();
                        for (int axis = 0; axis < dim; ++axis)
                            physical[axis] = .031 * (component + 1) * (axis + 1) + .017 * g.physical.centers[size_t(cell)][axis];
                        slopes.block(cell, component * dim, 1, dim) = physical.head(dim).transpose();
                        for (int axis = 0; axis < dim; ++axis)
                            expected(cell, component * modes + axis) = .5 * g.physical.side[size_t(cell)] * physical.dot(g.physical.axes.col(axis));
                    }
                T::Upload(input.Owned(), T::PoisonHoles(g, slopes), lane.Context());
                T::Upload(output.Owned(), Matrix::Constant(g.physical.owned, 5 * modes, T::Sentinel), lane.Context());
                gradient.ConvertToCoefficients(engine, lane, input, *reconstruction, output);
                engine.Synchronize();
                // Standalone CFV deliberately holds inactive destinations;
                // Cauchy's private LVR target seeds those destinations first.
                T::CheckRows(g, output.Owned(), expected, T::Sentinel); });
        }
    }

    template <int dim>
    void FaceSensors()
    {
        T::Fixture<dim> fixture(true, T::Solid::Low, 0, false, false, 2, T::D::SfcOrdering::Hilbert);
        const auto g = T::CompactGeometry(fixture.geometry);
        CHECK(T::Global(g.parentOneWalls) > 0);
        CHECK(T::Global(g.splitWalls) > 0);
        const auto settings = LVRSettings(g, 2);
        const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                      T::C::EquationSystem::Resolve(settings.equation));
        const auto rawRead = fixture.space.Mesh().AcquireRead();
        const auto raw = rawRead.HostView();
        const auto controls = F::LimitedVRKernelParameters::FromSettings(settings.numerics.limitedVR);
        const T::C::ThermalBounds bounds{1e-12, 1e-12, 1e-12};
        const auto gas = host.Equation().Gas();
        const I cells = I(g.active.size()), faces = host.Metrics().NumFaceProc(), owned = g.physical.owned;
        Matrix means(cells, 5), slopes = Matrix::Zero(cells, 5 * dim);
        // A tangential discontinuity remains inside the active slab. Using
        // exact constant traces gives independent nonzero shock/contact/weak
        // witnesses without relying on any gradient/limiter implementation.
        const int jumpAxis = dim - 1;
        for (I cell = 0; cell < cells; ++cell)
        {
            const bool low = g.physical.centers[size_t(cell)][jumpAxis] < .3;
            const double rho = low ? 3 : 1, pressure = low ? 3 : 1;
            const T::Point velocity = (low ? .8 : -.8) * g.physical.axes.col(jumpAxis);
            means(cell, 0) = rho;
            means.block(cell, 1, 1, 3) = (rho * velocity).transpose();
            means(cell, 4) = pressure / .4 + .5 * rho * velocity.squaredNorm();
            if (!g.active[size_t(cell)])
            {
                means.row(cell).setConstant(T::Poison);
                slopes.row(cell).setConstant(T::Poison);
            }
        }
        const auto ramp = [](double value, std::array<double, 2> interval)
        {
            const double x = std::clamp((value - interval[0]) / (interval[1] - interval[0]), 0., 1.);
            return x * x * (3 - 2 * x);
        };
        // Independently project raw face parents into the oracle's active order.
        std::vector<I> leafToCell(fixture.geometry.active.size(), DNDS::UnInitIndex);
        I next = 0;
        for (I leaf = 0; leaf < I(fixture.geometry.active.size()); ++leaf)
            if (fixture.geometry.active[size_t(leaf)])
                leafToCell[size_t(leaf)] = next++;
        Matrix expected = Matrix::Zero(faces, 4);
        I nonzero[3]{};
        for (I face = 0; face < faces; ++face)
        {
            const auto leafPair = raw.FaceCells(face);
            if (leafPair[0] == DNDS::UnInitIndex || leafPair[1] == DNDS::UnInitIndex ||
                !fixture.geometry.active[size_t(leafPair[0])] || !fixture.geometry.active[size_t(leafPair[1])])
                continue;
            const std::array<I, 2> pair{leafToCell[size_t(leafPair[0])], leafToCell[size_t(leafPair[1])]};
            const auto patch = raw.IntegrationFaceKey(face);
            const T::Point delta = g.physical.centers[size_t(pair[1])] - g.physical.centers[size_t(pair[0])];
            const T::Point axis = g.physical.axes.col(patch.axis);
            const T::Point normal = (delta.dot(axis) > 0 ? 1 : -1) * axis;
            const double rho0 = means(pair[0], 0), rho1 = means(pair[1], 0);
            const T::Point v0 = means.block(pair[0], 1, 1, 3).transpose() / rho0;
            const T::Point v1 = means.block(pair[1], 1, 1, 3).transpose() / rho1;
            const double p0 = .4 * (means(pair[0], 4) - .5 * rho0 * v0.squaredNorm());
            const double p1 = .4 * (means(pair[1], 4) - .5 * rho1 * v1.squaredNorm());
            const double c0 = std::sqrt(1.4 * p0 / rho0), c1 = std::sqrt(1.4 * p1 / rho1);
            const double compression = (v0 - v1).dot(normal);
            expected(face, 0) = controls.alphaMax * ramp(2 * std::abs(p1 - p0) / (p1 + p0), controls.pressureJump) *
                                ramp(std::max(0., compression) / (.5 * (c0 + c1)), controls.compression);
            expected(face, 1) = expected(face, 2) = controls.contactAlphaMax * ramp(2 * std::abs(rho1 - rho0) / (rho1 + rho0), controls.densityJump);
            if (p0 != p1 && compression > 0)
                expected(face, 3) = controls.weakAlphaMax * ramp(1, controls.weakMismatch) *
                                    ramp(compression * .5 * (rho0 * c0 + rho1 * c1) / std::abs(p1 - p0), controls.weakAcoustic);
            nonzero[0] += expected(face, 0) > 0;
            nonzero[1] += expected(face, 1) > 0;
            nonzero[2] += expected(face, 3) > 0;
        }
        for (const auto count : nonzero)
            CHECK(T::Global(count) > 0);
        T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int)
                    {
            const auto context = lane.Context();
            auto mean = plan.Metrics().BuildField(5), gradient = plan.Metrics().BuildField(5 * dim);
            T::Upload(mean.Owned(), means.topRows(owned), context);
            T::Upload(mean.Ghost(), means.bottomRows(cells - owned), context);
            T::Upload(gradient.Owned(), slopes.topRows(owned), context);
            T::Upload(gradient.Ghost(), slopes.bottomRows(cells - owned), context);
            T::R::Array<T::C::LocalIndex> hostFaces(T::R::RowLayout::Dense(faces, 1));
            { auto write = hostFaces.Write(); for (I face = 0; face < faces; ++face) write.View()(face, 0) = T::C::LocalIndex(face); }
            const auto faceIds = hostFaces.To(context.device, context);
            const auto faceRead = faceIds.Read(context);
            const auto metricRead = plan.Metrics().AcquireRead(context);
            const auto meanRead = mean.Owned().Read(context), ghostMeanRead = mean.Ghost().Read(context);
            const auto gradientRead = gradient.Owned().Read(context), ghostGradientRead = gradient.Ghost().Read(context);
            T::R::Array<double> output(T::R::RowLayout::Dense(faces, 4), context.device);
            T::Upload(output, Matrix::Constant(faces, 4, T::Sentinel), context);
            const T::C::LocalRowSelection selection{T::R::RowSelectionShape::AllRows(faces), {}};
            metricRead.VisitTyped([&](const auto &metric)
            {
                if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, F::CartesianFiniteVolumeView<dim>>)
                {
                    T::C::CartesianFiniteVolumeStencilView<dim> stencil;
                    stencil.metric = T::C::CartesianStencilMetricView<dim>::From(metric);
                    stencil.topology.numerical = metric.NumericalTopology();
                    stencil.stencilFaces = faceRead.template View<T::R::FixedRows<1, 1>>();
                    auto write = output.Write(context);
                    if (context.device == T::R::Device::Host())
                        CHECK(bool(T::C::CPU::BuildLVRFaceSensors(stencil,
                            {meanRead.template View<T::R::UniformTableRows>(), ghostMeanRead.template View<T::R::UniformTableRows>()},
                            {gradientRead.template View<T::R::UniformTableRows>(), ghostGradientRead.template View<T::R::UniformTableRows>()},
                            {gradientRead.template View<T::R::UniformTableRows>(), ghostGradientRead.template View<T::R::UniformTableRows>()},
                            dim, 0, gas, bounds, controls, write.template View<T::R::UniformTableRows>(), selection)));
#ifdef DNDS_USE_CUDA
                    else
                    {
                        T::R::Array<decltype(stencil)> hostStencil(T::R::RowLayout::Dense(1, 1));
                        { auto owner = hostStencil.Write(); owner.View()(0, 0) = stencil; }
                        const auto deviceStencil = hostStencil.To(context.device, context);
                        const auto stencilRead = deviceStencil.Read(context);
                        T::R::Array<DNDS::NumericalStatus> statuses(T::R::RowLayout::Dense(faces, 1), context.device);
                        {
                            auto status = statuses.Write(context);
                            T::C::CUDA::BuildLVRFaceSensors(context, stencilRead.template View<T::R::FixedRows<1, 1>>(),
                                {meanRead.template View<T::R::TableRows>(), ghostMeanRead.template View<T::R::TableRows>()},
                                {gradientRead.template View<T::R::TableRows>(), ghostGradientRead.template View<T::R::TableRows>()},
                                {gradientRead.template View<T::R::TableRows>(), ghostGradientRead.template View<T::R::TableRows>()},
                                dim, 0, gas, bounds, controls, write.template View<T::R::TableRows>(), status.template View<T::R::FixedRows<1>>(), selection);
                            lane.Record().WaitHost();
                        }
                        const auto hostStatus = statuses.To(T::R::Device::Host());
                        const auto status = hostStatus.Read();
                        for (I face = 0; face < faces; ++face) CHECK(bool(status.View()(face, 0)));
                    }
#endif
                }
            });
            engine.Synchronize();
            SameRows(T::Read(output), expected, 3e-12);
            // Test the ghost-only scalar projection with its explicit local
            // offset. EOS pressure is computed independently from the supplied
            // conservative values; poisoned solid rows must be neutral.
            for (bool ghost : {false, true})
            {
                const I begin = ghost ? owned : 0, count = ghost ? cells - owned : owned;
                const auto &input = ghost ? ghostMeanRead : meanRead;
                T::R::Array<double> scalar(T::R::RowLayout::Dense(count, 2), context.device);
                Matrix desired = Matrix::Zero(count, 2);
                for (I row = 0; row < count; ++row)
                    if (g.active[size_t(begin + row)])
                    {
                        const I cell = begin + row;
                        desired(row, 0) = .4 * (means(cell, 4) - .5 * means.block(cell, 1, 1, 3).squaredNorm() / means(cell, 0));
                        desired(row, 1) = means(cell, 0);
                    }
                metricRead.VisitCells([&](const auto &projection)
                {
                    auto write = scalar.Write(context);
                    if (context.device == T::R::Device::Host())
                        T::C::CPU::PrepareLVRScalars(projection, input.template View<T::R::UniformTableRows>(), write.template View<T::R::UniformTableRows>(), gas, 0, begin);
#ifdef DNDS_USE_CUDA
                    else
                    {
                        T::R::Array<DNDS::NumericalStatus> statuses(T::R::RowLayout::Dense(count, 1), context.device);
                        {
                            auto status = statuses.Write(context);
                            T::C::CUDA::PrepareLVRScalars(context, projection, input.template View<T::R::TableRows>(), write.template View<T::R::TableRows>(), gas, 0, begin, status.template View<T::R::FixedRows<1>>());
                            lane.Record().WaitHost();
                        }
                        const auto hostStatus = statuses.To(T::R::Device::Host());
                        const auto status = hostStatus.Read();
                        for (I row = 0; row < count; ++row) CHECK(bool(status.View()(row, 0)));
                    }
#endif
                });
                SameRows(T::Read(scalar), desired, 3e-12);
            }
            // Independently prescribe branch values to isolate the temporal
            // rule from sensor/neighbor computations. Exercise weak relaxation
            // and decay separately, as required by public settings. The fourth
            // update freezes weak history; the last starts another stage.
            Matrix held = Matrix::Zero(owned, 3), branches = Matrix::Zero(owned, 4);
            for (I cell = 0; cell < owned; ++cell)
                for (I col = 0; col < 3; ++col)
                    held(cell, col) = g.active[size_t(cell)] ? .11 * (col + 1) : (col % 2 ? T::Sentinel : T::Poison);
            T::R::Array<double> history(T::R::RowLayout::Dense(owned, 3), context.device);
            T::R::Array<double> branch(T::R::RowLayout::Dense(owned, 4), context.device), alpha(T::R::RowLayout::Dense(owned, 1), context.device);
            T::Upload(history, held, context);
            for (int step = 0; step < 5; ++step)
            {
                for (I cell = 0; cell < owned; ++cell)
                    for (I col = 0; col < 4; ++col)
                        branches(cell, col) = g.active[size_t(cell)] ? .07 * (col + 1) / (step + 1) : T::Poison;
                T::Upload(branch, branches, context);
                const F::LimitedVRTemporalUpdate update{.4, step == 2 ? 1. : .3, step == 2 ? .6 : 0., step == 0 || step == 4, step != 3};
                Matrix desiredAlpha = Matrix::Zero(owned, 1);
                for (I cell = 0; cell < owned; ++cell)
                    if (g.active[size_t(cell)])
                    {
                        held(cell, 0) = .4 * branches(cell, 0) + .6 * held(cell, 0);
                        held(cell, 1) = .4 * branches(cell, 1) + .6 * held(cell, 1);
                        if (step == 0 || step == 4) held(cell, 2) = branches(cell, 3);
                        else if (step == 1) held(cell, 2) = .3 * branches(cell, 3) + .7 * held(cell, 2);
                        else if (step == 2) held(cell, 2) = branches(cell, 3) + .6 * std::max(held(cell, 2) - branches(cell, 3), 0.);
                        desiredAlpha(cell, 0) = held.row(cell).maxCoeff();
                    }
                const auto branchRead = branch.Read(context);
                metricRead.VisitCells([&](const auto &projection)
                {
                    auto historyWrite = history.Write(context), alphaWrite = alpha.Write(context);
                    if (context.device == T::R::Device::Host())
                        T::C::CPU::PublishLVRPenalty(projection, branchRead.template View<T::R::UniformTableRows>(), historyWrite.template View<T::R::UniformTableRows>(), alphaWrite.template View<T::R::FixedRows<1>>(), update);
#ifdef DNDS_USE_CUDA
                    else
                    {
                        T::C::CUDA::PublishLVRPenalty(context, projection, branchRead.template View<T::R::TableRows>(), historyWrite.template View<T::R::TableRows>(), alphaWrite.template View<T::R::FixedRows<1>>(), update);
                        lane.Record().WaitHost();
                    }
#endif
                });
                SameRows(T::Read(history), held, 3e-12);
                SameRows(T::Read(alpha), desiredAlpha, 3e-12);
            } });
    }

    template <int dim>
    void ManagedLVR()
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            T::Fixture<dim> fixture(scenario == 0, scenario == 2 ? T::Solid::All : T::Solid::Low,
                                    0, scenario == 1, false, 2,
                                    scenario == 1 ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton);
            const auto g = T::CompactGeometry(fixture.geometry);
            if (!scenario)
            {
                CHECK(T::Global(g.parentOneWalls) > 0);
                CHECK(T::Global(g.splitWalls) > 0);
            }
            const auto settings = LVRSettings(g, scenario);
            const T::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            const auto reference = RunLVR(source, g, settings, 0, scenario == 2);
            for (int backend : {1, 2})
            {
                const auto actual = RunLVR(source, g, settings, backend, scenario == 2);
                SameRows(actual.residual, reference.residual);
                SameRows(actual.alpha, reference.alpha);
                SameRows(actual.history, reference.history);
                SameRows(actual.coefficients, reference.coefficients);
            }
        }
        // A single active leaf also exercises ranks with no owned rows. GG is
        // intentional: all-extrapolated singleton LS has no admissible rank.
        T::Fixture<dim> small(false, T::Solid::None, 0, false, false, 0);
        RunLVR(T::C::PreparedDomainGeometry(small.space, small.mask), T::CompactGeometry(small.geometry), LVRSettings(small.geometry, 2), 2, true);
    }

    template <int dim>
    void PairedLVR()
    {
        T::Fixture<dim> fixture(false, T::Solid::Low, 0, false, false, 2, T::D::SfcOrdering::Hilbert);
        const auto settings = LVRSettings(fixture.geometry, 2);
        const auto mesh = T::ActiveBoxes(fixture);
        const T::C::FiniteVolume stored(mesh, settings, T::C::EquationSystem::Resolve(settings.equation));
        const auto other = CartesianTreeP1Test::StoredGeometry(stored, fixture.geometry);
        for (int backend : {0, 2})
        {
            const auto a = RunLVR(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), T::CompactGeometry(fixture.geometry), settings, backend);
            const auto b = RunLVR(T::C::PreparedDomainGeometry(mesh), other, settings, backend);
            I active = 0;
            for (I cell = 0; cell < fixture.geometry.physical.owned; ++cell)
                if (fixture.geometry.active[size_t(cell)])
                {
                    REQUIRE(active < other.physical.owned);
                    CHECK((fixture.geometry.physical.centers[size_t(cell)] - other.physical.centers[size_t(active)]).norm() < 1e-12);
                    SameRows(a.residual.middleRows(active, 1), b.residual.middleRows(active, 1));
                    SameRows(a.alpha.middleRows(active, 1), b.alpha.middleRows(active, 1));
                    SameRows(a.history.middleRows(active, 1), b.history.middleRows(active, 1));
                    // Identity root uses the same scalar modal normalization.
                    SameRows(a.coefficients.middleRows(active, 1), b.coefficients.middleRows(active, 1));
                    ++active;
                }
            CHECK(active == other.physical.owned);
        }
    }
}

TEST_CASE("Cartesian LVR physical gradient targets use root h over two scaling in 2D and 3D")
{
    TargetConversion<2>();
    TargetConversion<3>();
}
TEST_CASE("Cartesian LVR managed history and penalties exclude owned and ghost solid cells")
{
    ManagedLVR<2>();
    ManagedLVR<3>();
}
TEST_CASE("Cartesian LVR pressure contact and weak sensors match independent physical face formulas")
{
    FaceSensors<2>();
    FaceSensors<3>();
}
TEST_CASE("Cartesian LVR real unstructured active boxes agree through the same reconstruction controller")
{
    PairedLVR<2>();
    PairedLVR<3>();
}
TEST_CASE("Cartesian physical LVR preserves the explicit active ACM admission boundary")
{
    T::Fixture<2> fixture(false, T::Solid::None);
    T::Mode mode;
    auto settings = T::Settings(fixture.geometry, true, mode);
    settings.numerics.limiter = "LVR";
    settings.numerics.p1Limiter = "Barth";
    const T::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
    CHECK_THROWS(T::C::FiniteVolume(source, settings, T::C::EquationSystem::Resolve(settings.equation)));
    settings.numerics.limitedVR.alphaMax = settings.numerics.limitedVR.contactAlphaMax = settings.numerics.limitedVR.weakAlphaMax = 0;
    CHECK_NOTHROW(T::C::FiniteVolume(source, settings, T::C::EquationSystem::Resolve(settings.equation)));
}
