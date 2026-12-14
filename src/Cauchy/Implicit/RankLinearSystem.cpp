#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "Cauchy/Implicit/ACMJacobianRow.hpp"
#include "Cauchy/Implicit/NonlinearIteration.hpp"
#include "Cauchy/Physics/PerfectGasCharacteristics.hpp"
#include "Cauchy/Physics/PerfectGasCompute.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include <map>
#include <tuple>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        using Field = LinearSolver::Field;
        using Address = std::tuple<int, index, index>; // simulation rank, domain, owned row

        struct InterfaceSample
        {
            index row, column, slot, auxiliary;
            Vector3 normal;
            real measure;
            Vector3 grid;
            real gridNormal;
            Geom::tGPoint donorToReceiver;
        };

        struct DomainMap
        {
            std::vector<index> rows;
            std::vector<std::vector<index>> slots;
            std::vector<const index *> slotRows;
            std::vector<InterfaceSample> samples;
            std::optional<EquationDofs> increment;
        };

        // Request each remote (domain, owned row) once per receiving rank.
        // The owner can have holes or a different set of local domains.
        R::RowTransferPlan BuildHalo(const DomainPlacement &placement, const std::vector<DomainMap> &maps,
                                     index owned, const std::vector<Address> &ghosts)
        {
            const auto context = placement.ControlContext();
            std::vector<std::vector<index>> targets(placement.Size());
            R::Array<index> keys(R::RowLayout::Dense(ghosts.size(), 2));
            {
                auto write = keys.Write();
                auto values = write.View<R::FixedRows<2>>();
                for (index i = 0; i < index(ghosts.size()); ++i)
                {
                    const auto [rank, domain, cell] = ghosts[i];
                    targets.at(rank).push_back(i);
                    values(i, 0) = domain;
                    values(i, 1) = cell;
                }
            }
            const auto batch = R::SparseBatchExchange::Build(context, index(ghosts.size()), std::move(targets));
            const auto requests = batch.Exchange(keys);
            // Incoming request order is also the send order for every
            // subsequent numerical halo. No reply of owner offsets is needed.
            std::vector<std::vector<index>> send(placement.Size()), receive(placement.Size());
            context->LocalStage([&]
                                {
                const auto read = requests.Read();
                const auto rows = read.View<R::FixedRows<2>>();
                for (int peer = 0; peer < placement.Size(); ++peer)
                {
                    receive[peer] = batch.Route().SendRows()[peer];
                    for (index i = batch.ReceiveOffsets()[peer]; i < batch.ReceiveOffsets()[peer + 1]; ++i)
                    {
                        const index row = maps.at(rows(i, 0)).rows.at(rows(i, 1));
                        DNDS_check_throw_info(row >= 0, "remote linear column names an inactive donor");
                        send[peer].push_back(row);
                    }
                } });
            return R::RowTransferPlan::Known(context, owned, index(ghosts.size()), std::move(send), std::move(receive));
        }

        R::TransferBinding Bind(const R::RowTransferPlan &route, Field &field)
        {
            return R::PayloadPlan(route, field.Owned().Layout(), field.Ghost().Layout(),
                                  R::ElementSchema::Arithmetic<real>())
                .Bind(field.Owned(), field.Ghost());
        }

        // Match the interior Jacobian convention. The closed-cell sum of
        // centered own-state flux derivatives cancels for compressible flow.
        // Keep only its dissipation term, as on an ordinary internal face.
        template <class Block>
        void AddGasSample(const DomainLinearRows &input, const InterfaceSample &sample, const FlowState &left,
                          const FlowState &right, real convection, real diffusion, Block &&diagonal, Block &&other)
        {
            using Matrix = Eigen::Matrix<real, 5, 5>;
            const auto &gas = input.fv.Equation().Gas();
            Matrix dissipation = Matrix::Identity() * (convection + diffusion);
            if (input.settings.roeDissipation)
            {
                const auto basis = TryPerfectGasCharacteristics(gas, left, right, sample.normal);
                DNDS_check_throw_info(basis && !basis.value.componentwiseFallback, "invalid rank interface Roe states");
                const auto acoustic = [&](const FlowState &state)
                {
                    const real p = gas.Pressure(state);
                    return Riemann::AcousticState{{state, p}, std::sqrt(gas.gamma * p / state[0])};
                };
                const auto l = acoustic(left), r = acoustic(right);
                const auto &numerics = input.fv.Settings().numerics;
                const auto kind = Riemann::RiemannFlux::Resolve(numerics.flux).Kind();
                const auto signals = EvaluatePerfectGasRiemann(gas, kind, l, r, l, r, sample.normal,
                                                               sample.grid, sample.normal, numerics.riemann.KernelSettings(kind));
                Eigen::Matrix<real, 5, 1> speeds;
                speeds << signals.contact, signals.contact, signals.contact, signals.acousticPlus, signals.acousticMinus;
                dissipation = Eigen::Map<const Matrix>(basis.value.inverse.data()) * speeds.asDiagonal() *
                              Eigen::Map<const Matrix>(basis.value.forward.data());
                dissipation.diagonal().array() += diffusion;
            }
            const auto derivative = gas.FluxJacobian(right, sample.normal);
            const real scale = .5 * input.residualScale * sample.measure;
            diagonal += scale * dissipation;
            other += scale * (Eigen::Map<const Matrix>(derivative.data()) - dissipation);
            other.diagonal().array() -= scale * sample.gridNormal;
        }

        template <class Block>
        void AddACMSample(const DomainLinearRows &input, const InterfaceSample &sample,
                          const std::array<real, 4> &left, const std::array<real, 4> &right,
                          real diffusion, Block &&diagonal, Block &&other)
        {
            auto physics = input.fv.Equation().ACMParameters();
            physics.roe = input.fv.Settings().numerics.flux == "Roe";
            const auto flux = [&](const auto &l, const auto &r, auto &value)
            {
                ACM::NumericalFlux(physics, l, r, sample.normal, value, 4, sample.gridNormal);
                for (int j = 0; j < 3; ++j)
                    value[j] -= .5 * diffusion * (r[j] - l[j]);
                return NumericalStatus{};
            };
            const real scale = input.residualScale * sample.measure;
            const auto lhs = ACM::AddACMFluxDerivative<4>(left, scale, [&](const auto &q, auto &v)
                                                          { return flux(q, right, v); }, diagonal);
            const auto rhs = ACM::AddACMFluxDerivative<4>(right, scale, [&](const auto &q, auto &v)
                                                          { return flux(left, q, v); }, other);
            DNDS_check_throw_info(lhs && rhs, "nonfinite rank interface ACM derivative");
        }
    }

    struct RankLinearSystem::Data
    {
        DomainPlacement placement;
        std::vector<index> local;
        std::vector<DomainMap> maps;
        std::vector<InterfaceDonorRow> donors;
        std::vector<RigidFrame> frames;
        ImplicitSettings controls;
        index width, owned = 0;
        std::shared_ptr<LinearProblemContext> problem;
        std::optional<Field> rhs, means;
        std::optional<R::TransferBinding> meanHalo;
        uint64_t meanBytes = 0;
        std::optional<LinearSolver> solver;

        Data(const SimulationConfig &config, const DomainPlacement &domains, std::vector<InterfaceDonorRow> input, real time)
            : placement(domains), local(domains.LocalDomains()), maps(domains.DomainNumber()),
              donors(std::move(input)), controls(config.Domains().front().settings.implicit),
              width(config.Domains().front().settings.equation.system == "incompressibleACM" ? 4 : 5)
        {
            for (const auto &domain : config.Domains())
                frames.push_back(RigidMotion(domain.settings.motion, domain.settings.mesh.dimension).At(time));
        }

        void Prepare(const std::vector<DomainLinearRows> &domains)
        {
            const auto context = placement.ControlContext();
            std::vector<Address> ghosts;
            std::vector<std::vector<index>> columns;
            std::vector<index> core;
            context->LocalStage([&]
                                {
                for (size_t k = 0; k < domains.size(); ++k)
                {
                    auto &map = maps.at(local[k]);
                    const auto &input = domains[k];
                    DNDS_check_throw_info(input.state.ComponentNumber() == width,
                                          "incompatible rank-local domain matrix");
                    const auto &metrics = input.fv.Metrics();
                    const auto read = metrics.AcquireRead();
                    map.rows.assign(metrics.NumCell(), -1);
                    read.VisitCells([&](const auto &view)
                    {
                        for (index i = 0; i < metrics.NumCell(); ++i)
                            if (view.IsActive(i))
                                map.rows[i] = owned++;
                    });
                    map.increment.emplace(EquationDofOperations::NewVector(input.state));
                }
                columns.resize(owned);
                std::map<Address, index> remote;
                const auto column = [&](int rank, index domain, index cell)
                {
                    DNDS_check_throw_info(rank >= 0 && rank < placement.Size(), "invalid linear donor rank");
                    if (rank == placement.Rank())
                    {
                        const auto row = maps.at(domain).rows.at(cell);
                        DNDS_check_throw_info(row >= 0, "linear column names an inactive local cell");
                        return row;
                    }
                    const Address key{rank, domain, cell};
                    auto [it, added] = remote.emplace(key, owned + index(ghosts.size()));
                    if (added)
                        ghosts.push_back(key);
                    return it->second;
                };
                for (size_t k = 0; k < domains.size(); ++k)
                {
                    const auto domain = local[k];
                    auto &map = maps[domain];
                    const auto &fv = domains[k].fv;
                    const auto &cells = fv.Metrics().Cells();
                    const auto numbering = cells.ReadNumbering();
                    map.slots = fv.JacobianColumns();
                    for (index cell = 0; cell < index(map.rows.size()); ++cell)
                    {
                        const index row = map.rows[cell];
                        if (row < 0)
                            continue;
                        for (auto &other : map.slots[cell])
                        {
                            const auto [owner, source] = numbering.OwnerRow(numbering.LocalToGlobal(other));
                            other = column(placement.SimulationRank(domain, owner), domain, source);
                        }
                        columns[row] = map.slots[cell];
                    }
                    if (!fv.HasInterfaces())
                        continue;
                    const bool center = fv.Settings().numerics.reconstruction != "variational";
                    const auto points = center ? fv.BoundaryFaces() : fv.BoundaryPoints();
                    const auto auxiliary = fv.AuxiliaryFaces();
                    const auto read = fv.Metrics().AcquireRead();
                    std::vector<bool> assigned(points.size());
                    read.VisitTyped([&](const auto &metric)
                    {
                        for (const auto &edge : donors)
                        {
                            if (edge.receiver != domain || edge.center != center)
                                continue;
                            const auto &p = points.at(edge.packetRow);
                            DNDS_check_throw_info(p.interface && !assigned[edge.packetRow], "duplicate or invalid receiver linearization");
                            assigned[edge.packetRow] = true;
                            const auto row = map.rows.at(p.cell);
                            const auto target = column(edge.donorRank, edge.donor, edge.donorOwnedCell);
                            const auto it = std::lower_bound(auxiliary.begin(), auxiliary.end(), p.face);
                            DNDS_check_throw_info(row >= 0 && target != row && it != auxiliary.end() && *it == p.face,
                                                  "invalid active interface face");
                            const real weight = center ? metric.GetFaceArea(p.face) :
                                metric.GetFaceWeight(metric.FaceQuadratureBegin(p.face) + p.quadrature);
                            columns[row].push_back(target);
                            const auto &receiver = frames[domain];
                            const auto grid = receiver.GridVelocity(p.point);
                            const real normal = std::inner_product(grid.begin(), grid.end(), p.normal.begin(), real(0));
                            map.samples.push_back({row, target, -1, index(it - auxiliary.begin()), p.normal, weight,
                                                   grid, normal, receiver.pose.rotation.transpose() * frames[edge.donor].pose.rotation});
                        }
                    });
                    for (size_t i = 0; i < points.size(); ++i)
                        DNDS_check_throw_info(points[i].interface == assigned[i], "missing interface derivative row");
                }
                for (index row = 0; row < owned; ++row)
                {
                    auto &list = columns[row];
                    std::sort(list.begin(), list.end());
                    list.erase(std::unique(list.begin(), list.end()), list.end());
                    if (list.empty() || list.back() < owned)
                        core.push_back(row);
                }
                const auto slot = [&](index row, index col)
                {
                    const auto &list = columns[row];
                    return index(std::lower_bound(list.begin(), list.end(), col) - list.begin());
                };
                for (auto &map : maps)
                {
                    for (size_t i = 0; i < map.rows.size(); ++i)
                        if (map.rows[i] >= 0)
                            for (auto &col : map.slots[i])
                                col = slot(map.rows[i], col);
                    map.slotRows.reserve(map.slots.size());
                    for (const auto &row : map.slots)
                        map.slotRows.push_back(row.data());
                    for (auto &sample : map.samples)
                        sample.slot = slot(sample.row, sample.column);
                } });
            const auto halo = BuildHalo(placement, maps, owned, ghosts);
            context->LocalStage([&]
                                {
                Algebra::DofSpace space(context, owned, ghosts.size(), "Cauchy combined active cells");
                problem = std::make_shared<LinearProblemContext>(space, width, std::move(columns), std::move(core),
                    DiagonalStorage::Block, OffDiagonalStorage::Assembled, R::Device::Host(), LinearSweepPartitions{},
                    NonlinearDetail::ResolveMatrixStorage(controls.linear));
                rhs.emplace(space, width);
                means.emplace(space, width); });
            meanHalo.emplace(Bind(halo, *means));
            solver.emplace(problem, *rhs, [&](Field &field)
                           { return Bind(halo, field); }, NonlinearDetail::ResolveLinear(controls));
            donors = {};
        }

        // Each callback can enter its own domain collectives. Complete all
        // local memberships before propagating a domain-coordinated failure.
        template <class F>
        void VisitDomains(const std::vector<DomainLinearRows> &domains, F &&visit)
        {
            placement.ControlContext()->LocalStage([&]
                                                   {
                std::exception_ptr failure;
                for (size_t k = 0; k < domains.size(); ++k)
                    try
                    {
                        visit(domains[k], maps[local[k]]);
                    }
                    catch (...)
                    {
                        failure = std::current_exception();
                    }
                if (failure)
                    std::rethrow_exception(failure); });
        }

        void FillRows(const std::vector<DomainLinearRows> &domains)
        {
            auto stateWrite = means->Owned().Write();
            auto rhsWrite = rhs->Owned().Write();
            auto diagonalWrite = problem->Diagonal().Write();
            auto offWrite = problem->OffDiagonal().Write();
            const auto state = stateWrite.View<R::UniformTableRows>();
            const auto b = rhsWrite.View<R::UniformTableRows>();
            const auto diagonal = diagonalWrite.View<R::UniformTableRows>();
            const auto off = offWrite.View();
            for (size_t k = 0; k < domains.size(); ++k)
            {
                const auto &map = maps[local[k]];
                const auto &input = domains[k];
                const auto stateRead = input.state.ReadOwned();
                const auto stateLayout = stateRead.ComponentLayout();
                const auto u = stateLayout.View();
                const auto defectRead = input.defect.ReadOwned();
                const auto defectLayout = defectRead.ComponentLayout();
                const auto defect = defectLayout.View();
                OMP::ForRows(0, index(map.rows.size()), [&](index cell)
                             {
                    const auto row = map.rows[cell];
                    if (row < 0)
                        return;
                    for (index j = 0; j < width; ++j)
                    {
                        state(row, j) = u(cell, j);
                        b(row, j) = input.apply ? defect(cell, j) : 0;
                    }
                    if (!input.apply)
                    {
                        for (index j = 0; j < width * width; ++j)
                            diagonal(row, j) = real(j / width == j % width);
                        for (index j = 0; j < off.BlockNumber(row); ++j)
                            off(row, j).setZero();
                    } });
            }
        }

        template <int N>
        void AddInterfaces(const std::vector<DomainLinearRows> &domains)
        {
            using Matrix = Eigen::Matrix<real, N, N>;
            const auto localRead = means->Owned().Read(), ghostRead = means->Ghost().Read();
            const auto values = localRead.View<R::UniformTableRows>(), ghost = ghostRead.View<R::UniformTableRows>();
            const auto state = [&](index row)
            {
                std::array<real, N> result;
                for (int j = 0; j < N; ++j)
                    result[j] = row < owned ? values(row, j) : ghost(row - owned, j);
                return result;
            };
            auto diagWrite = problem->Diagonal().Write();
            auto offWrite = problem->OffDiagonal().Write();
            const auto diagonal = diagWrite.View<R::UniformTableRows>();
            const auto off = offWrite.View();
            for (size_t k = 0; k < domains.size(); ++k)
            {
                const auto &map = maps[local[k]];
                const auto &input = domains[k];
                if (!input.apply || map.samples.empty())
                    continue;
                const auto read = input.auxiliary.faceSpectralRadius->Read();
                const auto radius = read.View<R::UniformTableRows>();
                for (const auto &s : map.samples)
                {
                    const auto l = state(s.row);
                    auto r = state(s.column);
                    constexpr int first = N == 4 ? 0 : 1;
                    Eigen::Map<Geom::tPoint> vector(r.data() + first);
                    vector = (s.donorToReceiver * vector).eval();
                    Matrix own = Matrix::Zero(), other = Matrix::Zero();
                    if constexpr (N == 4)
                        AddACMSample(input, s, l, r, radius(s.auxiliary, 1), own, other);
                    else
                        AddGasSample(input, s, l, r, radius(s.auxiliary, 0), radius(s.auxiliary, 1), own, other);
                    DNDS_check_throw_info(own.allFinite() && other.allFinite(), "nonfinite rank interface block");
                    for (int j = 0; j < N * N; ++j)
                        diagonal(s.row, j) += own.data()[j];
                    // Chain the donor-axis increment through the same
                    // rotation as the sampled absolute velocity or momentum.
                    other.template middleCols<3>(first) =
                        (other.template middleCols<3>(first) * s.donorToReceiver).eval();
                    off(s.row, s.slot) += other;
                }
            }
        }

        void Scatter(const std::vector<DomainLinearRows> &domains)
        {
            const auto read = solver->Solution().Owned().Read();
            const auto x = read.View<R::UniformTableRows>();
            for (size_t k = 0; k < domains.size(); ++k)
            {
                if (!domains[k].apply)
                    continue;
                auto &map = maps[local[k]];
                auto write = map.increment->WriteOwned();
                const auto layout = write.ComponentLayout();
                const auto target = layout.View();
                OMP::ForRows(0, index(map.rows.size()), [&](index cell)
                             {
                    const auto row = map.rows[cell];
                    for (index j = 0; j < width; ++j)
                        target(cell, j) = row < 0 ? 0 : x(row, j); });
            }
        }
    };

    RankLinearSystem::RankLinearSystem(const SimulationConfig &config, const DomainPlacement &placement,
                                       std::vector<InterfaceDonorRow> rows, real stageTime)
        : _data(std::make_unique<Data>(config, placement, std::move(rows), stageTime)) {}
    RankLinearSystem::~RankLinearSystem() = default;

    LinearWork RankLinearSystem::Work() const
    {
        auto result = _data->solver ? _data->solver->Work() : LinearWork{};
        result.meanBytes = _data->meanBytes;
        return result;
    }

    void RankLinearSystem::UpdateTolerances(const ImplicitLinearSettings &settings)
    {
        auto &linear = _data->controls.linear;
        linear.iterations = settings.iterations;
        linear.relativeTolerance = settings.relativeTolerance;
        linear.absoluteTolerance = settings.absoluteTolerance;
        if (_data->solver)
            _data->solver->UpdateTolerances(settings.iterations, settings.relativeTolerance, settings.absoluteTolerance);
    }

    void RankLinearSystem::Correct(const std::vector<DomainLinearRows> &domains)
    {
        const TimelineScope timeline("Cauchy/RankLinearCorrection");
        auto &data = *_data;
        const auto context = data.placement.ControlContext();
        context->Preflight(domains.size() == data.local.size(), "rank correction membership changed");
        if (!data.solver)
            data.Prepare(domains);
        data.VisitDomains(domains, [&](const DomainLinearRows &input, const DomainMap &map)
                          {
            if (input.assemble)
                input.assemble(*data.problem, JacobianAssemblyMap(input.fv, *data.problem, map.rows.data(), map.slotRows.data())); });
        context->LocalStage([&]
                            { data.FillRows(domains); });
        data.meanHalo->Begin().Wait();
        data.meanBytes += data.problem->Space().GhostRows() * data.problem->Components() * sizeof(real);
        context->LocalStage([&]
                            {
            if (data.width == 4)
                data.AddInterfaces<4>(domains);
            else
                data.AddInterfaces<5>(domains); });
        const auto report = data.solver->Solve(*data.rhs);
        context->Preflight(report.usable, "unusable rank-local correction");
        context->LocalStage([&]
                            { data.Scatter(domains); });
        data.VisitDomains(domains, [&](const DomainLinearRows &input, const DomainMap &map)
                          {
            if (input.apply)
                input.apply(*map.increment, report); });
    }
}
