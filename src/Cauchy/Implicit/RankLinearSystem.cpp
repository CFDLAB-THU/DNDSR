#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "Cauchy/Implicit/CorrectionBatch.hpp"
#include "Cauchy/Implicit/InterfaceLinearization.hpp"
#include "Cauchy/Implicit/RankLinearGeometry.hpp"
#include "Cauchy/Core/NumericalParticipants.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Implicit/ResidentRankAssembly.hpp"
#endif
#include "Cauchy/Implicit/NonlinearIteration.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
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
        // Ordinary columns name compact owner rows. Interface discovery names
        // material leaf rows and must be translated on the donor owner.
        using Address = std::tuple<int, index, index, bool>; // rank, domain, row, material leaf

        struct InterfaceSample
        {
            index row, column, slot, auxiliary;
            InterfaceLinearization geometry;
        };

        struct DomainMap
        {
            std::vector<index> rows;
            std::vector<std::vector<index>> slots;
            std::vector<const index *> slotRows;
            std::vector<InterfaceSample> samples;
            std::optional<EquationDofs> increment;
            std::shared_ptr<const RankLinearGeometry> geometry;
            const Geom::Cartesian::CartesianCellNumbering *numbering = nullptr;

            index NumericalRow(index row, bool leaf) const
            {
                if (leaf && numbering)
                    row = numbering->LeafToCell(row);
                DNDS_check_throw_info(row >= 0 && row < index(rows.size()), "invalid linear donor row");
                return row;
            }
        };

        // Request each remote (domain, owned row) once per receiving rank.
        // The owner can have holes or a different set of local domains.
        R::RowTransferPlan BuildHalo(const DomainPlacement &placement, const std::vector<DomainMap> &maps,
                                     index owned, const std::vector<Address> &ghosts,
                                     const std::shared_ptr<R::CommunicationContext> &transfers)
        {
            const auto context = placement.ControlContext();
            std::vector<std::vector<index>> targets(placement.Size());
            R::Array<index> keys(R::RowLayout::Dense(ghosts.size(), 3));
            {
                auto write = keys.Write();
                auto values = write.View<R::FixedRows<3>>();
                for (index i = 0; i < index(ghosts.size()); ++i)
                {
                    const auto [rank, domain, cell, leaf] = ghosts[i];
                    targets.at(rank).push_back(i);
                    values(i, 0) = domain;
                    values(i, 1) = cell;
                    values(i, 2) = leaf;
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
                const auto rows = read.View<R::FixedRows<3>>();
                for (int peer = 0; peer < placement.Size(); ++peer)
                {
                    receive[peer] = batch.Route().SendRows()[peer];
                    for (index i = batch.ReceiveOffsets()[peer]; i < batch.ReceiveOffsets()[peer + 1]; ++i)
                    {
                        const auto &map = maps.at(rows(i, 0));
                        const index row = map.rows.at(map.NumericalRow(rows(i, 1), rows(i, 2)));
                        DNDS_check_throw_info(row >= 0, "remote linear column names an inactive donor");
                        send[peer].push_back(row);
                    }
                } });
            return R::RowTransferPlan::Known(transfers, owned, index(ghosts.size()), std::move(send), std::move(receive));
        }

        R::TransferBinding Bind(const R::RowTransferPlan &route, Field &field, const NumericalParticipants &participants)
        {
            R::PayloadPlan payload(route, field.Owned().Layout(), field.Ghost().Layout(), R::ElementSchema::Arithmetic<real>());
            if (!participants.UsesCUDA())
                return payload.Bind(field.Owned(), field.Ghost());
            R::TransferOptions options;
            options.provider = participants.Provider();
            return payload.Bind(field.Owned(), field.Ghost(), R::TransferTransport::DevicePacked, options);
        }

        // Cross-domain interpolation is directed. Coarsening alone requires
        // reciprocal owned graph edges. The reverse slot has no writer.
        struct Strengths
        {
            std::map<std::pair<index, index>, real> area, weight;
            std::vector<real> length;

            std::vector<real> Close(std::vector<std::vector<index>> &columns)
            {
                const index n = columns.size();
                for (const auto &[edge, a] : area)
                {
                    const auto [i, j] = edge;
                    if (j >= n)
                    {
                        weight[edge] = a / length[i];
                        continue;
                    }
                    auto value = 2 * a / (length[i] + length[j]);
                    auto &x = weight[edge], &y = weight[{j, i}];
                    x = y = std::max({x, y, value});
                    columns[j].push_back(i);
                }
                std::vector<real> flat;
                for (index i = 0; i < n; ++i)
                {
                    auto &row = columns[i];
                    std::sort(row.begin(), row.end());
                    row.erase(std::unique(row.begin(), row.end()), row.end());
                    for (auto j : row)
                    {
                        const real value = weight.at({i, j});
                        DNDS_check_throw_info(value > 0 && std::isfinite(value), "invalid combined AMG strength");
                        if (j < n)
                        {
                            const auto back = weight.at({j, i});
                            DNDS_check_throw_info(std::abs(value - back) <= 64 * std::numeric_limits<real>::epsilon() * std::max(value, back),
                                                  "missing reciprocal combined strength");
                        }
                        flat.push_back(value);
                    }
                }
                return flat;
            }
        };
    }

    struct RankLinearSystem::Data
    {
        DomainPlacement placement;
        std::shared_ptr<R::CommunicationContext> executionControl, transfers;
        std::shared_ptr<RankExecution> rank;
        CorrectionBatch corrections;
        std::vector<index> local;
        std::vector<DomainMap> maps;
        std::vector<InterfaceDonorRow> donors;
        std::vector<RigidFrame> frames;
        ImplicitSettings controls;
        bool acm, extendedGas;
        bool nccl, overlap, prepared = false;
        std::optional<NumericalParticipants> participants;
#ifdef DNDS_USE_CUDA
        std::unique_ptr<ResidentRankAssembly> resident;
#endif
        index width = 0, owned = 0;
        std::shared_ptr<LinearProblemContext> problem;
        std::optional<Field> rhs, means;
        std::optional<R::TransferBinding> meanHalo;
        uint64_t meanBytes = 0;
        std::optional<LinearSolver> solver;

        Data(const SimulationConfig &config, const DomainPlacement &domains, std::vector<InterfaceDonorRow> input, real time, std::shared_ptr<RankExecution> owner)
            : placement(domains), executionControl(placement.ControlContext()->WithPreflight(config.CheckLocalBatches())), rank(owner ? std::move(owner) : RankExecution::Create(config, domains)), corrections(config, domains, rank), local(domains.LocalDomains()), maps(domains.DomainNumber()),
              donors(std::move(input)), controls(config.Domains().front().settings.implicit),
              acm(config.Domains().front().settings.equation.system == "incompressibleACM"),
              extendedGas(!acm && (config.Domains().front().settings.equation.rans.model != "none" ||
                                   config.Domains().front().settings.equation.eos == "idealGasMixture")),
              nccl(config.Domains().front().settings.execution.communication == "nccl"),
              overlap(config.Domains().front().settings.execution.overlap)
        {
            controls.collectiveChecks = config.CheckLocalBatches();
            transfers = placement.ControlContext()->WithPreflight(config.CheckTransferBatches());
            for (const auto &domain : config.Domains())
                frames.push_back(RigidMotion(domain.settings.motion, domain.settings.mesh.dimension).At(time));
        }

        void Prepare(const std::vector<DomainLinearRows> &domains)
        {
            const auto context = placement.ControlContext();
            // Mixture width is known only after the mechanism is loaded.
            // Nonmembers contribute zero, including empty simulation ranks.
            width = MPI::AllreduceValue<MPI::Reduction::Max>(
                domains.empty() ? index(0) : domains.front().state.ComponentNumber(), placement.Control());
            DNDS_check_throw_info(acm ? width >= 4 && width <= 6 : width >= 5, "invalid coupled equation width");
            std::vector<Address> ghosts;
            std::vector<std::vector<index>> columns;
            std::vector<index> core;
            const bool amgx = controls.linear.method == "amgx";
            const auto device = domains.empty() ? R::Device::Host() : domains.front().state.Device();
            participants.emplace(transfers, domains.empty() ? std::nullopt : std::optional<R::Device>{device}, nccl);
            corrections.Bind(*participants);
            Strengths strengths;
            std::vector<real> weights;
            context->LocalStage([&]
                                {
                for (size_t k = 0; k < domains.size(); ++k)
                {
                    auto &map = maps.at(local[k]);
                    const auto &input = domains[k];
                    DNDS_check_throw_info(input.state.ComponentNumber() == width,
                                          "incompatible rank-local domain matrix");
                    const auto &metrics = input.fv.Metrics();
                    if (input.fv.Metrics().IsCartesian())
                        map.numbering = &input.fv.Metrics().CartesianNumbering();
                    if(!map.geometry)
                    {
                        DNDS_check_throw_info(device==R::Device::Host(),"missing pre-placement rank geometry");
                        map.geometry=std::make_shared<const RankLinearGeometry>(input.fv);
                    }
                    map.rows.assign(metrics.NumCell(), -1);
                    for (index i=0;i<metrics.NumCell();++i)
                        if(map.geometry->active.at(i))
                        {
                            map.rows[i]=owned++;
                            if(amgx) strengths.length.push_back(map.geometry->length.at(i));
                        }
                    map.increment.emplace(EquationDofOperations::NewVector(input.state));
                }
                columns.resize(owned);
                std::map<Address, index> remote;
                const auto column = [&](int rank, index domain, index cell, bool leaf)
                {
                    DNDS_check_throw_info(rank >= 0 && rank < placement.Size(), "invalid linear donor rank");
                    if (rank == placement.Rank())
                    {
                        const auto &map = maps.at(domain);
                        const auto row = map.rows.at(map.NumericalRow(cell, leaf));
                        DNDS_check_throw_info(row >= 0, "linear column names an inactive local cell");
                        return row;
                    }
                    const Address key{rank, domain, cell, leaf};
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
                            other = column(placement.SimulationRank(domain, owner), domain, source, false);
                        }
                        columns[row] = map.slots[cell];
                        if (amgx)
                            for (size_t k=0;k<columns[row].size();++k)
                                strengths.weight[{row,columns[row][k]}]=map.geometry->conductance.at(cell).at(k);
                    }
                    if (!fv.HasInterfaces())
                        continue;
                    const bool center = fv.Settings().numerics.reconstruction != "variational";
                    const auto points = center ? fv.BoundaryFaces() : fv.BoundaryPoints();
                    std::vector<bool> assigned(points.size());
                        for (const auto &edge : donors)
                        {
                            if (edge.receiver != domain || edge.center != center)
                                continue;
                            const auto &p = points.at(edge.packetRow);
                            DNDS_check_throw_info(p.interface && !assigned[edge.packetRow], "duplicate or invalid receiver linearization");
                            assigned[edge.packetRow] = true;
                            const auto row = map.rows.at(p.cell);
                            const auto target = column(edge.donorRank, edge.donor, edge.donorOwnedCell, true);
                            const auto &sample=map.geometry->samples.at(edge.packetRow);
                            DNDS_check_throw_info(row >= 0 && target != row && sample.auxiliary>=0,
                                                  "invalid active interface face");
                            const real weight = sample.flux;
                            if(amgx) strengths.area[{row,target}]+=sample.aggregation;
                            columns[row].push_back(target);
                            const auto &receiver = frames[domain];
                            const auto grid = receiver.GridVelocity(p.point);
                            map.samples.push_back({row, target, -1, sample.auxiliary,
                                                   {p.normal, weight, grid, receiver.pose.rotation.transpose() * frames[edge.donor].pose.rotation}});
                        }
                    for (size_t i = 0; i < points.size(); ++i)
                        DNDS_check_throw_info(points[i].interface == assigned[i], "missing interface derivative row");
                }
                if(amgx)
                {
                    weights=strengths.Close(columns);
                    DNDS_check_throw_info(uint64_t(weights.size()+owned)<=uint64_t(INT32_MAX)/(width*width),"combined AmgX matrix exceeds int32");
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
                    map.geometry.reset();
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
            auto halo = participants->Compact(BuildHalo(placement, maps, owned, ghosts, transfers));
            LinearExecution execution{overlap, controls.collectiveChecks};
            execution.streams = LinearExecution::Streams{rank->Compute(), rank->Communication()};
            context->LocalStage([&]
                                {
                                    if (!halo)
                                        return;
                                    Algebra::DofSpace space(participants->Context(), owned, ghosts.size(), "Cauchy combined active cells");
                                    problem = std::make_shared<LinearProblemContext>(space, width, std::move(columns), std::move(core),
                                                                                     DiagonalStorage::Block, OffDiagonalStorage::Assembled, device, LinearSweepPartitions{},
                                                                                     NonlinearDetail::ResolveMatrixStorage(controls.linear));
                                    rhs.emplace(space, width, 0, device);
                                    means.emplace(space, width, 0, device);
#ifdef DNDS_USE_CUDA
                                    if (participants->UsesCUDA())
                                    {
                                        resident = std::make_unique<ResidentRankAssembly>(device, domains.size(), owned, width, rank);
                                        if (amgx)
                                        {
                                            R::Array<real> host(R::RowLayout::Dense(weights.size(), 1));
                                            if (!weights.empty())
                                            {
                                                auto write = host.Write();
                                                std::copy(weights.begin(), weights.end(), write.BorrowData());
                                            }
                                            problem->SetGeometricWeights(host.To(device, resident->Context()));
                                        }
                                        for (size_t k = 0; k < domains.size(); ++k)
                                        {
                                            const auto &map = maps[local[k]];
                                            std::vector<CUDA::Combined::Sample> samples;
                                            for (const auto &s : map.samples)
                                                samples.push_back({s.row, s.column, s.slot, s.auxiliary, s.geometry.Metric()});
                                            resident->Place(k, map.rows, map.slots, std::move(samples), domains[k]);
                                        }
                                    }
#endif
                                });
            std::exception_ptr bindingFailure;
            if (halo)
                try
                {
#ifdef DNDS_USE_CUDA
                    if (resident)
                        execution = resident->Execution(*participants, overlap, controls.collectiveChecks);
#endif
                    meanHalo.emplace(Bind(*halo, *means, *participants));
                    solver.emplace(problem, *rhs, [&](Field &field)
                                   { return Bind(*halo, field, *participants); }, NonlinearDetail::ResolveLinear(controls), execution);
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("combined solver binding failed");
                    bindingFailure = std::current_exception();
                }
            context->LocalStage([&]
                                { if (bindingFailure) std::rethrow_exception(bindingFailure); },
                                "combined solver binding failed on another rank");
            prepared = true;
            donors = {};
        }

        // One admission for a complete local pass. Row callbacks must not
        // start communication, even on members with no numerical rows.
        template <class F>
        void VisitDomains(const std::vector<DomainLinearRows> &domains, F &&visit)
        {
            executionControl->LocalStage([&]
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
                    const auto [own, other] = s.geometry.Evaluate<N>(
                        input.fv, state(s.row), state(s.column), input.residualScale,
                        radius(s.auxiliary, 0), radius(s.auxiliary, 1), input.settings.roeDissipation);
                    for (int j = 0; j < N * N; ++j)
                        diagonal(s.row, j) += own.data()[j];
                    off(s.row, s.slot) += other;
                }
            }
        }

        void AddExtendedGasInterfaces(const std::vector<DomainLinearRows> &domains)
        {
            const auto localRead = means->Owned().Read(), ghostRead = means->Ghost().Read();
            const auto values = localRead.View<R::UniformTableRows>(), ghost = ghostRead.View<R::UniformTableRows>();
            auto diagWrite = problem->Diagonal().Write();
            auto offWrite = problem->OffDiagonal().Write();
            const auto diagonal = diagWrite.View<R::UniformTableRows>();
            const auto off = offWrite.View();
            std::vector<real> donor(width);
            Eigen::MatrixXd block(width, width);
            for (size_t k = 0; k < domains.size(); ++k)
            {
                const auto &map = maps[local[k]];
                const auto &input = domains[k];
                if (!input.apply || map.samples.empty())
                    continue;
                const auto &equation = input.fv.Equation();
                const auto independent = equation.HasMixture() ? int(equation.Mixture().SpeciesNumber()) - 1 : 0;
                auto evaluator = equation.MakePointEvaluator(
                    input.workers ? input.workers->Acquire() : Physics::Chemistry::ChemicalWorkerPool::Lease{}, {false, false, true});
                const auto read = input.auxiliary.faceSpectralRadius->Read();
                const auto radius = read.View<R::UniformTableRows>();
                for (const auto &s : map.samples)
                {
                    for (index j = 0; j < width; ++j)
                        donor[j] = s.column < owned ? values(s.column, j) : ghost(s.column - owned, j);
                    const auto lambda = radius(s.auxiliary, 0) + radius(s.auxiliary, 1);
                    s.geometry.CompressibleDonor(evaluator, independent, donor, input.residualScale, lambda, block);
                    const real factor = .5 * input.residualScale * s.geometry.measure * lambda;
                    for (index j = 0; j < width; ++j)
                        diagonal(s.row, (width + 1) * j) += factor;
                    off(s.row, s.slot) += block;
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
                                       std::vector<InterfaceDonorRow> rows, real stageTime, std::shared_ptr<RankExecution> rank)
        : _data(std::make_unique<Data>(config, placement, std::move(rows), stageTime, std::move(rank))) {}
    RankLinearSystem::~RankLinearSystem() = default;
    void RankLinearSystem::SetGeometry(index domain, std::shared_ptr<const RankLinearGeometry> geometry)
    {
        DNDS_check_throw_info(!_data->prepared && geometry, "rank geometry must precede graph publication");
        _data->maps.at(domain).geometry = std::move(geometry);
    }

    std::unique_ptr<RankLinearSystem> RankLinearSystem::WithDonors(
        const SimulationConfig &config, std::vector<InterfaceDonorRow> donors, real time) const
    {
        auto next = std::make_unique<RankLinearSystem>(config, _data->placement, std::move(donors), time, _data->rank);
        next->UpdateTolerances(_data->controls.linear);
        return next;
    }

    void RankLinearSystem::SetEndpoint(const SimulationConfig &config, std::vector<InterfaceDonorRow> donors, real time)
    {
        _endpoint = std::make_unique<Data>(config, _data->placement, std::move(donors), time, _data->rank);
        UpdateTolerances(_data->controls.linear);
    }

    LinearWork RankLinearSystem::Work() const
    {
        auto result = _data->solver ? _data->solver->Work() : LinearWork{};
        result.meanBytes = _data->meanBytes;
        if (_endpoint && _endpoint->solver)
        {
            const auto second = _endpoint->solver->Work();
            result.haloRows += second.haloRows;
            result.matrixBytes += second.matrixBytes;
            result.iluBytes += second.iluBytes;
            result.solves += second.solves;
            result.iterations += second.iterations;
            result.incrementBytes += second.incrementBytes;
            result.meanBytes += _endpoint->meanBytes;
        }
        return result;
    }

    void RankLinearSystem::UpdateTolerances(const ImplicitLinearSettings &settings)
    {
        for (auto *data : {_data.get(), _endpoint.get()})
            if (data)
            {
                auto &linear = data->controls.linear;
                linear.iterations = settings.iterations;
                linear.relativeTolerance = settings.relativeTolerance;
                linear.absoluteTolerance = settings.absoluteTolerance;
                if (data->solver)
                    data->solver->UpdateTolerances(settings.iterations, settings.relativeTolerance, settings.absoluteTolerance);
            }
    }

    void RankLinearSystem::Correct(const std::vector<DomainLinearRows> &domains, int coupledStage)
    {
        const TimelineScope timeline("Cauchy/RankLinearCorrection");
        DNDS_check_throw_info(coupledStage == 0 || coupledStage == 1, "invalid rank correction stage");
        auto &data = coupledStage == 1 && _endpoint ? *_endpoint : *_data;
        const auto &context = data.executionControl;
        context->Preflight(domains.size() == data.local.size(), "rank correction membership changed");
        if (!data.prepared)
            data.Prepare(domains);
        // The limiter can scale the defect. Gather its final version on
        // both CPU and CUDA before using it as the coupled linear RHS.
        data.corrections.Forecast(domains);
#ifdef DNDS_USE_CUDA
        context->LocalStage([&]
                            {
            if(data.resident) data.resident->Gather(domains,*data.means,*data.rhs,*data.problem); });
#endif
        data.VisitDomains(domains, [&](const DomainLinearRows &input, const DomainMap &map)
                          {
            if(!input.assemble) return;
            const index *rows=map.rows.data();
            const index *const *slots=map.slotRows.data();
#ifdef DNDS_USE_CUDA
            if (data.resident)
            {
                const auto k=&input-domains.data();
                rows=data.resident->Rows(k);
                slots=data.resident->Slots(k);
            }
#endif
            input.assemble(*data.problem,JacobianAssemblyMap(input.fv,*data.problem,rows,slots)); });
        R::StreamEvent ready;
        std::vector<const R::TransferBinding *> means;
        context->LocalStage([&]
                            {
            if (!data.participants->UsesCUDA())
                data.FillRows(domains);
            if (data.meanHalo)
                means.push_back(&*data.meanHalo);
            ready = data.rank->Compute().Record(); });
        // Idle CUDA control ranks join admission with no local payload.
        auto posted = R::TransferBatch::SubmitAfter(*data.transfers, data.rank->Engine(), data.rank->Communication(),
                                                    std::move(ready), means);
#ifdef DNDS_USE_CUDA
        std::exception_ptr assemblyFailure;
        if (data.resident)
            try
            {
                data.resident->Accumulate(domains, *data.means, *data.problem, false);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("local interface accumulation failed");
                assemblyFailure = std::current_exception();
            }
#endif
        // Retire the accepted transfer even when a local kernel launch failed.
        try
        {
            for (auto &operation : posted)
                if (data.participants->UsesCUDA())
                    operation.EnqueueWait(data.rank->Compute());
                else
                    operation.Wait();
        }
        catch (...)
        {
            MPI::AbortCaught(data.transfers->Communicator(), "combined mean exchange failed after posting");
        }
        if (data.problem)
            data.meanBytes += data.problem->Space().GhostRows() * data.problem->Components() * sizeof(real);
        context->LocalStage([&]
                            {
            if (!data.solver) return;
#ifdef DNDS_USE_CUDA
            if (assemblyFailure) std::rethrow_exception(assemblyFailure);
            if (data.resident)
            {
                data.resident->Accumulate(domains,*data.means,*data.problem,true);
                data.resident->Check();
                return;
            }
#endif
            if (data.extendedGas)
                data.AddExtendedGasInterfaces(domains);
            else if (data.width == 6)
                data.AddInterfaces<6>(domains);
            else if (data.width == 4)
                data.AddInterfaces<4>(domains);
            else
                data.AddInterfaces<5>(domains); });
        Linear::LinearIterationReport report;
        std::exception_ptr failure;
        if (data.solver)
            try
            {
                report = data.solver->SolveCombined(*data.rhs, data.rank, data.participants->Context());
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("combined linear solve failed");
                if (!context->ChecksCollectivePreflight())
                    MPI::AbortCaught(context->Communicator(), "unchecked combined linear solve failed");
                failure = std::current_exception();
            }
        // As in the independent driver, only rejoin control-only ranks
        // after participant completion. Usability is a required decision.
        data.placement.ControlContext()->LocalStage([&]
                                                    {
            if (failure) std::rethrow_exception(failure);
            DNDS_check_throw_info(!data.solver || report.usable, "unusable rank-local correction"); },
                                                    "unusable rank-local correction");
        context->LocalStage([&]
                            {
            if (!data.solver) return;
#ifdef DNDS_USE_CUDA
            if (data.resident)
            {
                const auto solution=data.solver->Solution();
                for(size_t k=0;k<domains.size();++k)
                    if(domains[k].apply)
                        data.resident->Scatter(k,solution,*data.maps[data.local[k]].increment,domains[k].stream);
                return;
            }
#endif
            data.Scatter(domains); });
        std::vector<const EquationDofs *> increments;
        for (auto d : data.local)
        {
            const auto &increment = data.maps[d].increment;
            increments.push_back(increment ? &*increment : nullptr);
        }
        data.corrections.Apply(domains, increments);
        data.VisitDomains(domains, [&](const DomainLinearRows &input, const DomainMap &map)
                          {
            if (input.apply)
                input.apply(*map.increment, report); });
    }
}
