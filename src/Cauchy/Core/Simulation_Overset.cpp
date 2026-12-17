#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/ConnectedPressureGauge.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "CFV/Plans/DistributedInterfaceSamplingPlan.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <numeric>

namespace DNDS::Cauchy
{
    namespace
    {
        using Array = Runtime::Array<real>;
        using Domains = std::vector<std::unique_ptr<Domain>>;

        // An old accepted halo and its reconstruction live independently
        // of both the solver's trial slot and the replacement domains.
        struct AcceptedDonor
        {
            EquationDofs state;
            std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction;
            std::shared_ptr<FiniteVolume::Workspace> workspace;
            std::optional<InterfaceDonorPublication> publication;
        };

        Array Sample(const Geom::DistributedDonorPointRoute &route, const Domain *domain,
                     const std::optional<AcceptedDonor> &donor, const std::vector<index> &widths)
        {
            std::optional<CFV::FiniteVolumePlan> metrics;
            std::optional<CFV::VariationalReconstructionPlan> reconstruction;
            route.Context()->LocalStage([&]
                                        {
                if (domain)
                {
                    const auto &fv = domain->Discretization();
                    metrics = fv.Metrics();
                    if (const auto polynomial = fv.PolynomialReconstruction())
                        reconstruction = *polynomial;
                    donor->publication->Validate();
                } });
            const CFV::DistributedInterfaceSamplingPlan plan(std::move(metrics), std::move(reconstruction), route);
            Array samples(Runtime::RowLayout::Dense(route.Size(), std::accumulate(widths.begin(), widths.end(), index(0))));
            index first = 0;
            for (index f = 0; f < index(widths.size()); ++f)
            {
                std::optional<CFV::DonorInputs> inputs;
                route.Context()->LocalStage([&]
                                            { if (domain) inputs.emplace(donor->publication->SamplingInputs(f)); });
                auto work = plan.BuildWorkspace(widths[f]);
                if (widths.size() == 1)
                    plan.EvaluateCoupled(inputs, work, samples);
                else
                {
                    Array part(Runtime::RowLayout::Dense(route.Size(), widths[f]));
                    plan.EvaluateCoupled(inputs, work, part);
                    const auto read = part.Read();
                    auto write = samples.Write();
                    for (index row = 0; row < route.Size(); ++row)
                        for (index j = 0; j < widths[f]; ++j)
                            write.View()(row, first + j) = read.View()(row, j);
                }
                first += widths[f];
            }
            return samples;
        }

        // Check and transfer whole logical states, including all independent
        // species and turbulence variables. No partial field is admissible alone.
        Array Means(const EquationDofs &state)
        {
            if (state.PhysicalFieldNumber() == 1)
                return state.PhysicalField(0).Owned();
            const auto read = state.ReadOwned();
            const auto layout = read.ComponentLayout();
            const auto values = layout.View();
            Array result(Runtime::RowLayout::Dense(state.Space().OwnedRows(), state.ComponentNumber()));
            auto write = result.Write();
            const auto out = write.View();
            for (index row = 0; row < result.RowCount(); ++row)
                for (index j = 0; j < state.ComponentNumber(); ++j)
                    out(row, j) = values(row, j);
            return result;
        }

        std::vector<std::vector<index>> FieldWidths(const Domains &domains, const DomainPlacement &placement)
        {
            std::vector<std::vector<index>> result(domains.size());
            for (index i = 0; i < index(domains.size()); ++i)
            {
                auto &widths = result[i];
                const auto root = placement.Group(i).ranks.front();
                index count = placement.Rank() == root ? domains[i]->Dofs().PhysicalFieldNumber() : 0;
                MPI_Bcast(&count, 1, MPI_INT64_T, root, placement.Control());
                widths.resize(count);
                if (placement.Rank() == root)
                    for (index f = 0; f < count; ++f)
                        widths[f] = index(domains[i]->Dofs().PhysicalField(f).Width());
                MPI_Bcast(widths.data(), int(count), MPI_INT64_T, root, placement.Control());
            }
            placement.ControlContext()->LocalStage([&]
                                                   {
                const auto total = std::accumulate(result.front().begin(), result.front().end(), index(0));
                for (auto i : placement.LocalDomains())
                {
                    const auto &state = domains[i]->Dofs();
                    const auto &widths = result[i];
                    DNDS_check_throw_info(state.PhysicalFieldNumber() == index(widths.size()) && state.ComponentNumber() == total,
                                          "inconsistent overset transfer schema");
                    // Domain construction uses either one field or one per block, in schema order.
                    index first = 0;
                    for (index b = 0; b < state.BlockNumber(); ++b)
                    {
                        const auto location = state.LocateBlock(b);
                        const auto field = location.physicalField;
                        DNDS_check_throw_info(index(state.PhysicalField(field).Width()) == widths.at(field) &&
                                                  std::accumulate(widths.begin(), widths.begin() + field, location.firstComponent) == first,
                                              "overset transfer requires schema-ordered fields");
                        first += location.componentNumber;
                    }
                } });
            return result;
        }
    }

    real Simulation::PreparePhysicalInterval()
    {
        DNDS_check_throw_info(!_awaitingOversetRestart, "restore accepted overset fields before scheduling");
        if (!_tree || !_config.TreeOverset()->motionInterval)
            return std::numeric_limits<real>::infinity();
        const real eps = 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(_time));
        if (std::abs(_time - _tree->EndTime()) <= eps)
        {
            OversetUpdateRequest request;
            _placement.ControlContext()->LocalStage([&]
                                                    { request = ConfiguredOversetUpdate(_config, _time, _overset.epoch + 2); });
            UpdateTreeOverset(request);
        }
        const real remaining = _tree->EndTime() - _time;
        DNDS_check_throw_info(remaining > eps, "overset interval does not advance the accepted clock");
        return remaining;
    }

    void Simulation::UpdateTreeOverset(const OversetUpdateRequest &request)
    {
        const auto control = _placement.Control();
        MPI::LocalStage(MPIInfo(control), [&]
                        {
            DNDS_check_throw_info(_tree && !_awaitingOversetRestart && !_activeSessions && !_pendingRedistribution && _interfaces,
                                  "overset reassembly requires an idle TreeOverset simulation");
            DNDS_check_throw_info(!_config.TreeOverset()->motionInterval ||
                                  std::abs(_tree->EndTime() - _time) <= 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(_time)),
                                  "moving overset updates require an accepted interval endpoint");
            DNDS_check_throw_info(_config.Time().method != "bdf2" && _config.Interfaces().empty() &&
                                  _config.TreeOverset()->foreground.size() + 1 == _domains.size(),
                                  "overset reassembly requires one complete group without multistep history or extra surface connections");
            for (const auto &domain : _domains)
                if (domain)
                {
                    domain->RequireAcceptedClock(_time, _step);
                    DNDS_check_throw_info(!domain->_stepClaim && !domain->_state.internalResume && !domain->_statistics,
                                          "finish internal steps and disable fixed-mesh statistics before reassembly");
                    domain->_execution.Synchronize();
                } });
        Geom::Setup::AgreeControl(_placement.ControlContext(), std::array<uint64_t, 8>{
                                                                   request.preserveWarmStart,
                                                                   request.reconstruct, request.allowConstantFallback, request.refreshReconstruction,
                                                                   bool(request.size), bool(request.partition), request.localRowSeed, request.verifyInitialRate});
        const auto widths = FieldWidths(_domains, _placement);
        const bool acm = _config.Domains().front().settings.equation.system == "incompressibleACM";
        const auto width = std::accumulate(widths.front().begin(), widths.front().end(), index(0));
        const auto &group = *_config.TreeOverset();
        const auto &bg = std::find_if(_config.Domains().begin(), _config.Domains().end(),
                                      [&](const auto &d)
                                      { return d.placement.name == group.background; })
                             ->settings.numerics;
        DNDS_check_throw_info(!request.size || !request.reconstruct || group.transferOrder >= 2 ||
                                  bg.reconstruction != "variational" || bg.cfv.maxOrder < 2,
                              "Cartesian polynomial refinement needs at least two Gauss points per direction");
        int validSource = 1;
        for (auto i : _placement.LocalDomains())
            validSource &= int(_domains[i]->Admissible(_domains[i]->Dofs()));
        MPI_Allreduce(MPI_IN_PLACE, &validSource, 1, MPI_INT, MPI_MIN, control);
        DNDS_check_throw_info(validSource, "inadmissible accepted overset means");
        Domains replacement(_domains.size());
        std::unique_ptr<InterfaceCoupling> interfaces;
        std::unique_ptr<RankLinearSystem> linear;
        std::unique_ptr<ConnectedPressureGauge> gauge;
        OversetDiagnostics diagnostics;
        _tree->Update(_config, _placement, request, diagnostics, _time,
                      [&](const std::vector<index> &ids, const OversetTransfer &transfer,
                          OversetSources &&sources, std::vector<VolumeConnection> &&volume)
                      {
                          const auto start = MPI_Wtime();
                          std::vector<std::optional<AcceptedDonor>> donors(_domains.size());
                          for (auto i : _placement.LocalDomains())
                          {
                              auto &old = *_domains[i];
                              const auto &config = _config.Domains()[i];
                              auto &next = replacement[i] = std::make_unique<Domain>(
                                  config.placement.name, std::move(sources[i].value()), config.settings, _config.Time());
                              next->InheritAcceptedControls(old);
                              if (!request.reconstruct)
                                  continue;
                              const auto &fv = old.Discretization();
                              auto &execution = old._execution;
                              auto &donor = donors[i].emplace(AcceptedDonor{EquationDofOperations::NewVector(old.Dofs()), {}, {}, {}});
                              EquationDofOperations::Copy(execution.Engine(), execution.ComputeStream(), donor.state, old.Dofs());
                              execution.Synchronize();
                              donor.reconstruction = fv.BuildReconstructionState(donor.state);
                              if (fv.PolynomialReconstruction())
                                  fv.CopyReconstructionState(*donor.reconstruction, *old._state.reconstruction, execution.ComputeStream());
                              donor.workspace = fv.BuildWorkspace(donor.state, old.ChemicalWorkers());
                              if (const auto &input = execution.interfaces->active)
                                  fv.SetBoundaryInputs(*donor.workspace, *input);
                              fv.Execute(donor.state, *donor.reconstruction, *donor.workspace, execution.Context(),
                                         FiniteVolumeEvaluation::Reconstruction(_time));
                              execution.Synchronize();
                              donor.publication.emplace(fv.PublishInterfaceDonor(donor.state, *donor.reconstruction, *donor.workspace, true));
                          }
                          const auto moved = MPI_Wtime();
                          diagnostics.domainSeconds = moved - start;
                          const auto apply = [&](const auto &plan, bool reconstruct)
                          {
                              {
                                  std::vector<std::optional<Array>> values(ids.size());
                                  _placement.ControlContext()->LocalStage([&]
                                                                          {
                                      for (size_t d = 0; d < ids.size(); ++d)
                                          if (const auto &old = _domains[ids[d]])
                                              values[d] = Means(old->Dofs()); });
                                  typename std::decay_t<decltype(plan)>::Evaluator evaluate;
                                  if (reconstruct)
                                      evaluate = [&](size_t d, const auto &route)
                                      { return Sample(route, _domains[ids[d]].get(), donors[ids[d]], widths[ids[d]]); };
                                  typename std::decay_t<decltype(plan)>::Transform transform;
                                  if (_config.TreeOverset()->motionInterval)
                                  {
                                      std::vector<RigidFrame> frames;
                                      for (auto id : ids)
                                      {
                                          const auto &s = _config.Domains()[id].settings;
                                          frames.push_back(RigidMotion(s.motion, s.mesh.dimension).At(_time));
                                      }
                                      transform = [frames = std::move(frames), offset = acm ? 0 : 1](size_t donor, size_t receiver, real *values)
                                      {
                                          auto v = values + offset;
                                          const auto local = frames[receiver].LocalVector(frames[donor].WorldVector({v[0], v[1], v[2]}));
                                          std::copy(local.begin(), local.end(), v);
                                      };
                                  }
                                  const auto result = plan.TryApply(values, width, evaluate, transform,
                                                                    [&](size_t receiver, const real *row)
                                                                    {
                                                                        const auto &target = *replacement[ids[receiver]];
                                                                        const bool valid = target._problem.admissibility->View().Admissible(row);
                                                                        diagnostics.rejectedSamples += !valid;
                                                                        return valid;
                                                                    });
                                  if (!result)
                                      return false;
                                  MPI::LocalStage(MPIInfo(control), [&]
                                                  {
                        for (size_t d = 0; d < ids.size(); ++d)
                            if (auto &next = replacement[ids[d]])
                            {
                                auto &state = next->Dofs();
                                const auto &active = plan.Active(d);
                                DNDS_check_throw_info(state.Space().OwnedRows() == index(active.size()) &&
                                                      state.ComponentNumber() == width, "replacement mean field schema mismatch");
                                const auto read = result->at(d).Read();
                                auto write = state.WriteOwned();
                                const auto layout = write.ComponentLayout();
                                const auto out = layout.View();
                                for (index row = 0; row < index(active.size()); ++row)
                                    if (active[row])
                                        for (index col = 0; col < width; ++col)
                                            out(row, col) = read.View()(row, col);
                            } });
                              }
                              int valid = 1;
                              for (auto &next : replacement)
                                  if (next)
                                      valid &= int(next->Admissible(next->Dofs()));
                              MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, control);
                              return bool(valid);
                          };
                          std::visit([&](const auto &plan)
                                     {
                _placement.ControlContext()->LocalStage([&]
                {
                    for (size_t d = 0; d < ids.size(); ++d)
                        if (!plan.MaterialVolumes(d).empty())
                        {
                            const auto geometry = replacement.at(ids[d])->Discretization().Metrics().AcquireRead();
                            geometry.VisitCells([&](const auto &view)
                            {
                                for (const auto &[row, volume] : plan.MaterialVolumes(d))
                                {
                                    const auto metric = view.GetCellVol(row);
                                    const auto error = std::abs(metric-volume) / volume;
                                    DNDS_check_throw_info(view.IsActive(row) && error < 1e-10,
                                                          "material activation quadrature and FV volume disagree");
                                    diagnostics.materialVolumeError = std::max(diagnostics.materialVolumeError, error);
                                }
                            });
                        }
                });
                if (!apply(plan, request.reconstruct))
                {
                    // A common zero slope preserves every complete family.
                    // Never clip individual children independently.
                    DNDS_check_throw_info(request.reconstruct && request.allowConstantFallback && apply(plan, false),
                                          "inadmissible transferred point or mean");
                    diagnostics.constantFallback = true;
                }
                if (_pressureGauge && _pressureGauge->Enabled())
                {
                    std::vector<std::optional<Runtime::Array<index>>> source(ids.size());
                    for (size_t d=0;d<ids.size();++d)
                        if (const auto &old=_domains[ids[d]]) source[d]=old->_state.pressureComponents;
                    auto labels=plan.TransferLabels(source,4);
                    for (size_t d=0;d<ids.size();++d)
                        if (auto &next=replacement[ids[d]]) next->_state.pressureComponents=std::move(labels[d]);
                }
                diagnostics.retainedWarmStart=request.preserveWarmStart && plan.SameSupports();
                if (diagnostics.retainedWarmStart)
                    for (size_t d = 0; d < ids.size(); ++d)
                    {
                        const auto i = ids[d];
                        if (_config.Domains()[i].settings.numerics.reconstruction != "variational")
                            continue;
                        const auto &old = _domains[i];
                        const auto &next = replacement[i];
                        const auto root = _placement.Group(i).ranks.front();
                        const EquationDofs *guess = nullptr;
                        std::optional<EquationDofs> warm;
                        std::optional<Array> history;
                        if (old)
                        {
                            const auto &fv = old->Discretization();
                            guess = &fv.ReconstructionGuess(*old->_state.reconstruction);
                            history = fv.LimitedVRHistory(*old->_state.reconstruction);
                            warm.emplace(EquationDofOperations::NewVector(next->Discretization().ReconstructionGuess(*next->_state.reconstruction)));
                        }
                        const auto copy = [&](const std::optional<Array> &array)
                        {
                            index width = array ? index(array->Layout().Width()) : 0;
                            MPI_Bcast(&width, 1, MPI_INT64_T, root, control);
                            return width ? std::optional<Array>(plan.CopyCompatible(d, array, width)) : std::nullopt;
                        };
                        for (index f = 0; f < index(widths[i].size()); ++f)
                        {
                            const auto values = copy(guess ? std::optional<Array>(guess->PhysicalField(f).Owned()) : std::nullopt);
                            if (warm)
                            {
                                auto write = warm->PhysicalField(f).Owned().Write();
                                const auto read = values->Read();
                                for (index row = 0; row < values->RowCount(); ++row)
                                    for (index k = 0; k < index(values->Layout().Width()); ++k)
                                        write.View()(row, k) = read.View()(row, k);
                            }
                        }
                        const auto previous = copy(history);
                        if (next)
                            next->Discretization().RestoreReconstructionGuess(*next->_state.reconstruction, *warm,
                                previous ? OptionalRef<const Array>(*previous) : OptionalRef<const Array>{});
                    } }, transfer);
                          for (auto &next : replacement)
                              if (next)
                              {
                                  auto &execution = next->_execution;
                                  EquationDofOperations::Copy(execution.Engine(), execution.ComputeStream(), next->_state.trial, next->Dofs());
                                  execution.Synchronize();
                              }
                          const auto bound = MPI_Wtime();
                          diagnostics.transferSeconds = bound - moved;
                          BindCoupling(replacement, std::move(volume), interfaces, gauge, linear, diagnostics, &request);
                          diagnostics.couplingSeconds = MPI_Wtime() - bound;
                      });
        _domains.swap(replacement);
        _interfaces.swap(interfaces);
        _pressureGauge.swap(gauge);
        _rankLinear.swap(linear);
        _overset = std::move(diagnostics);
    }
}
