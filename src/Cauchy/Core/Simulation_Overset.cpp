#include "Cauchy/Core/DomainInitialization.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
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

        /// Supply local donor values. The transfer plan batches the return
        /// routes for every source and copies material rows in the same call.
        Array Sample(const Geom::DistributedDonorPointRoute &route, const Domain *domain,
                     const std::optional<AcceptedDonor> &donor, const std::vector<index> &widths, RankExecution &rank)
        {
            std::optional<CFV::FiniteVolumePlan> metrics;
            std::optional<CFV::VariationalReconstructionPlan> reconstruction;
            if (domain)
            {
                const auto &fv = domain->Discretization();
                metrics = fv.Metrics();
                if (const auto polynomial = fv.PolynomialReconstruction())
                    reconstruction = *polynomial;
                donor->publication->Validate();
            }
            const auto plan = CFV::DistributedInterfaceSamplingPlan::Local(std::move(metrics), std::move(reconstruction), route);
            std::vector<CFV::DistributedSamplingWorkspace> fields;
            fields.reserve(widths.size());
            for (index f = 0; f < index(widths.size()); ++f)
            {
                std::optional<CFV::DonorInputs> inputs;
                if (domain)
                    inputs.emplace(donor->publication->SamplingInputs(f));
                fields.push_back(plan.BuildWorkspace(widths[f]));
                plan.EvaluateDonors(rank.Engine(), rank.Compute(), inputs, fields.back());
            }
            rank.Compute().Record().WaitHost();
            if (fields.size() == 1)
                return fields.front().donorValues;
            Array samples(Runtime::RowLayout::Dense(route.DonorQueryCells().RowCount(),
                                                    std::accumulate(widths.begin(), widths.end(), index(0))));
            auto write = samples.Write();
            index first = 0;
            for (size_t f = 0; f < fields.size(); ++f)
            {
                const auto read = fields[f].donorValues.Read();
                for (index row = 0; row < samples.RowCount(); ++row)
                    for (index j = 0; j < widths[f]; ++j)
                        write.View()(row, first + j) = read.View()(row, j);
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
            // Exactly one writer per domain, including disjoint placements.
            // Preserve each domain's block layout and validate every member
            // against that domain's root after both control arrays arrive.
            std::vector<index> counts(domains.size());
            for (auto i : placement.LocalDomains())
                if (placement.DomainRank(i) == 0)
                    counts[i] = domains[i]->Dofs().PhysicalFieldNumber();
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{counts.data(), counts.size()}, placement.Control());
            std::vector<index> widths(std::accumulate(counts.begin(), counts.end(), index(0)));
            index offset = 0;
            for (size_t i = 0; i < counts.size(); ++i)
            {
                if (placement.DomainRank(i) == 0)
                    for (index f = 0; f < counts[i]; ++f)
                        widths[offset + f] = domains[i]->Dofs().PhysicalField(f).Width();
                offset += counts[i];
            }
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{widths.data(), widths.size()}, placement.Control());
            offset = 0;
            for (size_t i = 0; i < counts.size(); ++i)
            {
                result[i].assign(widths.begin() + offset, widths.begin() + offset + counts[i]);
                offset += counts[i];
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
            UpdateTreeOverset({});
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
            // Static CUDA placement supports initial assembly and resident
            // updates. Accepted-boundary remapping reads host fields.
            DNDS_check_throw_info(_config.Domains().front().settings.execution.device == "cpu",
                                  "TreeOverset reassembly requires CPU execution");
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
        Geom::Setup::AgreeControl(_placement.ControlContext(), std::array<uint64_t, 9>{
                                                                   request.replaceSizing,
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
        _placement.ControlContext()->LocalStage([&]
                                                {
            for (auto i : _placement.LocalDomains())
                validSource &= int(_domains[i]->LocalAdmissible(_domains[i]->Dofs())); });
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
                          replacement = DomainInitialization::Build(_config, _placement, _rank, std::move(sources));
                          const MPIInfo groupControl(control);
                          std::vector<std::optional<SpatialPreparation::Input>> pending;
                          MPI::LocalStage(groupControl, [&]
                                          {
                              if(request.reconstruct) pending.resize(_domains.size());
                              for(auto i : _placement.LocalDomains())
                              {
                                  auto &old=*_domains[i];
                                  replacement[i]->InheritAcceptedControls(old);
                                  if(!request.reconstruct) continue;
                                  auto &execution=old._execution;
                                  auto &donor=donors[i].emplace(AcceptedDonor{EquationDofOperations::NewVector(old.Dofs()), {}, {}, {}});
                                  EquationDofOperations::Copy(execution.Engine(), execution.ComputeStream(), donor.state, old.Dofs());
                                  execution.Synchronize();
                                  pending[i].emplace(SpatialPreparation::Input{old.Discretization(),donor.state,old.ChemicalWorkers()});
                              } }, "moving assembly preparation failed on another group");
                          if (request.reconstruct)
                          {
                              auto ready = SpatialPreparation::Build(groupControl, pending);
                              std::vector<SpatialInput> inputs;
                              MPI::LocalStage(groupControl, [&]
                                              {
                                  for (auto i : _placement.LocalDomains())
                                  {
                                      auto &old=*_domains[i];
                                      const auto &fv=old.Discretization();
                                      auto &donor = *donors[i];
                                      donor.reconstruction=std::move(ready[i].reconstruction);
                                      donor.workspace=std::move(ready[i].workspace);
                                      if(fv.PolynomialReconstruction())
                                          fv.CopyReconstructionState(*donor.reconstruction,*old._state.reconstruction,old._execution.ComputeStream(),false);
                                      if(const auto &input=old._execution.interfaces->active)
                                          fv.SetBoundaryInputs(*donor.workspace,*input);
                                      inputs.push_back({fv, donor.state, *donor.reconstruction, *donor.workspace, _time});
                                  } }, "old-mesh donor setup failed on another group");
                              _spatialBatch->PrepareDonors(inputs, true);
                              _placement.ControlContext()->LocalStage([&]
                                                                      {
                                  for (auto i : _placement.LocalDomains())
                                  {
                                      auto &donor = *donors[i];
                                      donor.publication.emplace(_domains[i]->Discretization().PublishInterfaceDonor(
                                          donor.state, *donor.reconstruction, *donor.workspace,true));
                                  } });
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
                                      { return Sample(route, _domains[ids[d]].get(), donors[ids[d]], widths[ids[d]], *_rank); };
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
                                  const auto result = plan.TryApply(values, width, evaluate, transform, [&](size_t receiver, const real *row)
                                                                    {
                                                                        const auto &target = *replacement[ids[receiver]];
                                                                        const bool valid = target._problem.admissibility->View().Admissible(row);
                                                                        diagnostics.rejectedSamples += !valid;
                                                                        return valid; }, std::decay_t<decltype(plan)>::SampleOrder::Donor);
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
                              _placement.ControlContext()->LocalStage([&]
                                                                      {
                                  for (auto &next : replacement)
                                      if (next)
                                          valid &= int(next->LocalAdmissible(next->Dofs())); });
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
                {
                    // Ordinals follow the transition, which need not match
                    // simulation order. Include a slot for optional limiter
                    // history after the physical fields of each modal domain.
                    using Field = typename std::decay_t<decltype(plan)>::WarmField;
                    std::vector<Field> fields;
                    std::vector<index> dimensions;
                    std::vector<std::optional<EquationDofs>> warm(ids.size());
                    _placement.ControlContext()->LocalStage([&] {
                        for (size_t d=0; d<ids.size(); ++d)
                        {
                            const auto i = ids[d];
                            if (_config.Domains()[i].settings.numerics.reconstruction != "variational")
                                continue;
                            const auto &old = _domains[i];
                            const auto &next = replacement[i];
                            const EquationDofs *guess = nullptr;
                            std::optional<Array> history;
                            if (old)
                            {
                                const auto &fv = old->Discretization();
                                guess = &fv.ReconstructionGuess(*old->_state.reconstruction);
                                history = fv.LimitedVRHistory(*old->_state.reconstruction);
                                warm[d].emplace(EquationDofOperations::NewVector(next->Discretization().ReconstructionGuess(*next->_state.reconstruction)));
                            }
                            const auto add = [&](std::optional<Array> array) {
                                const index width = array ? index(array->Layout().Width()) : 0;
                                dimensions.push_back(width);
                                dimensions.push_back(old ? -width : std::numeric_limits<index>::lowest());
                                fields.push_back({d, std::move(array), 0});
                            };
                            for (index f=0; f<index(widths[i].size()); ++f)
                                add(guess ? std::optional<Array>(guess->PhysicalField(f).Owned()) : std::nullopt);
                            add(std::move(history));
                        }
                    });
                    if (!dimensions.empty())
                        _controlReductions.Reduce<Runtime::Reduction::Max>(SpanView<index>{dimensions.data(),index(dimensions.size())});
                    std::vector<Field> present;
                    for (size_t k=0; k<fields.size(); ++k)
                    {
                        const auto width = dimensions[2*k];
                        DNDS_check_throw_info(-width==dimensions[2*k+1],"inconsistent warm field widths on transfer owners");
                        fields[k].width = width;
                        if (width)
                            present.push_back(fields[k]);
                    }
                    const auto received = plan.CopyCompatibleBatch(present);
                    // These candidates are private through this admission.
                    // A bad row in one FG must reject the entire replacement
                    // before anyone enters the next coupling provider.
                    _placement.ControlContext()->LocalStage([&] {
                    size_t item=0, cursor=0;
                    for (size_t d=0; d<ids.size(); ++d)
                    {
                        const auto i = ids[d];
                        if (_config.Domains()[i].settings.numerics.reconstruction != "variational")
                            continue;
                        const auto &next = replacement[i];
                        for (index f=0; f<index(widths[i].size()); ++f)
                        {
                            DNDS_check_throw_info(fields.at(item++).width>0,"missing reconstruction field");
                            const auto &values=received.at(cursor++);
                            if (!next)
                                continue;
                            auto write = warm[d]->PhysicalField(f).Owned().Write();
                            const auto read = values.Read();
                            for (index row = 0; row < values.RowCount(); ++row)
                                for (index k = 0; k < index(values.Layout().Width()); ++k)
                                    write.View()(row,k)=read.View()(row,k);
                        }
                        OptionalRef<const Array> previous;
                        if (fields.at(item++).width)
                            previous.Emplace(received.at(cursor++));
                        if (next)
                            next->Discretization().RestoreLocalReconstructionGuess(*next->_state.reconstruction, *warm[d],
                                                                                  previous, next->_execution.ComputeStream());
                    }
                    DNDS_check_throw_info(item==fields.size() && cursor==received.size(), "unused warm-start fields");
                    }, "overset warm-start restoration failed on another rank");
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
