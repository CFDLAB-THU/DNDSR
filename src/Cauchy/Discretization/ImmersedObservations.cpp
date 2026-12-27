#include "FiniteVolumeInternal.hpp"
#include "ImmersedColumns.hpp"
#include "ImmersedLoadKernels.hpp"
#include "CFV/Plans/DistributedInterfaceSamplingPlan.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Setup/ControlRecord.hpp"
#include "ImmersedLoadBatch.hpp"

namespace DNDS::Cauchy
{
    using Geom::tGPoint;
    using Geom::tPoint;

    const ImmersedObservations &ImmersedObservations::Of(const FiniteVolume &fv)
    {
        DNDS_check_throw_info(fv._data->immersedObservations, "no stationary wall observation plan");
        return *fv._data->immersedObservations;
    }

    void ImmersedObservations::Pack(const FiniteVolume &fv, const std::map<index, ImmersedCurvature> &curvature)
    {
        using namespace WallLoad;
        const auto &eq = fv.Equation();
        Descriptor physics{_basis, {}, fv.Settings().equation.viscosity, eq.IsACM(), eq.Viscous()};
        if (!eq.IsACM())
            physics.gas = eq.Gas();
        const auto vector = [](const tPoint &v)
        { return Vector3{v.x(), v.y(), v.z()}; };
        std::map<index, std::pair<index, index>> ranges;
        std::vector<Entry> neighbors;
        for (const auto &[cell, fit] : curvature)
        {
            const auto first = index(neighbors.size());
            for (const auto &term : fit.entries)
                neighbors.push_back({term.neighbor, vector(term.coefficient), term.side});
            ranges[cell] = {first, index(neighbors.size())};
        }
        auto plan = std::make_shared<Plan>();
        plan->sites = Runtime::MetadataBuffer<Site>::Generate(_sites.size(), [&](index i)
                                                              {
            const auto &q=_sites[i];
            const auto &bc=fv.Settings().boundaries.at(std::to_string(q.zone));
            const bool recover=physics.acm && _basis.basis.degree==1;
            const auto range=recover?ranges.at(q.cell):std::pair<index,index>{};
            const bool slip=bc.kind=="slipWall";
            return Site{q.body,q.cell,range.first,range.second,vector(q.point),vector(q.center),vector(q.normal),vector(q.arm),
                        q.weight,q.side,bc.temperature,q.remote,!recover || curvature.at(q.cell).complete,slip,
                        !slip && bc.thermal=="isothermal"}; });
        plan->parameters = Runtime::MetadataBuffer<Descriptor>({physics});
        plan->neighbors = Runtime::MetadataBuffer<Entry>(neighbors);
        plan->NameAllocations();
        _plan = std::move(plan);
    }

    ImmersedObservations ImmersedObservations::Placed(Runtime::ExecutionContext context) const
    {
        auto plan = std::make_shared<WallLoad::Plan>();
        plan->parameters = _plan->parameters.CopyTo(context.device, context);
        plan->sites = _plan->sites.CopyTo(context.device, context);
        plan->neighbors = _plan->neighbors.CopyTo(context.device, context);
        plan->NameAllocations();
        auto placed = *this;
        placed._plan = std::move(plan);
        return placed;
    }

    ImmersedLoads ImmersedObservations::Measure(const FiniteVolume &fv, const CFV::DonorInputs &fields,
                                                std::optional<index> body, OptionalRef<const ImmersedColumnFields> columns,
                                                Runtime::ExecutionContext where, OptionalRef<std::vector<ImmersedSiteObservation>> rows) const
    {
        return ImmersedLoadBatch(fv.Metrics().Communication(), {body}, rows).Reconstructed(*this, fv, fields, columns, where).front();
    }

    ImmersedLoadBatch::ImmersedLoadBatch(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                         const std::vector<std::optional<index>> &bodies, OptionalRef<std::vector<ImmersedSiteObservation>> rows)
        : _context(context), _rows(rows)
    {
        Geom::Setup::ControlRecord request;
        context->LocalStage([&]
                            {
            _bodies = bodies;
            request.Append(bool(rows));
            for (auto body : bodies)
                request.Append(std::array<uint64_t, 2>{bool(body), uint64_t(body.value_or(0))}); });
        request.Agree(context);
        DNDS_check_throw_info(!_bodies.empty(), "empty immersed load request");
        if (rows)
            rows->clear();
    }

    void ImmersedLoadBatch::Combine(std::vector<ImmersedLoads> &loads) const
    {
        // One packet per type and operation. Preserve integer counts without
        // conversion to real. A rank without sites contributes +/- infinity
        // for pressure bounds. Negating the minimum shares the maximum packet.
        std::vector<real> sums, maxima;
        std::vector<index> counts;
        const auto visit = [&](bool unpack)
        {
            size_t i = 0, j = 0, k = 0;
            const auto field = [unpack](auto &slot, auto &value)
            {
                if (unpack)
                    value = slot;
                else
                    slot = value;
            };
            for (auto &v : loads)
            {
                for (auto *vector : {&v.pressureForce, &v.viscousForce, &v.moment})
                    for (auto &x : *vector)
                        field(sums[i++], x);
                for (auto *x : {&v.area, &v.leakage, &v.heatIntoWall, &v.pressureGradientDefect})
                    field(sums[i++], *x);
                for (auto *x : {&v.sites, &v.unresolvedCurvature, &v.stateFallbacks, &v.remoteDonors,
                                &v.equilibriumSites, &v.molecularSites, &v.mixedSites, &v.resolvedSites, &v.remoteStations})
                    field(counts[j++], *x);
                real negativePressure = -v.minimumPressure;
                for (auto *x : {&v.maximumSpeed, &v.maximumStationHeight, &negativePressure, &v.maximumPressure,
                                &v.worstCondition, &v.maximumAmplification})
                    field(maxima[k++], *x);
                if (unpack)
                    v.minimumPressure = -negativePressure;
            }
        };
        _context->LocalStage([&]
                             {
            DNDS_check_throw_info(_bodies.size() == loads.size(), "immersed load count differs from request");
            sums.resize(13 * loads.size());
            counts.resize(9 * loads.size());
            maxima.resize(6 * loads.size());
            visit(false); });
        const auto comm = _context->Communicator();
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<real>{sums.data(), sums.size()}, comm);
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{counts.data(), counts.size()}, comm);
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{maxima.data(), maxima.size()}, comm);
        visit(true);
    }

    std::vector<ImmersedLoads> ImmersedLoadBatch::Reconstructed(const ImmersedObservations &plan, const FiniteVolume &fv,
                                                                const CFV::DonorInputs &fields, OptionalRef<const ImmersedColumnFields> columns,
                                                                Runtime::ExecutionContext where) const
    {
        std::vector<ImmersedLoads> result;
        _context->LocalStage([&]
                             {
            result.reserve(_bodies.size());
            for (auto body : _bodies)
            {
                auto loads = plan.MeasureLocal(fv.Equation(), fv.Settings().boundaries, fields, body,
                                               columns, where, _rows);
                if (columns)
                    loads.remoteStations = columns->remote;
                result.push_back(loads);
            } });
        Combine(result);
        for (const auto &loads : result)
            DNDS_check_throw_info(loads.sites > 0 && loads.area > 0, "unknown or empty immersed load body");
        return result;
    }

    ImmersedLoads ImmersedObservations::MeasureLocal(const EquationSystem &equation, const std::map<std::string, BoundarySettings> &boundaries,
                                                     const CFV::DonorInputs &fields, std::optional<index> body, OptionalRef<const ImmersedColumnFields> columns,
                                                     Runtime::ExecutionContext where, OptionalRef<std::vector<ImmersedSiteObservation>> rows) const
    {
        ImmersedLoads loads;
        const bool direct = fields.kind == CFV::DonorReconstruction::Gradient;
        const bool constant = fields.kind == CFV::DonorReconstruction::Constant;
        // The coupled publication includes transported turbulence components.
        // At a resolved no-slip wall eddy viscosity vanishes, so the physical
        // traction and heat kernel needs only the leading flow components.
        const int width = (equation.IsACM() ? 4 : 5) + (equation.HasRANS() ? equation.RANS().ComponentNumber() : 0);
        const int modes = direct ? _basis.basis.dimension : _basis.basis.size - 1;
        DNDS_check_throw_info(fields.mean.Owned().Layout().Width() == width &&
                                  (constant || (fields.reconstructed &&
                                                fields.reconstructed->Owned().Layout().Width() == width * modes)),
                              "invalid immersed load publication");
        using Rows = Runtime::UniformTableRows;
        const auto means = fields.mean.Owned().Read(where);
        std::optional<Runtime::Array<real>::ReadLease> owned, ghost, matches, ghostMatches;
        if (!constant)
        {
            owned.emplace(fields.reconstructed->Owned().Read(where));
            ghost.emplace(fields.reconstructed->Ghost().Read(where));
        }
        if (columns)
        {
            matches.emplace(columns->values.Read(where));
            ghostMatches.emplace(columns->ghostValues.Read(where));
        }
        const WallLoad::Input input{_plan->parameters.View(where.device), _plan->sites.View(where.device),
                                    _plan->neighbors.View(where.device), means.View<Rows>(),
                                    owned ? owned->View<Rows>() : WallLoad::Read{},
                                    ghost ? ghost->View<Rows>() : WallLoad::Read{},
                                    matches ? matches->View<Rows>() : WallLoad::Read{},
                                    ghostMatches ? ghostMatches->View<Rows>() : WallLoad::Read{},
                                    columns ? columns->observers.View(where.device) : SpanView<const index>{},
                                    direct, constant, bool(body), body.value_or(0)};
        WallLoad::Partial total;
        std::vector<WallLoad::Partial> captured;
#ifdef DNDS_USE_CUDA
        if (where.device.space == Runtime::MemorySpace::CUDA)
            total = WallLoad::EvaluateDevice(where, input, rows ? OptionalRef<std::vector<WallLoad::Partial>>(captured) : nullptr);
        else
#endif
        {
            DNDS_check_throw_info(where.device == Runtime::Device::Host(), "unsupported physical observation placement");
            const index sites = input.sites.size();
            if (rows)
            {
                captured.resize(size_t(sites));
                OMP::ForSetupRows(0, sites, [&](index i)
                                  { captured[size_t(i)] = WallLoad::Evaluate(input, i); });
                for (const auto &partial : captured)
                    total.Add(partial);
            }
            else if (OMP::DistributedThreads() == 1 || sites <= 1)
            {
                for (index i = 0; i < sites; ++i)
                    total.Add(WallLoad::Evaluate(input, i));
            }
            else
            {
                // Keep the original floating-point sum in site order.
                constexpr index blockSize = 8192;
                std::vector<WallLoad::Partial> contributions(static_cast<size_t>(std::min(sites, blockSize)));
                for (index first = 0; first < sites;)
                {
                    const index count = std::min(blockSize, sites - first);
                    OMP::ForRows(0, count, [&](index i)
                                 { contributions[size_t(i)] = WallLoad::Evaluate(input, first + i); });
                    for (index i = 0; i < count; ++i)
                        total.Add(contributions[size_t(i)]);
                    first += count;
                }
            }
        }
        DNDS_check_throw_info(!total.invalid, "invalid projected physical wall state or load");
        if (rows)
            for (size_t i = 0; i < captured.size(); ++i)
            {
                if (!captured[i].loads.sites)
                    continue;
                const auto &q = _sites[i];
                ImmersedSiteObservation row;
                row.body = q.body;
                row.primitive = q.primitive;
                row.site = q.site;
                row.ownerRank = q.ownerRank;
                row.ownerRow = q.ownerRow;
                row.zone = q.zone;
                std::copy(q.point.data(), q.point.data() + 3, row.point.begin());
                std::copy(q.normal.data(), q.normal.data() + 3, row.normal.begin());
                for (int d = 0; d < 3; ++d)
                    row.pivot[d] = q.point[d] - q.arm[d];
                row.loads = captured[i].loads;
                const auto &bc = boundaries.at(std::to_string(q.zone));
                const bool prescribedZero = !equation.Viscous() || bc.kind == "slipWall";
                row.shearAvailable = prescribedZero || (!constant && !row.loads.stateFallbacks);
                row.heatAvailable = !equation.IsACM() && (row.shearAvailable || bc.thermal != "isothermal" ||
                                                          row.loads.equilibriumSites || row.loads.molecularSites || row.loads.mixedSites);
                row.leakageAvailable = true;
                row.powerAvailable = true; // stationary wall
                rows->push_back(row);
            }
        loads = total.loads;
        if (!loads.sites)
        {
            loads.minimumPressure = std::numeric_limits<real>::infinity();
            loads.maximumPressure = -loads.minimumPressure;
        }
        return loads;
    }
}
