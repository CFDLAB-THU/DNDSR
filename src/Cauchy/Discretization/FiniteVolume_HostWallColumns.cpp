#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/ViscousReconstruction.hpp"
#include "Cauchy/Boundary/WallModelEvaluation.hpp"
#include "DNDS/Core/OMP.hpp"
#include <map>
#include <unordered_map>

namespace DNDS::Cauchy
{
    struct FiniteVolume::Workspace::HostWallColumns
    {
        struct Face
        {
            BoundaryOutputRow geometry;
            real firstHeight;
        };
        WallModel::MixedControls controls;
        PerfectGas gas;
        std::shared_ptr<const WallModel::WallTables> tables;
        std::vector<Face> faces;
        std::vector<WallModel::StationFlux> selected;
        R::Array<real> send, receive, unusedLow, unusedLowFaces;

        /// Consume numerical inputs only. The workspace controller
        /// validates the selected scheme and owns all transfer providers.
        DNDS_LOCAL_OPERATOR HostWallColumns(const CFV::FiniteVolumeRead &metrics,
                                            const std::vector<BoundaryOutputRow> &rows,
                                            const PerfectGas &gas,
                                            const std::shared_ptr<const WallModel::WallTables> &stations,
                                            WallModel::MixedControls controls, bool archived);
    };

    FiniteVolume::Workspace::HostWallColumns::HostWallColumns(
        const CFV::FiniteVolumeRead &metrics, const std::vector<BoundaryOutputRow> &rows,
        const PerfectGas &properties, const std::shared_ptr<const WallModel::WallTables> &stations,
        WallModel::MixedControls model, bool archived)
        : controls(model), gas(properties), tables(stations)
    {
        const auto view = metrics.HostView();
        using FaceRow = OptionalRef<const BoundaryOutputRow>;
        std::unordered_map<index, FaceRow> byFace;
        std::map<std::pair<index, int>, FaceRow> byParentZone;
        for (const auto &row : rows)
        {
            byFace.emplace(row.face, std::cref(row));
            if (archived)
            {
                const auto inserted = byParentZone.emplace(std::make_pair(row.cell, row.zone), std::cref(row));
                if (!inserted.second)
                    inserted.first->second.Reset();
            }
        }
        for (bool local : {true, false})
        {
            const auto rays = (local ? tables->local : tables->exchanged).Read();
            const auto references = (local ? tables->localReference : tables->exchangedReference).Read();
            for (index i = 0; i < rays.View().RowCount(); ++i)
            {
                const auto &ray = rays.BorrowElement(i, 0);
                const auto &ref = references.BorrowElement(i, 0);
                const auto row = ray.face >= 0 ? byFace.at(ray.face) : byParentZone.at({ray.parent, ray.zone});
                DNDS_check_throw_info(row && row->cell == ray.parent && row->zone == ray.zone &&
                                          std::abs(std::abs(WallModel::Dot(ref.normal, row->normal)) - 1) < 1e-8,
                                      "CPU wall ray must reference a unique matching local wall face");
                const Geom::tPoint displacement = view.GetCellBary(ray.parent) - view.GetFaceCent(row->face);
                real height = 0;
                for (int d = 0; d < 3; ++d)
                    height += displacement[d] * ref.normal[d];
                faces.push_back({*row, height});
            }
        }
        selected.resize(faces.size());
        const index width = controls.PureEquilibrium() ? WallModel::EquilibriumSegmentWidth : WallModel::MixedSegmentWidth;
        send = R::Array<real>(R::RowLayout::Dense(tables->route->SourceRows(), width));
        receive = R::Array<real>(R::RowLayout::Dense(tables->route->DestinationRows(), width));
        unusedLow = R::Array<real>(R::RowLayout::Dense(0, 5));
        unusedLowFaces = R::Array<real>(R::RowLayout::Dense(0, 5));
        send.SetName("Cauchy/WallModel/donorSend", DNDS_ALLOCATION_SITE());
        receive.SetName("Cauchy/WallModel/donorReceive", DNDS_ALLOCATION_SITE());
    }

    FiniteVolume::Workspace::WallBuffers FiniteVolume::Workspace::PrepareHostWallColumns()
    {
        DNDS_check_throw_info(!hostWallColumns && owner->metrics.Device() == R::Device::Host(),
                              "CPU wall column buffers were already prepared or have the wrong placement");
        const auto &plan = *owner;
        const auto &settings = plan.settings.numerics.wallModel;
        const WallModel::MixedControls controls{settings.referenceLength, settings.heatFluxFloor, settings.eta.value_or(-1), settings.lambda.value_or(-1)};
        const auto &n = plan.settings.numerics;
        DNDS_check_throw_info(plan.equation.Schema().LogicalComponents().size() == 5 &&
                                  !plan.equation.IsACM() && !plan.equation.HasMixture() && !plan.equation.HasRANS() &&
                                  plan.metrics.Dimension() == 3 && plan.equation.Viscous() &&
                                  n.viscousGradient == "polynomial" && !n.firstOrderConvection &&
                                  (n.reconstruction == "gradient" || (plan.reconstruction &&
                                                                      (controls.PureEquilibrium() || plan.limitedVRGeometry))) &&
                                  n.isothermalWallInviscidMirror && !n.noRsOnWall && !plan.settings.execution.overlap,
                              "CPU wall columns require an unsplit 3-D viscous flow5 RHS with stationary mirrored isothermal walls; mixed variational reconstruction requires active LVR");
        const auto metrics = plan.metrics.AcquireRead();
        hostWallColumns = std::make_shared<HostWallColumns>(
            metrics, plan.boundaryOutputRows, plan.equation.Gas(), plan.wallTables, controls, !settings.archive.empty());
        return {hostWallColumns->send, hostWallColumns->receive};
    }

    const R::Array<real> &FiniteVolume::Workspace::WallGradient(bool equilibrium, const R::Array<real> &means) const
    {
        if (equilibrium)
            return means;
        const auto &fields = owner->settings.numerics.reconstruction == "gradient" &&
                                     FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings)
                                 ? directViscousGradients
                                 : directGradients;
        DNDS_check_throw_info(fields.size() == 1, "mixed wall columns require the physical P1 gradient");
        return fields.front().Owned();
    }

    void FiniteVolume::Workspace::SubmitHostWallDonors(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                       const EquationDofs &state)
    {
        const auto wall = hostWallColumns;
        const bool pure = wall->controls.PureEquilibrium();
        const auto &mean = state.PhysicalField(0).Owned();
        const auto &grad = WallGradient(pure, mean);
        const auto &tables = *wall->tables;
        if (tables.tasks.RowCount())
            R::SubmitArrays(engine, stream, [wall, pure](auto, auto tasks, auto points, auto means, auto gradient, auto output)
                            { OMP::ForRows(0, tasks.RowCount(), [&](index i)
                                           {
                    const auto task = tasks(i, 0);
                    if (pure)
                        WallModel::WriteStation(output, i, 0, WallModel::ReduceEquilibrium(wall->gas, task.wall, task.begin, task.end, points, means));
                    else
                        WallModel::WriteMixed(output, i, WallModel::ReduceMixed(wall->controls, wall->gas, task.wall, task.begin, task.end, points, means, gradient)); }); }, R::ReadAs<R::FixedRows<1>>(tables.tasks), R::ReadAs<R::FixedRows<1>>(tables.cells), R::ReadAs<R::UniformTableRows>(mean), R::ReadAs<R::UniformTableRows>(grad), R::WriteAs<R::UniformTableRows>(wall->send));
    }

    void FiniteVolume::Workspace::SubmitHostWallColumns(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                        const EquationDofs &state, EquationDofs &residual,
                                                        R::Array<real> &faceValues, CFV::ReconstructionRegion region,
                                                        std::shared_ptr<const RHSSubmission> canonical)
    {
        DNDS_check_throw_info(region == CFV::ReconstructionRegion::All, "wall columns require the full RHS");
        const auto wall = hostWallColumns;
        const bool pure = wall->controls.PureEquilibrium();
        const auto &mean = state.PhysicalField(0).Owned();
        const auto &grad = WallGradient(pure, mean);
        if (wall->faces.empty())
            return;
        auto &lowCells = lowOrderResidual ? lowOrderResidual->PhysicalField(0).Owned() : wall->unusedLow;
        auto &lowFaces = !fixedFlowRHS && lowOrderFaceFlux ? *lowOrderFaceFlux : wall->unusedLowFaces;
        R::SubmitArrays(engine, stream, [wall, pure, plan = owner, canonical](auto, auto means, auto gradient, auto received, auto high, auto low, auto rhs, auto lowRhs, auto force)
                        {
            // All ranks have already participated in the exchange, even if a
            // canonical face failed and its partial residual will be rejected.
            if (canonical && !canonical->fluxStatus)
                return;
            const auto &t = *wall->tables;
            const auto l = t.local.Read(), x = t.exchanged.Read();
            const auto lr = t.localReference.Read(), xr = t.exchangedReference.Read();
            const auto pts = t.points.Read();
            const auto local = l.View(), remote = x.View();
            const auto refs = lr.View(), remoteRefs = xr.View();
            const auto points = pts.View();
            const auto rows = index(wall->faces.size());
            OMP::ForRows(0, rows, [&](index i)
            {
                const bool isLocal = i < local.RowCount();
                const index j = isLocal ? i : i - local.RowCount();
                const auto ray = isLocal ? local(j, 0) : remote(j, 0);
                const auto ref = isLocal ? refs(j, 0) : remoteRefs(j, 0);
                const real height = wall->faces[i].firstHeight;
                wall->selected[i] = pure
                    ? WallModel::SelectWallFlux<true>(wall->gas, wall->controls, ref, ray, isLocal, height, points, means, gradient, received)
                    : WallModel::SelectWallFlux<false>(wall->gas, wall->controls, ref, ray, isLocal, height, points, means, gradient, received);
            });
            const auto metricRead = plan->metrics.AcquireRead();
            const auto metric = metricRead.HostView();
            // Several wall faces can share a parent. Apply their integrated
            // corrections in stable order after the parallel column solves.
            for (index i = 0; i < rows; ++i)
            {
                const auto &model = wall->selected[i];
                if (!(model.height > 0))
                    continue;
                const auto &f = wall->faces[i].geometry;
                real normalFlux = 0;
                for (int d = 0; d < 3; ++d)
                    normalFlux += high(f.auxiliary, 1 + d) * f.normal[d];
                for (int j = 1; j <= 4; ++j)
                {
                    const real next = j == 4 ? -f.area * model.heat :
                        normalFlux * f.normal[j - 1] - f.area * model.shear * model.direction[j - 1];
                    const real delta = next - high(f.auxiliary, j);
                    high(f.auxiliary, j) = next;
                    rhs(f.cell, j) += delta;
                    if (lowRhs.RowCount())
                        lowRhs(f.cell, j) += delta;
                    if (low.RowCount())
                        low(f.auxiliary, j) += delta;
                    if (j < 4 && (f.centerNormal || f.count == 1))
                        force(f.boundaryBegin, j - 1) = -next;
                    else if (j < 4)
                        for (int q = 0; q < f.count; ++q)
                            force(f.boundaryBegin + q, j - 1) -= delta * (metric.GetFaceWeight(f.quadratureBegin + q) / f.area);
                }
            } }, R::ReadAs<R::UniformTableRows>(mean), R::ReadAs<R::UniformTableRows>(grad), R::ReadAs<R::UniformTableRows>(wall->receive), R::ReadWriteAs<R::UniformTableRows>(faceValues), R::ReadWriteAs<R::UniformTableRows>(lowFaces), R::ReadWriteAs<R::UniformTableRows>(residual.PhysicalField(0).Owned()), R::ReadWriteAs<R::UniformTableRows>(lowCells), R::ReadWriteAs<R::FixedRows<3>>(boundaryMomentumFlux));
    }
}
