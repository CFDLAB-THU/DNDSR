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
        std::optional<R::TransferBinding> binding;
    };

    void FiniteVolume::Workspace::PrepareHostWallColumns()
    {
        auto wall = std::make_shared<HostWallColumns>();
        const auto &settings = owner->settings.numerics.wallModel;
        wall->controls = {settings.referenceLength, settings.heatFluxFloor,
                          settings.eta.value_or(-1), settings.lambda.value_or(-1)};
        wall->gas = owner->equation.Gas();
        wall->tables = owner->wallTables;
        const auto &tables = *wall->tables;
        const auto comm = owner->metrics.Communication();
        comm->LocalStage([&]
                         {
            const auto &n = owner->settings.numerics;
            DNDS_check_throw_info(owner->equation.Schema().LogicalComponents().size() == 5 &&
                                      !owner->equation.IsACM() && !owner->equation.HasMixture() && !owner->equation.HasRANS() &&
                                      owner->metrics.Dimension() == 3 && owner->equation.Viscous() &&
                                      n.viscousGradient == "polynomial" && !n.firstOrderConvection &&
                                      (n.reconstruction == "gradient" || (owner->reconstruction &&
                                       (wall->controls.PureEquilibrium() || owner->limitedVRGeometry))) &&
                                      n.isothermalWallInviscidMirror && !n.noRsOnWall && !owner->settings.execution.overlap,
                                  "CPU wall columns require an unsplit 3-D viscous flow5 RHS with stationary mirrored isothermal walls; mixed variational reconstruction requires active LVR");
            const auto metrics = owner->metrics.AcquireRead();
            const auto view = metrics.HostView();
            std::unordered_map<index, const BoundaryOutputRow *> byFace;
            std::map<std::pair<index, int>, const BoundaryOutputRow *> byParentZone;
            for (const auto &row : owner->boundaryOutputRows)
            {
                byFace.emplace(row.face, &row);
                if (!settings.archive.empty())
                {
                    const auto inserted = byParentZone.emplace(std::make_pair(row.cell, row.zone), &row);
                    if (!inserted.second)
                        inserted.first->second = nullptr;
                }
            }
            for (bool local : {true, false})
            {
                const auto rays = (local ? tables.local : tables.exchanged).Read();
                const auto references = (local ? tables.localReference : tables.exchangedReference).Read();
                for (index i = 0; i < rays.View().RowCount(); ++i)
                {
                    const auto &ray = rays.BorrowElement(i, 0);
                    const auto &ref = references.BorrowElement(i, 0);
                    const auto *row = ray.face >= 0 ? byFace.at(ray.face) : byParentZone.at({ray.parent, ray.zone});
                    DNDS_check_throw_info(row && row->cell == ray.parent && row->zone == ray.zone &&
                                              std::abs(std::abs(WallModel::Dot(ref.normal, row->normal)) - 1) < 1e-8,
                                          "CPU wall ray must reference a unique matching local wall face");
                    const Geom::tPoint displacement = view.GetCellBary(ray.parent) - view.GetFaceCent(row->face);
                    real height = 0;
                    for (int d = 0; d < 3; ++d)
                        height += displacement[d] * ref.normal[d];
                    wall->faces.push_back({*row, height});
                }
            }
            wall->selected.resize(wall->faces.size());
            const index width = wall->controls.PureEquilibrium() ? WallModel::EquilibriumSegmentWidth : WallModel::MixedSegmentWidth;
            wall->send = R::Array<real>(R::RowLayout::Dense(tables.route->SourceRows(), width));
            wall->receive = R::Array<real>(R::RowLayout::Dense(tables.route->DestinationRows(), width));
            wall->unusedLow = R::Array<real>(R::RowLayout::Dense(0, 5));
            wall->unusedLowFaces = R::Array<real>(R::RowLayout::Dense(0, 5));
            wall->send.SetName("Cauchy/WallModel/donorSend", DNDS_ALLOCATION_SITE());
            wall->receive.SetName("Cauchy/WallModel/donorReceive", DNDS_ALLOCATION_SITE()); });
        if (owner->geometry.UnstructuredOwner()->getMPI().size > 1)
        {
            R::PayloadPlan payload(*tables.route, wall->send.Layout(), wall->receive.Layout(), R::ElementSchema::Arithmetic<real>());
            wall->binding.emplace(payload.Bind(wall->send, wall->receive, R::TransferTransport::HostPacked,
                                               owner->HaloTransferOptions("wall-column-payload")));
        }
        hostWallColumns = std::move(wall);
    }

    void FiniteVolume::Workspace::SubmitHostWallColumns(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                        const EquationDofs &state, EquationDofs &residual,
                                                        R::Array<real> &faceValues, CFV::ReconstructionRegion region,
                                                        std::shared_ptr<const RHSSubmission> canonical)
    {
        DNDS_check_throw_info(region == CFV::ReconstructionRegion::All, "wall columns require the full RHS");
        const auto wall = hostWallColumns;
        const auto &tables = *wall->tables;
        const bool pure = wall->controls.PureEquilibrium();
        const auto &mean = state.PhysicalField(0).Owned();
        const R::Array<real> *grad = &mean;
        if (!pure)
        {
            const auto &fields = !owner->reconstruction && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings)
                                     ? directViscousGradients
                                     : directGradients;
            DNDS_check_throw_info(fields.size() == 1, "mixed wall columns require the physical P1 gradient");
            grad = &fields.front().Owned();
        }
        if (tables.tasks.RowCount())
            R::SubmitArrays(engine, stream, [wall, pure](auto, auto tasks, auto points, auto means, auto gradient, auto output)
                            { OMP::ForRows(0, tasks.RowCount(), [&](index i)
                                           {
                    const auto task = tasks(i, 0);
                    if (pure)
                        WallModel::WriteStation(output, i, 0, WallModel::ReduceEquilibrium(wall->gas, task.wall, task.begin, task.end, points, means));
                    else
                        WallModel::WriteMixed(output, i, WallModel::ReduceMixed(wall->controls, wall->gas, task.wall, task.begin, task.end, points, means, gradient)); }); }, R::ReadAs<R::FixedRows<1>>(tables.tasks), R::ReadAs<R::FixedRows<1>>(tables.cells), R::ReadAs<R::UniformTableRows>(mean), R::ReadAs<R::UniformTableRows>(*grad), R::WriteAs<R::UniformTableRows>(wall->send));
        if (wall->binding)
        {
            auto transfer = wall->binding->SubmitAfter(engine, stream, stream.Record());
            transfer.EnqueueWait(stream);
        }
        if (wall->faces.empty())
            return;
        auto &lowCells = lowOrderResidual ? lowOrderResidual->PhysicalField(0).Owned() : wall->unusedLow;
        auto &lowFaces = !fixedFlowRHS && lowOrderFaceFlux ? *lowOrderFaceFlux : wall->unusedLowFaces;
        R::SubmitArrays(engine, stream, [wall, pure, plan = owner, canonical](auto, auto means, auto gradient, auto received, auto high, auto low, auto rhs, auto lowRhs, auto force)
                        {
            // All ranks must participate in the exchange above, even if a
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
            } }, R::ReadAs<R::UniformTableRows>(mean), R::ReadAs<R::UniformTableRows>(*grad), R::ReadAs<R::UniformTableRows>(wall->receive), R::ReadWriteAs<R::UniformTableRows>(faceValues), R::ReadWriteAs<R::UniformTableRows>(lowFaces), R::ReadWriteAs<R::UniformTableRows>(residual.PhysicalField(0).Owned()), R::ReadWriteAs<R::UniformTableRows>(lowCells), R::ReadWriteAs<R::FixedRows<3>>(boundaryMomentumFlux));
    }
}
