#include "DNDS/Algebra/DofHalo.hpp"
#include "CFV/Detail/ReconstructionData.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/Algorithm.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"

namespace DNDS::CFV
{
    const ssp<Geom::UnstructuredMesh> &FiniteVolumePlan::MeshOwner() const { return _data->Unstructured().mesh; }
    namespace R = Runtime;
    using namespace Geom;
    using namespace Geom::Elem;
    const Algebra::DofSpace &FiniteVolumePlan::Space() const { return _data->dofs; }
    std::shared_ptr<R::CommunicationContext> FiniteVolumePlan::Communication() const { return _data->communication; }
    int FiniteVolumePlan::IntegrationOrder() const { return _data->intOrder; }
    int FiniteVolumePlan::FaceIntegrationOrder() const { return _data->faceIntOrder; }

    namespace
    {
        void ConstructFacePenaltyDistances(const FiniteVolumePlan &plan, R::Array<real> &values)
        {
            const auto topologyRead = plan.AcquireTopologyRead();
            const auto topology = topologyRead.View();
            const auto metricRead = plan.AcquireRead();
            const auto metric = metricRead.HostView();
            values = R::Array<real>(R::RowLayout::Dense(plan.FaceQuadrature().RowCount(), 1));
            values.SetName("CFV/metrics/facePenaltyDistances", DNDS_ALLOCATION_SITE());
            auto write = values.Write();
            const auto distance = write.View<R::FixedRows<1>>();
            OMP::ForRows(0, distance.RowCount(), [&](index row)
                         { distance(row, 0) = 0; });
            OMP::ForSetupRows(0, plan.NumFaceProc(), [&](index iFace)
                              {
                const auto raw = topology.FaceCells(iFace);
                const bool reverse = raw[0] == UnInitIndex && raw[1] >= 0;
                const std::array<index, 2> parents{raw[reverse], raw[!reverse]};
                // Generic CFV permits outer ghost faces with unavailable parents.
                // Cauchy requests full parent closure before metric preparation.
                if (parents[0] < 0 || (parents[1] < 0 && parents[1] != UnInitIndex))
                    return;
                real area = 0;
                Geom::tPoint center = Geom::tPoint::Zero();
                for (index q = metric.FaceQuadratureBegin(iFace); q < metric.FaceQuadratureEnd(iFace); ++q)
                {
                    area += metric.GetFaceWeight(q);
                    center += metric.GetFaceWeight(q) * metric.GetFacePoint(q);
                }
                DNDS_check_throw_info(std::isfinite(area) && area >= 0, "invalid viscous face area");
                center = area > 0 ? Geom::tPoint(center / area) : metric.GetFaceCent(iFace);
                const auto leftBary = metric.GetCellBary(parents[0]);
                const Geom::tPoint delta = parents[1] == UnInitIndex ? Geom::tPoint(2 * (center - leftBary)) :
                    Geom::tPoint(metric.periodic.OtherPoint(iFace, 0, metric.GetCellBary(parents[1])) - leftBary);
                // Preserve the quadrature-normal centroid projection and its
                // original two-cell volume/area clamp. Zero weighted-area axis
                // faces contribute no flux; their valid positive length avoids
                // an otherwise meaningless divide by zero.
                const real scale = area > 0 ? 2 * std::min(metric.GetCellVol(parents[0]),
                    metric.GetCellVol(parents[1] == UnInitIndex ? parents[0] : parents[1])) / area : metric.GetCellScale(parents[0]);
                for (index q = metric.FaceQuadratureBegin(iFace); q < metric.FaceQuadratureEnd(iFace); ++q)
                {
                    distance(q, 0) = std::max(.25 * scale, std::min(2 * scale, std::abs(delta.dot(metric.GetFaceNorm(q)))));
                    // A boundary jump ends at the physical face, halfway to the virtual neighbor.
                    if (parents[1] == UnInitIndex)
                        distance(q, 0) *= .5;
                    DNDS_check_throw_info(std::isfinite(distance(q, 0)) && distance(q, 0) > 0, "invalid viscous distance");
                } });
        }
        void ConstructCellSmoothScale(const FiniteVolumePlan &plan, R::Array<real> &factors, int iterations)
        {
            const auto communication = plan.Communication();
            const index ownedCount = plan.NumCell(), localCount = plan.NumCellProc();
            std::optional<FiniteVolumeTopologyRead> topology;
            std::optional<FVField> scale;
            std::vector<real> next;
            communication->LocalStage([&]
                                      {
                scale.emplace(plan.Space(), factors.Layout(), R::Device::Host());
                next.resize(ownedCount);
                topology.emplace(plan.AcquireTopologyRead());
                const auto mesh = topology->View();
                const auto geometry = plan.AcquireRead();
                const auto metric = geometry.HostView();
                auto scaleWrite = scale->Owned().Write();
                auto factorWrite = factors.Write();
                const auto current = scaleWrite.View<R::FixedRows<1>>();
                const auto initial = factorWrite.View<R::FixedRows<1>>();
                OMP::ForSetupRows(0, ownedCount, [&](index iCell)
                                  {
                    real area = 0;
                    for (const auto iFace : mesh.CellFaces(iCell))
                        area += metric.GetFaceArea(iFace);
                    const real h = metric.GetCellVol(iCell) / (area + verySmallReal);
                    initial(iCell, 0) = current(iCell, 0) = h; }); });

            const auto halo = plan.BindHalo(*scale);
            const auto mesh = topology->View();
            for (int pass = 0; pass < iterations; ++pass)
            {
                halo.Begin().Wait();
                communication->LocalStage([&]
                                          {
                    {
                        const auto ownedRead = scale->Owned().Read();
                        const auto ghostRead = scale->Ghost().Read();
                        const auto owned = ownedRead.View<R::FixedRows<1>>();
                        const auto ghost = ghostRead.View<R::FixedRows<1>>();
                        OMP::ForSetupRows(0, ownedCount, [&](index iCell)
                                          {
                            const auto faces = mesh.CellFaces(iCell);
                            real sum = 0, count = 0;
                            for (rowsize slot = 0; slot < faces.size(); ++slot)
                            {
                                const index iOther = mesh.CellFaceOther(iCell, faces[slot], slot);
                                if (iOther == UnInitIndex)
                                    continue;
                                DNDS_check_throw_info(iOther >= 0 && iOther < localCount,
                                                      "FV smoothing needs complete face-neighbor closure");
                                sum += iOther < ownedCount ? owned(iOther, 0) : ghost(iOther - ownedCount, 0);
                                ++count;
                            }
                            const real h = owned(iCell, 0);
                            // Euler's min-filter with weight 1 for the cell and all its neighbors combined.
                            next[iCell] = count ? std::min(h, (sum + count * h) / (2 * count)) : h; });
                    }
                    auto scaleWrite = scale->Owned().Write();
                    const auto current = scaleWrite.View<R::FixedRows<1>>();
                    OMP::ForSetupRows(0, ownedCount, [&](index iCell)
                                      { current(iCell, 0) = next[iCell]; }); });
            }
            communication->LocalStage([&]
                                      {
                const auto scaleRead = scale->Owned().Read();
                auto factorWrite = factors.Write();
                const auto smoothed = scaleRead.View<R::FixedRows<1>>();
                const auto ratio = factorWrite.View<R::FixedRows<1>>();
                OMP::ForSetupRows(0, ownedCount, [&](index iCell)
                                  { ratio(iCell, 0) = smoothed(iCell, 0) / ratio(iCell, 0); }); });
        }
    }

    void ReconstructionSettings::Validate() const
    {
        functional.Validate();
        storage.Validate();
        cudaSweep.Validate();
        // Quadrature and polynomial degrees are independent numerical choices.
        // No degree+1 rule guarantees exact integration of the full functional.
        // Keep the supported-rule range; SVD handles the chosen discrete system.
        DNDS_check_throw_info(maxOrder >= 1 && maxOrder <= 3 && intOrder >= 1 && intOrder <= INT_ORDER_MAX &&
                                  cacheDiffBaseOrder >= 0 && cacheDiffBaseOrder <= 3 && sorBlockCells >= 0 &&
                                  std::isfinite(jacobiRelax) && jacobiRelax > 0 && jacobiRelax < 2 &&
                                  std::isfinite(bcWeight) && bcWeight >= 0 &&
                                  std::isfinite(svdTolerance) && svdTolerance >= 0 && svdTolerance <= 1 &&
                                  std::isfinite(svdAbsoluteTolerance) && svdAbsoluteTolerance >= 0 &&
                                  std::isfinite(WBAP_nStd) && WBAP_nStd > 0,
                              "invalid finite-volume reconstruction settings");
        for (const auto weight : boundaryDerivativeWeights)
            DNDS_check_throw_info(std::isfinite(weight) && weight >= 0, "invalid boundary derivative weight");
        for (const auto &[zone, weights] : boundaryZoneWeights)
            for (const auto weight : weights)
                DNDS_check_throw_info(std::isfinite(weight) && weight >= 0, "invalid zone boundary derivative weight");
    }
    FiniteVolumePlan FiniteVolumePlan::ConstructMetrics(ssp<UnstructuredMesh> mesh, FiniteVolumeMetricOptions options)
    {
        return ConstructMetricsImpl(std::move(mesh), std::move(options), nullptr, nullptr);
    }
    FiniteVolumePlan FiniteVolumePlan::ConstructMetricsImpl(ssp<UnstructuredMesh> mesh, FiniteVolumeMetricOptions options,
                                                            const FiniteVolumePlan *source, DerivedDataTransfer *transfer)
    {
        auto setupStage = options.progress.Stage("FV/metrics");
        DNDS_check_throw_info(mesh, "finite-volume metrics require a mesh");
        const auto mpi = mesh->getMPI();
        const int intOrder = options.integrationOrder;
        const int faceIntOrder = options.faceIntegrationOrder ? options.faceIntegrationOrder : intOrder;
        const int geomOrder = options.geometryOrder ? options.geometryOrder : INT_ORDER_MAX;
        const bool axisymmetric = options.axisymmetric;
        const auto meshCommunication = mesh->PreparationCommunication();
        auto communication = meshCommunication
                                 ? meshCommunication->WithPreflight(options.collectivePreflight)
                                 : R::CommunicationContext::Duplicate(mpi.comm, options.collectivePreflight);
        std::shared_ptr<Detail::FiniteVolumeData> data;
        // All local allocation/geometry failures agree before the halo collective.
        communication->LocalStage([&]
                                  {
            DNDS_check_throw_info(intOrder >= 1 && intOrder <= INT_ORDER_MAX, "invalid FV integration order");
            DNDS_check_throw_info(geomOrder >= 1 && geomOrder <= INT_ORDER_MAX, "invalid FV geometry integration order");
            DNDS_check_throw_info(faceIntOrder == 1 || faceIntOrder == intOrder, "FV face integration must be midpoint or the metric order");
            DNDS_check_throw_info(options.nIterCellSmoothScale >= 0, "negative FV cell smooth scale iteration count");
            auto read = mesh->AcquireRead(MeshReadRequirements::CellFlux());
            const auto view = read.HostView();
            IndexBounds::Cast<LocalIndex>(view.NumCellProc(), "CFV owned and ghost cell slots", mpi.rank);
            IndexBounds::Cast<LocalIndex>(view.NumFaceProc(), "CFV owned and ghost face slots", mpi.rank);
            DNDS_check_throw_info(view.Dimension() == 2 || view.Dimension() == 3, "FV requires 2D/3D geometry");
            DNDS_check_throw_info(!axisymmetric || view.Dimension() == 2, "axisymmetric metrics require planar 2D geometry, radius=y");
            if (axisymmetric && view.IsPeriodic())
                for (index iFace = 0; iFace < view.NumFaceProc(); ++iFace)
                {
                    const int zone = view.GetFaceZone(iFace);
                    if (!FaceIDIsPeriodic(zone)) continue;
                    const int frame = FaceIDIsPeriodicMain(zone) ? -zone : -zone - 3;
                    DNDS_check_throw_info(view.Periodic().rotation[frame].map().row(1).isApprox(tPoint::UnitY().transpose(), 1e-12) &&
                                              std::abs(view.Periodic().translation[frame].map()[1]) < 1e-12,
                                          "axisymmetric periodic transforms must preserve radius=y");
                }
            data = std::make_shared<Detail::FiniteVolumeData>(mesh, intOrder, faceIntOrder, geomOrder, axisymmetric, communication);
            data->options = options;
            if (options.activity)
            {
                auto &topology = data->Unstructured().topology;
                topology = topology->ActiveProjection(*options.activity, options.interfaceZone);
            }
            const index nCellProc = view.NumCellProc();
            data->Unstructured().cellVolume = R::Array<real>(R::RowLayout::Dense(nCellProc, 1));
            data->Unstructured().cellCent = R::Array<real>(R::RowLayout::Dense(nCellProc, 3));
            data->Unstructured().cellBary = R::Array<real>(R::RowLayout::Dense(nCellProc, 3));
            data->Unstructured().cellScale = R::Array<real>(R::RowLayout::Dense(nCellProc, 1));
            data->Unstructured().cellMaxLenScale = R::Array<real>(R::RowLayout::Dense(nCellProc, 1));
            data->Unstructured().cellVolume.SetName("CFV/metrics/cellVolume", DNDS_ALLOCATION_SITE());
            data->Unstructured().cellCent.SetName("CFV/metrics/cellCent", DNDS_ALLOCATION_SITE());
            data->Unstructured().cellBary.SetName("CFV/metrics/cellBary", DNDS_ALLOCATION_SITE());
            data->Unstructured().cellScale.SetName("CFV/metrics/cellScale", DNDS_ALLOCATION_SITE());
            data->Unstructured().cellMaxLenScale.SetName("CFV/metrics/cellMaxLenScale", DNDS_ALLOCATION_SITE());
            const index scaleRows = options.nIterCellSmoothScale ? view.NumCell() : 0;
            data->Unstructured().cellSmoothScaleFactors = R::Array<real>(R::RowLayout::Dense(scaleRows, 1));
            data->Unstructured().cellSmoothScaleFactors.SetName("CFV/metrics/cellSmoothScaleFactors", DNDS_ALLOCATION_SITE());
            data->Unstructured().radialMoment = R::Array<real>(R::RowLayout::Dense(axisymmetric ? nCellProc : 0, 3));
            data->Unstructured().radialMoment.SetName("CFV/metrics/radialMoment", DNDS_ALLOCATION_SITE());
            auto radialWrite = data->Unstructured().radialMoment.Write();
            const auto radial = radialWrite.View<R::FixedRows<3>>();
            data->Unstructured().faceOffsets = R::Array<LocalIndex>(R::RowLayout::Dense(view.NumFaceProc() + 1, 1));
            data->Unstructured().faceOffsets.SetName("CFV/metrics/faceOffsets", DNDS_ALLOCATION_SITE());
            auto offsets = data->Unstructured().faceOffsets.Write();
            auto offset = offsets.View<R::FixedRows<1>>();
            std::vector<index> facePointCounts(static_cast<size_t>(view.NumFaceProc()));
            OMP::ForSetupRows(0, view.NumFaceProc(), [&](index iFace)
                              { facePointCounts[size_t(iFace)] = Quadrature(view.GetFaceElement(iFace), faceIntOrder).GetNumPoints(); });
            const index count = OMP::ExclusivePrefixRows<LocalIndex>(
                view.NumFaceProc(), [&](index iFace) noexcept { return facePointCounts[size_t(iFace)]; },
                [&](index iFace, index value) noexcept { offset(iFace, 0) = value; }, "CFV face quadrature offsets");
            data->Unstructured().faceQuadrature = R::Array<real>(R::RowLayout::Dense(count, 7));
            data->Unstructured().faceQuadrature.SetName("CFV/metrics/faceQuadrature", DNDS_ALLOCATION_SITE());
            auto volWrite = data->Unstructured().cellVolume.Write();
            auto centWrite = data->Unstructured().cellCent.Write();
            auto baryWrite = data->Unstructured().cellBary.Write();
            auto scaleWrite = data->Unstructured().cellScale.Write();
            auto maxLenWrite = data->Unstructured().cellMaxLenScale.Write();
            const auto cellVol = volWrite.View<R::FixedRows<1>>();
            const auto cellCent = centWrite.View<R::FixedRows<3>>();
            const auto cellBary = baryWrite.View<R::FixedRows<3>>();
            const auto cellScale = scaleWrite.View<R::FixedRows<1>>();
            const auto cellMaxLen = maxLenWrite.View<R::FixedRows<1>>();
            // Immutable process-wide shape tables are fully constructed before
            // this setup. Each worker owns coordinates and integration scratch.
            OMP::ForSetupRows(source ? view.NumCell() : 0, nCellProc, [&](index iCell)
            {
                tSmallCoords coords;
                view.GetCoordsOnCell(iCell, coords);
                const auto element = view.GetCellElement(iCell);
                const tPoint cent = PPhysicsCoordD01Nj(coords, Geom::Elem::GetCachedShapeAtQuadrature(element.type, 1, 0));
                // Single quadrature loop at geomOrder (default INT_ORDER_MAX) computes
                // volume, barycenter, axisymmetric radial moment, and principal-axis inertia
                // in cell-center-shifted coordinates (avoiding origin-offset cancellation).
                const Quadrature geomQuad(element, geomOrder);
                real volume = 0.;
                real plainVolume = 0.;
                tPoint baryRel = tPoint::Zero();
                tPoint plainMomentRel = tPoint::Zero();
                tJacobi rawInertiaRel = tJacobi::Zero();
                for (int iG = 0; iG < geomQuad.GetNumPoints(); ++iG)
                {
                    const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, geomOrder, iG);
                    const real det = CellJacobianDet(view.Dimension(), coords, shape);
                    DNDS_check_throw_info(std::isfinite(det) && det > 0, "FV cell has nonpositive Jacobian");
                    const tPoint p = PPhysicsCoordD01Nj(coords, shape);
                    DNDS_check_throw_info(!axisymmetric || p[1] >= 0, "negative axisymmetric radius");
                    const real plainWeight = det * geomQuad.GetWeight(iG);
                    const real weighted = plainWeight * (axisymmetric ? p[1] : 1.);
                    const tPoint q = p - cent;
                    plainVolume += plainWeight;
                    plainMomentRel += q * plainWeight;
                    // Legacy inertia uses geometric Jacobian even in radial integration.
                    rawInertiaRel += (q * q.transpose()) * plainWeight;
                    volume += weighted;
                    baryRel += q * weighted;
                }
                DNDS_check_throw_info(std::isfinite(volume) && volume > 0, "nonpositive FV cell volume");
                const tPoint baryOffset = baryRel / volume;
                const tPoint bary = cent + baryOffset;
                if (axisymmetric)
                    for (int d = 0; d < 3; ++d)
                        radial(iCell, d) = (plainMomentRel[d] - plainVolume * baryOffset[d]) / volume;
                const tSmallCoords coordsFromBary = coords.colwise() - bary;
                const tPoint box = coordsFromBary.array().abs().rowwise().maxCoeff();
                const real scale = box.head(view.Dimension()).maxCoeff();
                // Parallel-axis shift from cent to bary (all terms O(h^2)).
                tJacobi inertia = (rawInertiaRel - plainMomentRel * baryOffset.transpose() -
                                   baryOffset * plainMomentRel.transpose() +
                                   plainVolume * (baryOffset * baryOffset.transpose())) /
                                  volume;
                inertia = 0.5 * (inertia + inertia.transpose());
                tJacobi frame = tJacobi::Identity();
                if (view.Dimension() == 3)
                    frame = HardEigen::Eigen3x3RealSymPrincipalFrame(inertia);
                else
                    frame({0, 1}, {0, 1}) = HardEigen::Eigen2x2RealSymPrincipalFrame(inertia({0, 1}, {0, 1}));
                const tSmallCoords centered = frame.transpose() * coordsFromBary;
                const tPoint halfBox = centered.array().abs().rowwise().maxCoeff();
                const real maxLenScale = 2.0 * halfBox.head(view.Dimension()).maxCoeff();
                DNDS_check_throw_info(std::isfinite(volume) && scale > 0 &&
                                          std::isfinite(maxLenScale) && maxLenScale > 0,
                                      "invalid FV cell geometry");
                cellVol(iCell, 0) = volume;
                for (int d = 0; d < 3; ++d)
                    cellCent(iCell, d) = cent[d], cellBary(iCell, d) = bary[d];
                cellScale(iCell, 0) = scale;
                cellMaxLen(iCell, 0) = maxLenScale;
            });
            auto points = data->Unstructured().faceQuadrature.Write();
            const auto point = points.View<R::FixedRows<7>>();
            data->Unstructured().faceCent = R::Array<real>(R::RowLayout::Dense(view.NumFaceProc(), 3));
            data->Unstructured().faceMeanNorm = R::Array<real>(R::RowLayout::Dense(view.NumFaceProc(), 3));
            data->Unstructured().faceArea = R::Array<real>(R::RowLayout::Dense(view.NumFaceProc(), 1));
            data->Unstructured().faceCent.SetName("CFV/metrics/faceCent", DNDS_ALLOCATION_SITE());
            data->Unstructured().faceMeanNorm.SetName("CFV/metrics/faceMeanNorm", DNDS_ALLOCATION_SITE());
            data->Unstructured().faceArea.SetName("CFV/metrics/faceArea", DNDS_ALLOCATION_SITE());
            data->Unstructured().facePeriodicCodes = R::Array<uint8_t>(R::RowLayout::Dense(view.IsPeriodic() ? view.NumFaceProc() : 0, 1));
            data->Unstructured().periodicParameters = R::Array<FacePeriodicParameters>(R::RowLayout::Dense(1, 1));
            data->Unstructured().facePeriodicCodes.SetName("CFV/metrics/facePeriodicCodes", DNDS_ALLOCATION_SITE());
            data->Unstructured().periodicParameters.SetName("CFV/metrics/periodicParameters", DNDS_ALLOCATION_SITE());
            auto periodicWrite = data->Unstructured().periodicParameters.Write();
            auto codesWrite = data->Unstructured().facePeriodicCodes.Write();
            const auto parameters = periodicWrite.View<R::FixedRows<1>, false>();
            const auto codes = codesWrite.View<R::FixedRows<1>, false>();
            parameters(0, 0).generators = view.Periodic();
            parameters(0, 0).rotatedGenerators = 0;
            for (int generator = 1; generator <= 3; ++generator)
                if (!(view.Periodic().rotation[generator].map().array() == tGPoint::Identity().array()).all())
                    parameters(0, 0).rotatedGenerators |= uint8_t(1) << (generator - 1);
            auto faceCentWrite = data->Unstructured().faceCent.Write();
            auto faceNormWrite = data->Unstructured().faceMeanNorm.Write();
            auto faceAreaWrite = data->Unstructured().faceArea.Write();
            const auto fCent = faceCentWrite.View<R::FixedRows<3>>();
            const auto fNorm = faceNormWrite.View<R::FixedRows<3>>();
            const auto fArea = faceAreaWrite.View<R::FixedRows<1>>();
            OMP::ForSetupRows(0, view.NumFaceProc(), [&](index iFace)
            {
                if (view.IsPeriodic())
                {
                    const int zone = view.GetFaceZone(iFace);
                    // The zone encodes the canonical parent-zero -> parent-one
                    // map even if the local own-side Pbi is the base image.
                    codes(iFace, 0) = FaceIDIsPeriodicMain(zone) ? uint8_t(-zone)
                                        : FaceIDIsPeriodicDonor(zone) ? uint8_t(-zone) : 0;
                    DNDS_check_throw_info(codes(iFace, 0) < uint8_t(FacePeriodicCode::Composed),
                                          "a composed face transform requires an explicit shared registry");
                }
                tSmallCoords coords;
                view.GetCoordsOnFace(iFace, coords);
                const auto element = view.GetFaceElement(iFace);
                real integratedArea = 0;
                tPoint integratedNormal = tPoint::Zero(), geometricNormal = tPoint::Zero();
                {
                    // With midpoint RHS, put the integrated area and mean
                    // normal into its one sample, including curved faces.
                    const int faceMeasureOrder = intOrder == 1 ? geomOrder : intOrder;
                    const Quadrature measure(element, faceMeasureOrder);
                    for (int iG = 0; iG < measure.GetNumPoints(); ++iG)
                    {
                        const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, faceMeasureOrder, iG);
                        const auto jacobian = ShapeJacobianCoordD01Nj(coords, shape);
                        const tPoint normal = view.Dimension() == 2 ? FacialJacobianToNormVec<2>(jacobian) : FacialJacobianToNormVec<3>(jacobian);
                        const auto position = PPhysicsCoordD01Nj(coords, shape);
                        const real det = normal.norm();
                        DNDS_check_throw_info(std::isfinite(det) && det > 0, "FV face has zero measure");
                        DNDS_check_throw_info(!axisymmetric || position[1] >= 0, "negative axisymmetric face radius");
                        const real weight = measure.GetWeight(iG) * (axisymmetric ? position[1] : 1.);
                        integratedArea += det * weight;
                        integratedNormal += normal * weight;
                        geometricNormal += normal * measure.GetWeight(iG);
                        // Reuse this geometry pass for high-order RHS records.
                        // The midpoint record is filled after integrating the
                        // scalar area and mean normal; it needs no second pass.
                        if (faceIntOrder != 1)
                        {
                            const index iPoint = offset(iFace, 0) + iG;
                            for (int d = 0; d < 3; ++d)
                                point(iPoint, d) = position[d], point(iPoint, d + 3) = normal[d] / det;
                            point(iPoint, 6) = det * weight;
                        }
                    }
                    DNDS_check_throw_info(std::isfinite(integratedArea) && integratedArea >= 0, "invalid integrated face measure");
                }
                const tPoint center = PPhysicsCoordD01Nj(coords, Geom::Elem::GetCachedShapeAtQuadrature(element.type, 1, 0));
                // A face on the symmetry axis has zero weighted area but still
                // needs a valid geometric direction for boundary evaluation.
                if (axisymmetric && integratedArea == 0)
                    integratedNormal = geometricNormal;
                const real normalLength = integratedNormal.norm();
                DNDS_check_throw_info(std::isfinite(normalLength) && normalLength > 0, "degenerate FV mean face normal");
                integratedNormal /= normalLength;
                for (int d = 0; d < 3; ++d)
                    fCent(iFace, d) = center[d], fNorm(iFace, d) = integratedNormal[d];
                fArea(iFace, 0) = integratedArea;
                if (faceIntOrder == 1)
                {
                    const index iPoint = offset(iFace, 0);
                    for (int d = 0; d < 3; ++d)
                        point(iPoint, d) = center[d], point(iPoint, d + 3) = integratedNormal[d];
                    point(iPoint, 6) = integratedArea;
                }
            }); });
        if (source)
        {
            const auto move = [&](const R::Array<real> &old, R::Array<real> &next, index width, const char *name)
            { transfer->CopyCells(old, next, width, name); };
            move(source->_data->Unstructured().cellVolume, data->Unstructured().cellVolume, 1, "FV/cellVolume");
            move(source->_data->Unstructured().cellCent, data->Unstructured().cellCent, 3, "FV/cellCent");
            move(source->_data->Unstructured().cellBary, data->Unstructured().cellBary, 3, "FV/cellBary");
            move(source->_data->Unstructured().cellScale, data->Unstructured().cellScale, 1, "FV/cellScale");
            move(source->_data->Unstructured().cellMaxLenScale, data->Unstructured().cellMaxLenScale, 1, "FV/cellMaxLenScale");
            if (axisymmetric)
                move(source->_data->Unstructured().radialMoment, data->Unstructured().radialMoment, 3, "FV/radialMoment");
        }
        if (!options.wbapMirrorZones.empty())
        {
            // Every physical face counts toward the canonical boundary row, including excluded zones.
            const auto read = data->Unstructured().topology->AcquireRead();
            const auto view = read.View();
            DNDS::SortUnique(options.wbapMirrorZones);
            std::vector<std::uint8_t> flags;
            std::vector<LocalIndex> starts(data->cells.NumOwned());
            bool selected = false;
            for (index cell = 0; cell < data->cells.NumOwned(); ++cell)
            {
                starts[cell] = IndexBounds::Cast<LocalIndex>(flags.size(), "CFV boundary flag rows", mpi.rank);
                const auto faces = view.CellFaces(cell);
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                {
                    const auto face = faces[slot];
                    if (view.CellFaceOther(cell, face, slot) != UnInitIndex)
                        continue;
                    const bool mirror = std::binary_search(options.wbapMirrorZones.begin(), options.wbapMirrorZones.end(), view.GetFaceZone(face));
                    selected |= mirror;
                    flags.push_back(WithBoundaryFlag(0, BoundaryFaceFlag::WBAPMirror, mirror));
                }
            }
            if (selected)
            {
                const auto rows = IndexBounds::Cast<LocalIndex>(flags.size(), "CFV boundary flag rows", mpi.rank);
                R::Array<std::uint8_t> values(R::RowLayout::Dense(rows, 1));
                R::Array<LocalIndex> first(R::RowLayout::Dense(starts.size(), 1));
                {
                    auto v = values.Write();
                    auto f = first.Write();
                    std::copy(flags.begin(), flags.end(), v.View().data);
                    std::copy(starts.begin(), starts.end(), f.View().data);
                }
                data->Unstructured().boundaryFlags = std::make_shared<Detail::FiniteVolumeData::BoundaryFlags>(
                    std::move(options.wbapMirrorZones), std::move(values), std::move(first), data->Unstructured().faceMeanNorm, R::ExecutionContext::Host());
            }
        }
        // Optional owned-payload transfers and first-layer/smoothing halos
        // require one setup schedule even on ranks with no owned entities.
        if (options.collectivePreflight)
        {
            constexpr size_t count = 4 + INT_ORDER_MAX;
            std::array<int, 2 * count> schedule{};
            schedule[0] = options.nIterCellSmoothScale;
            schedule[1] = bool(source);
            if (options.wallDistance)
            {
                const auto &wall = *options.wallDistance;
                schedule[2] = wall.integrationOrder;
                schedule[3] = int(wall.replaceFirstLayerSamples) | (int(wall.retainFirstLayer) << 1);
            }
            communication->LocalStage([&]
                                      {
                for (const auto &rule : options.cellQuadratures)
                {
                    DNDS_check_throw_info(rule.order >= 1 && rule.order <= INT_ORDER_MAX, "invalid FV cell quadrature request");
                    schedule[3 + rule.order] |= 1 | (int(rule.fullLocal) << 1) | (int(rule.coordinates) << 2) | (int(rule.weights) << 3);
                } });
            for (size_t i = 0; i < count; ++i)
                schedule[count + i] = -schedule[i];
            MPI::AllreduceInPlace<MPI::Reduction::Max>(schedule, mpi.comm);
            for (size_t i = 0; i < count; ++i)
                DNDS_check_throw_info(schedule[i] == -schedule[count + i], "FV optional-geometry setup schedules differ across ranks");
        }
        data->halo.emplace(data->cells.BuildRowTransferPlan(communication));
        FiniteVolumePlan plan(data);
        auto quadratureRequests = options.cellQuadratures;
        if (options.wallDistance)
            quadratureRequests.push_back({options.wallDistance->integrationOrder, true, false, false});
        plan.Communication()->LocalStage([&]
                                         { PrepareCellQuadratures(*data, quadratureRequests, source ? plan.NumCell() : 0); });
        if (source)
            for (auto &[order, quadrature] : data->Unstructured().cellQuadratures)
            {
                const auto &old = source->VolumeQuadrature(order);
                const auto oldOffsets = old.Offsets().To(R::Device::Host());
                const auto read = oldOffsets.Read();
                std::vector<index> prefix(size_t(source->NumCell()) + 1);
                for (index i = 0; i <= source->NumCell(); ++i)
                    prefix[i] = read.View()(i, 0);
                const auto &ranges = transfer->CellChildren("FV/volumeQ" + std::to_string(order), std::move(prefix));
                const auto move = [&](const auto &input, auto &output, index width, const char *name)
                {
                    ranges.Copy(input, output, width);
                    transfer->Record("FV/volumeQ" + std::to_string(order) + "/" + name,
                                     IndexBounds::Multiply<uint64_t>(ranges.DestinationOffsets().back(), width * sizeof(real), "volume sample bytes"), true);
                };
                if (quadrature._request.coordinates)
                    move(old.Points(), quadrature._points, 3, "points");
                if (quadrature._request.weights)
                    move(old.Weights(), quadrature._weights, 1, "weights");
            }
        if (transfer)
        {
            if (!source)
                transfer->Record("FV/cellGeometry", 0, false, "rebuild policy");
            transfer->Record("FV/faceGeometry", 0, false, "rebuild canonical face order and active sides");
        }
        if (options.facePenaltyDistances)
            plan.Communication()->LocalStage([&]
                                             { ConstructFacePenaltyDistances(plan, data->Unstructured().facePenaltyDistances); });
        if (options.nIterCellSmoothScale)
        {
            if (source)
                transfer->CopyCells(source->_data->Unstructured().cellSmoothScaleFactors, data->Unstructured().cellSmoothScaleFactors, 1, "FV/cellSmoothScaleFactors");
            else
                ConstructCellSmoothScale(plan, data->Unstructured().cellSmoothScaleFactors, options.nIterCellSmoothScale);
        }
        if (options.wallDistance)
        {
            const auto &wall = *options.wallDistance;
            std::optional<R::ArrayPair<uint8_t>> firstLayer;
            if (wall.replaceFirstLayerSamples || wall.retainFirstLayer)
                firstLayer.emplace(WallDistanceSamples::BuildFirstLayerMask(*data->Unstructured().mesh, plan.Communication(),
                                                                            [&](int zone)
                                                                            { return std::find(wall.wallZones.begin(), wall.wallZones.end(), zone) != wall.wallZones.end(); }));
            const auto prepareWall = [&]
            { data->Unstructured().wallDistance.emplace(WallDistanceSamples::Construct(data->Unstructured().mesh, wall.integrationOrder, wall.minimumDistance,
                                                                                       firstLayer ? OptionalRef<const R::ArrayPair<uint8_t>>(*firstLayer) : OptionalRef<const R::ArrayPair<uint8_t>>{},
                                                                                       wall.firstLayerMethod, wall.retainFirstLayer, wall.replaceFirstLayerSamples, wall.centerQuadratureSamples,
                                                                                       &data->Unstructured().cellQuadratures.at(wall.integrationOrder).PointLayout(),
                                                                                       wall.integrationOrder == data->faceIntOrder ? &data->Unstructured().faceOffsets : nullptr,
                                                                                       source ? &*source->WallDistance() : nullptr, transfer)); };
            if (transfer)
                prepareWall();
            else
                plan.Communication()->LocalStage(prepareWall);
        }
        return plan;
    }
    void FiniteVolumePlan::Validate() const
    {
        DNDS_check_throw_info(_data, "finite-volume plan was moved");
        _data->Validate();
    }
    FiniteVolumeRead FiniteVolumePlan::AcquireRead(R::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(context.device == Device(), "FV metric read context differs from placement");
        return FiniteVolumeRead(_data, context);
    }
    const R::Array<real> &FiniteVolumePlan::CellVolumes() const { return _data->Unstructured().cellVolume; }
    const R::Array<real> &FiniteVolumePlan::CellCenters() const { return _data->Unstructured().cellCent; }
    const R::Array<real> &FiniteVolumePlan::CellBarycenters() const { return _data->Unstructured().cellBary; }
    const R::Array<real> &FiniteVolumePlan::CellScales() const { return _data->Unstructured().cellScale; }
    const R::Array<real> &FiniteVolumePlan::CellMaxLenScale() const { return _data->Unstructured().cellMaxLenScale; }
    const R::Array<real> &FiniteVolumePlan::CellSmoothScaleFactors() const
    {
        static const R::Array<real> absent;
        return _data->IsUnstructured() ? _data->Unstructured().cellSmoothScaleFactors : absent;
    }
    int FiniteVolumePlan::CellSmoothScaleIterations() const { return _data->options.nIterCellSmoothScale; }
    const R::Array<real> &FiniteVolumePlan::FacePenaltyDistances() const { return _data->Unstructured().facePenaltyDistances; }
    const std::optional<WallDistanceSamples> &FiniteVolumePlan::WallDistance() const
    {
        return std::visit([](const auto &payload) -> const std::optional<WallDistanceSamples> &
                          { return payload.wallDistance; }, _data->payload);
    }
    const R::Array<LocalIndex> &FiniteVolumePlan::CellFaceOffsets() const
    {
        Validate();
        std::call_once(_data->Unstructured().cellFaceOffsetsOnce, [&]
                       {
            if (_data->Unstructured().cellFaceOffsets)
                return;
            const auto meshRead = _data->Unstructured().mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto mesh = meshRead.HostView();
            std::optional<Geom::TreeOverset::ActiveCellFaces::Read> active;
            if (_data->options.activity)
                active.emplace(_data->options.activity->AcquireRead());
            const auto activity = active ? active->HostView() : Geom::TreeOverset::ActiveCellFacesView{};
            R::Array<LocalIndex> offsets(R::RowLayout::Dense(NumCell() + 1, 1));
            {
                auto write = offsets.Write();
                const auto values = write.View<R::FixedRows<1>>();
                OMP::ExclusivePrefixRows<LocalIndex>(NumCell(),
                    [&](index row) -> index { return active ? index(activity.CellFaces(row).size()) : index(mesh.CellFaces(row).size()); },
                    [&](index row, index value) { values(row, 0) = value; },
                    "CFV owned cell-face incidence offsets");
            }
            if (Device() != R::Device::Host())
                offsets = offsets.To(Device(), {Device(), nullptr});
            offsets.SetName("CFV/metrics/cellFaceOffsets", DNDS_ALLOCATION_SITE());
            _data->Unstructured().cellFaceOffsets.emplace(std::move(offsets)); });
        return *_data->Unstructured().cellFaceOffsets;
    }
    const R::Array<real> &FiniteVolumePlan::FaceQuadrature() const { return _data->Unstructured().faceQuadrature; }
    const R::Array<real> &FiniteVolumePlan::FaceCenters() const { return _data->Unstructured().faceCent; }
    const R::Array<real> &FiniteVolumePlan::FaceMeanNormals() const { return _data->Unstructured().faceMeanNorm; }
    BoundaryFaceFlagsView FiniteVolumePlan::BoundaryFlags() const
    {
        return _data->Unstructured().boundaryFlags ? _data->Unstructured().boundaryFlags->View() : BoundaryFaceFlagsView{};
    }
    bool FiniteVolumePlan::SameBoundaryFlags(const FiniteVolumePlan &other) const
    {
        if (IsCartesian() || other.IsCartesian())
            return IsCartesian() && other.IsCartesian() && _data->options.wbapMirrorZones == other._data->options.wbapMirrorZones;
        const auto &a = _data->Unstructured().boundaryFlags;
        const auto &b = other._data->Unstructured().boundaryFlags;
        return a == b || (a && b && a->zones == b->zones);
    }
    const R::Array<real> &FiniteVolumePlan::FaceAreas() const { return _data->Unstructured().faceArea; }
    const R::Array<real> &FiniteVolumePlan::RadialMoments() const { return _data->Unstructured().radialMoment; }
    const R::Array<LocalIndex> &FiniteVolumePlan::FaceOffsets() const { return _data->Unstructured().faceOffsets; }
    const R::Array<uint8_t> &FiniteVolumePlan::FacePeriodicCodes() const { return _data->Unstructured().facePeriodicCodes; }
    std::optional<R::Array<index>> FiniteVolumePlan::SharedFaceNeighbors() const
    {
        Validate();
        return _data->Unstructured().topology->SharedOwnedNeighbors();
    }
    R::Array<index> FiniteVolumePlan::PackedFaceNeighbors(index incidences) const
    {
        Validate();
        return _data->Unstructured().topology->PackedOwnedNeighbors(incidences);
    }
    const R::Array<FacePeriodicParameters> &FiniteVolumePlan::PeriodicParameters() const { return _data->Unstructured().periodicParameters; }
    FiniteVolumeTopologyRead FiniteVolumePlan::AcquireTopologyRead() const
    {
        Validate();
        return FiniteVolumeTopologyRead(_data);
    }
    MeshReadAccess FiniteVolumePlan::AcquireMeshRead(bool wallDistance) const
    {
        auto requirements = MeshReadRequirements::CellFlux();
        requirements.wallDistance = wallDistance;
        auto guard = _data->Unstructured().mesh->AcquireRead(requirements);
        Validate(); // The retained generation excludes mutation during validation.
        return guard;
    }
    R::Device FiniteVolumePlan::Device() const { return _data->Device(); }
    FiniteVolumePlan FiniteVolumePlan::PlacedReconstructionGeometry(R::Device device, R::ExecutionContext context,
                                                                    bool full, bool centers, bool facePrefix, bool mirror) const
    {
        if (full)
            return Placed(device, context);
        (void)CellFaceOffsets();
        auto selected = std::make_shared<Detail::FiniteVolumeData>(*_data);
        const auto clear = [](auto &array)
        { array = R::Array<typename std::decay_t<decltype(array)>::value_type>(array.Layout().WithRowCount(0)); };
        clear(selected->Unstructured().cellVolume);
        clear(selected->Unstructured().cellBary);
        clear(selected->Unstructured().cellMaxLenScale);
        clear(selected->Unstructured().cellSmoothScaleFactors);
        clear(selected->Unstructured().radialMoment);
        clear(selected->Unstructured().faceQuadrature);
        clear(selected->Unstructured().faceCent);
        clear(selected->Unstructured().faceArea);
        clear(selected->Unstructured().facePenaltyDistances);
        clear(selected->Unstructured().facePeriodicCodes);
        clear(selected->Unstructured().periodicParameters);
        if (!centers)
        {
            clear(selected->Unstructured().cellCent);
            clear(selected->Unstructured().cellScale);
        }
        if (!facePrefix)
            selected->Unstructured().faceOffsets = R::Array<LocalIndex>(R::RowLayout::Dense(0, 1));
        if (!mirror)
        {
            selected->Unstructured().boundaryFlags.reset();
            clear(selected->Unstructured().faceMeanNorm);
        }
        selected->Unstructured().wallDistance.reset();
        selected->Unstructured().cellQuadratures.clear();
        selected->Unstructured().topology.reset();
        // This private publication is used only through the requested VR
        // capabilities. It owns exactly their geometry, including the shared
        // incidence prefix; a sweep-only placement does not upload full FV.
        return FiniteVolumePlan(std::move(selected)).Placed(device, context);
    }
    FiniteVolumePlan FiniteVolumePlan::Placed(R::Device device, R::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(!_data->options.activity || device == R::Device::Host(), "overset metrics require CPU execution");
        if (device == Device())
        {
            DNDS_check_throw_info(context.device == device, "FV placement context differs from unchanged placement");
            return *this;
        }
        if (IsCartesian())
            (void)CellWorkPartition();
        auto data = std::make_shared<Detail::FiniteVolumeData>(*_data, device, context);
        data->Validate();
        return FiniteVolumePlan(std::move(data));
    }
    index FiniteVolumePlan::NumCell() const { return _data->cells.NumOwned(); }
    MPI_Comm FiniteVolumePlan::Communicator() const { return _data->communication->Communicator(); }
    index FiniteVolumePlan::NumCellProc() const { return _data->cells.NumLocal(); }
    index FiniteVolumePlan::NumFaceProc() const { return _data->NumFaces(); }
    int FiniteVolumePlan::Dimension() const { return _data->dim; }
    bool FiniteVolumePlan::Axisymmetric() const { return _data->axisymmetric; }
    const EntitySpace &FiniteVolumePlan::Cells() const { return _data->cells; }
    FVField FiniteVolumePlan::BuildField(index width) const
    {
        Validate();
        DNDS_check_throw_info(width > 0, "FV field width must be positive");
        FVField field(_data->dofs, R::RowLayout::Dense(NumCell(), width), Device());
        // Runtime allocation publishes zero-initialized device buffers. Keep
        // the existing explicit CPU initialization/version behavior unchanged.
        if (Device() == R::Device::Host())
            Detail::Zero(field);
        return field;
    }
    FVField FiniteVolumePlan::BuildField(R::RowLayout prototype) const
    {
        return BuildField(std::move(prototype), Device());
    }
    FVField FiniteVolumePlan::BuildField(R::RowLayout prototype, R::Device device) const
    {
        Validate();
        DNDS_check_throw_info(!prototype.IsVariable() && prototype.Width() > 0, "FV fields require a uniform physical table");
        return FVField(_data->dofs, std::move(prototype), device);
    }
    void FiniteVolumePlan::ValidateField(const FVField &field, index width) const
    {
        Validate();
        field.Validate();
        DNDS_check_throw_info(field.Space().Same(_data->dofs) && index(field.Width()) == width && field.Device() == Device(),
                              "FV field belongs to another plan/order or has the wrong width/placement");
    }
    R::TransferBinding FiniteVolumePlan::BindHalo(FVField &field, R::TransferOptions options) const
    {
        _data->communication->LocalStage([&]
                                         { ValidateField(field, field.Width()); });
        const auto transport = options.provider ? R::TransferTransport::DevicePacked : R::TransferTransport::Direct;
        return R::PayloadPlan(*_data->halo, field.Owned().Layout(), field.Ghost().Layout(), R::ElementSchema::Arithmetic<real>())
            .Bind(field.Owned(), field.Ghost(), transport, std::move(options));
    }
    Algebra::DofHalo<> FiniteVolumePlan::BindTrackedHalo(FVField &field, R::TransferOptions options) const
    {
        _data->communication->LocalStage([&]
                                         { ValidateField(field, field.Width()); });
        const auto transport = options.provider ? R::TransferTransport::DevicePacked : R::TransferTransport::Direct;
        return Algebra::DofHalo<>(field, *_data->halo, std::move(options), transport);
    }
    real FiniteVolumePlan::GetCellVol(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellVolume.Read();
            return read.View<R::FixedRows<1>, true>()(cell, 0);
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellVol(cell); });
    }
    tPoint FiniteVolumePlan::GetCellCent(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellCent.Read();
            const auto view = read.View<R::FixedRows<3>, true>();
            return {view(cell, 0), view(cell, 1), view(cell, 2)};
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellCent(cell); });
    }
    tPoint FiniteVolumePlan::GetCellBary(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellBary.Read();
            const auto view = read.View<R::FixedRows<3>, true>();
            return {view(cell, 0), view(cell, 1), view(cell, 2)};
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellBary(cell); });
    }
    real FiniteVolumePlan::GetCellScale(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellScale.Read();
            return read.View<R::FixedRows<1>, true>()(cell, 0);
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellScale(cell); });
    }
    real FiniteVolumePlan::GetCellMaxLenScale(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellMaxLenScale.Read();
            return read.View<R::FixedRows<1>, true>()(cell, 0);
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellMaxLenScale(cell); });
    }
    Runtime::Array<real> FiniteVolumePlan::BuildCellMaxLenScale() const
    {
        Validate();
        DNDS_check_throw_info(Device() == R::Device::Host(), "BuildCellMaxLenScale requires host FV metrics");
        (void)_data->Unstructured();
        Runtime::Array<real> result(Runtime::RowLayout::Dense(NumCellProc(), 1));
        result.SetName("CFV/metrics/cellMaxLengthScale", DNDS_ALLOCATION_SITE());
        const auto read = _data->Unstructured().cellMaxLenScale.Read();
        auto write = result.Write();
        const auto src = read.View<R::FixedRows<1>>();
        const auto dst = write.View<R::FixedRows<1>>();
        OMP::ForRows(0, NumCellProc(), [&](index iCell)
                     { dst(iCell, 0) = src(iCell, 0); });
        return result;
    }
}
