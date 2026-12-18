#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"

namespace DNDS::Cauchy
{
    void FiniteVolume::Data::BuildPositivityQuadrature(bool limitedVR)
    {
        (void)limitedVR;
        if (!reconstruction || !settings.numerics.positivity)
            return;
        const int order = settings.numerics.RHSIntegrationOrder();
        // Setup counts precede the Cauchy stencil publication. Borrow the
        // authoritative CFV numerical topology without freezing it early.
        std::optional<CFV::FiniteVolumeTopologyRead> topologyRead;
        if (!metrics.IsCartesian())
            topologyRead.emplace(metrics.AcquireTopologyRead());
        const auto metricRead = metrics.AcquireRead();
        const auto volumeRead = metrics.AcquireVolumeQuadratureRead(order);
        Detail::ModalPositivityQuadrature prepared;
        metricRead.VisitTyped([&](const auto &view)
                              { volumeRead.VisitTyped([&](const auto &volume)
                                                      {
                for (index cell = 0; cell < metrics.NumCell(); ++cell)
                {
                    if (!volume.IsActive(cell)) continue;
                    index points = volume.End(cell) - volume.Begin(cell);
                    const auto faces = [&]
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(view)>, CFV::FiniteVolumeHostView>)
                            return topologyRead->View().CellFaces(cell);
                        else
                            return view.NumericalTopology().Faces(cell);
                    }();
                    for (const auto face : faces)
                        points = IndexBounds::Add<index>(points, view.FaceQuadratureEnd(face) - view.FaceQuadratureBegin(face), "Cauchy positivity queries per cell");
                    prepared.rows = IndexBounds::Add<index>(prepared.rows, points, "Cauchy logical positivity queries");
                    prepared.maximumCellPoints = std::max(prepared.maximumCellPoints, points);
                } }); });
        maximumPositivityPoints = prepared.maximumCellPoints;
        if (!quadrature.volumeSampling)
            quadrature.volumeSampling.emplace(metrics, *reconstruction, order, 0);
        quadrature.positivity = prepared;
    }
}
