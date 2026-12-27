#include "RankLinearGeometry.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/CartesianStencilGeometry.hpp"
#include <map>

namespace DNDS::Cauchy
{
    RankLinearGeometry::RankLinearGeometry(const FiniteVolume &fv)
    {
        const auto &metrics = fv.Metrics();
        const auto read = metrics.AcquireRead();
        const auto owned = metrics.NumCell();
        active.resize(owned);
        const bool strengths = fv.Settings().implicit.linear.method == "amgx";
        if (strengths)
            length.resize(owned);
        read.VisitCells([&](const auto &metric)
                        {
            for(index i=0;i<owned;++i)
            {
                active[i]=metric.IsActive(i);
                if (strengths)
                    length[i]=std::pow(metric.GetCellVol(i),1./metrics.Dimension());
            } });
        if (fv.HasInterfaces())
        {
            const bool center = fv.Settings().numerics.reconstruction != "variational";
            const auto points = center ? fv.BoundaryFaces() : fv.BoundaryPoints();
            const auto auxiliary = fv.AuxiliaryFaces();
            samples.resize(points.size());
            read.VisitTyped([&](const auto &metric)
                            {
                std::map<index,real> sum;
                for(size_t i=0;i<points.size();++i)
                {
                    const auto &p=points[i];
                    if (!p.interface) continue;
                    const auto it=std::lower_bound(auxiliary.begin(),auxiliary.end(),p.face);
                    DNDS_check_throw_info(it!=auxiliary.end() && *it==p.face,"missing receiver auxiliary face");
                    const real w=center?metric.GetFaceArea(p.face):metric.GetFaceWeight(metric.FaceQuadratureBegin(p.face)+p.quadrature);
                    samples[i]={index(it-auxiliary.begin()),w,0};
                    if (strengths) sum[p.face]+=std::abs(w);
                }
                if (strengths)
                    for (size_t i=0;i<points.size();++i)
                        if (points[i].interface)
                        {
                            const auto face=points[i].face;
                            DNDS_check_throw_info(sum.at(face)>0,"empty receiver quadrature");
                            samples[i].aggregation=metric.GetFaceArea(face)*std::abs(samples[i].flux)/sum.at(face);
                        } });
        }
        if (!strengths)
            return;
        const auto columns = fv.JacobianColumns();
        conductance.resize(owned);
        const auto accumulate = [&](const auto &topology, const auto &metric)
        {
            for (index i = 0; i < owned; ++i)
            {
                if (!active[i])
                    continue;
                const auto &row = columns.at(i);
                auto &weights = conductance[i];
                weights.resize(row.size());
                const auto faces = topology.CellFaces(i);
                for (rowsize k = 0; k < faces.size(); ++k)
                {
                    const index face = faces[k], other = topology.CellFaceOther(i, face, k);
                    if (other == UnInitIndex || other == i || !metric.IsActive(other))
                        continue;
                    const auto it = std::find(row.begin(), row.end(), other);
                    DNDS_check_throw_info(it != row.end(), "missing ordinary strength slot");
                    const auto pair = topology.FaceCells(face);
                    const auto distance = (metric.periodic.OtherPoint(face, 0, metric.GetCellCent(pair[1])) - metric.GetCellCent(pair[0])).norm();
                    DNDS_check_throw_info(distance > 0 && std::isfinite(distance), "invalid ordinary center distance");
                    weights[it - row.begin()] += metric.GetFaceArea(face) / distance;
                }
            }
        };
        read.VisitTyped([&](const auto &metric)
                        {
            using Metric=std::decay_t<decltype(metric)>;
            if constexpr(std::is_same_v<Metric,CFV::FiniteVolumeHostView>)
            {
                const auto topology=metrics.AcquireTopologyRead();
                accumulate(topology.View(),metric);
            }
            else
            {
                constexpr int dim=std::is_same_v<Metric,CFV::CartesianFiniteVolumeView<2>>?2:3;
                accumulate(CartesianStencilTopologyView<dim>{metric.NumericalTopology()},CartesianStencilMetricView<dim>::From(metric));
            } });
    }
}
