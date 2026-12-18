#include "CFV/CPU/DistributedInterfaceSamplingKernels.hpp"
#include "DNDS/Core/Errors.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV::CPU
{
    template <class Barycenter>
    static void Evaluate(const Detail::DirectDonorSamplingView &request, Barycenter &&barycenter)
    {
        request.ValidateDevice(Runtime::Device::Host());
        DNDS_assert_info(request.dimension >= 0 && request.dimension <= 3 &&
                             request.cells.RowCount() == request.output.RowCount(),
                         "invalid direct donor sampling request");
        OMP::ForRows(0, request.output.RowCount(), [&](index iQuery)
                     {
            const index iCell = request.cells(iQuery, 0);
            const Geom::tPoint center = request.gradient ? barycenter(iCell) : Geom::tPoint::Zero().eval();
            for (index j = 0; j < request.output.Width(); ++j)
            {
                real value = request.means(iCell, j);
                if (request.gradient)
                    for (int d = 0; d < request.dimension; ++d)
                        value += request.gradients(
                                     iCell, j * request.dimension + d) *
                                 (request.points(iQuery, d) - center[d]);
                request.output(iQuery, j) = value;
            } });
    }

    void EvaluateDirectDonors(const Detail::DirectDonorSamplingView &request)
    {
        Evaluate(request, [&](index cell) -> Geom::tPoint
                 { return {request.cellBary(cell, 0), request.cellBary(cell, 1), request.cellBary(cell, 2)}; });
    }

    template <int dim>
    void EvaluateDirectDonors(const Detail::DirectDonorSamplingView &request, const CartesianFiniteVolumeView<dim> &metric)
    {
        Evaluate(request, [&](index cell)
                 { return metric.GetCellBary(cell); });
    }
    template void EvaluateDirectDonors(const Detail::DirectDonorSamplingView &, const CartesianFiniteVolumeView<2> &);
    template void EvaluateDirectDonors(const Detail::DirectDonorSamplingView &, const CartesianFiniteVolumeView<3> &);
}
