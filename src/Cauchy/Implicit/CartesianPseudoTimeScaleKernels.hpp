#pragma once

#include "CFV/Plans/CartesianFiniteVolumeView.hpp"
#include "DNDS/Runtime/Array/Array.hpp"

namespace DNDS::Cauchy::Detail
{
    enum class PseudoTimeScaleOperation
    {
        Initialize,
        Filter,
        Normalize
    };
    template <int dim>
    struct CartesianPseudoTimeScaleView
    {
        CFV::CartesianFiniteVolumeView<dim> geometry;
        Runtime::PairReadView<real> input;
        Runtime::ArrayView<real> output;
        PseudoTimeScaleOperation operation;

        DNDS_DEVICE_CALLABLE real Initial(index cell) const
        {
            real area = 0;
            const auto topology = geometry.BorrowTopology();
            for (const auto &link : topology.ActiveIncidences(cell))
                area += geometry.GetFaceArea(link.face);
            return geometry.GetCellVol(cell) / (area + verySmallReal);
        }
        DNDS_DEVICE_CALLABLE void Run(index cell) const
        {
            const auto topology = geometry.BorrowTopology();
            if (!topology.IsActive(cell))
            {
                output(cell, 0) = 1;
                return;
            }
            if (operation == PseudoTimeScaleOperation::Initialize)
            {
                output(cell, 0) = Initial(cell);
                return;
            }
            const real h = input(cell, 0);
            if (operation == PseudoTimeScaleOperation::Normalize)
            {
                output(cell, 0) = h / Initial(cell);
                return;
            }
            real sum = 0, count = 0;
            const auto faces = topology.ActiveIncidences(cell);
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                const index other = faces[slot].neighbor;
                if (other == UnInitIndex)
                    continue;
                sum += input(other, 0);
                ++count;
            }
            output(cell, 0) = count ? std::fmin(h, (sum + count * h) / (2 * count)) : h;
        }
    };
#ifdef DNDS_USE_CUDA
    void LaunchCartesianPseudoTimeScale(Runtime::ExecutionContext, const CartesianPseudoTimeScaleView<2> &);
    void LaunchCartesianPseudoTimeScale(Runtime::ExecutionContext, const CartesianPseudoTimeScaleView<3> &);
#endif
}
