#include "Cauchy/Discretization/VolumeSourceGeometry.hpp"

namespace DNDS::Cauchy
{
    VolumeSourceGeometryRead::VolumeSourceGeometryRead(const CFV::FiniteVolumePlan &metrics,
                                                       const CFV::CellPolynomialSampling *sampling, int order, bool needQuadrature, Runtime::ExecutionContext context)
        : _metrics(metrics.AcquireRead(context))
    {
        if (needQuadrature)
        {
            if (sampling)
            {
                sampling->ValidateFor(metrics, order);
                _sampling.emplace(sampling->AcquireRead(context));
            }
            else
                _quadrature.emplace(metrics.AcquireVolumeQuadratureRead(order, context));
        }
        _metrics.VisitCells([&](const auto &cells)
                            {
            using Cells = std::decay_t<decltype(cells)>;
            using Sampling = std::conditional_t<std::is_same_v<Cells, CFV::StoredFiniteVolumeCellView>, CFV::StoredCellPolynomialSamplingView,
                std::conditional_t<std::is_same_v<Cells, CFV::CartesianFiniteVolumeCellView<2>>, CFV::CartesianCellPolynomialSamplingView<2>, CFV::CartesianCellPolynomialSamplingView<3>>>;
            VolumeSourceGeometryT<Cells, Sampling> view;
            view.cells = cells;
            view.solid = _metrics.SolidRecords();
            view.quadrature = needQuadrature;
            if (_sampling)
                _sampling->VisitTyped([&](const auto &source)
                {
                    if constexpr (std::is_same_v<Sampling, std::decay_t<decltype(source)>>)
                    {
                        view.sampling = source;
                        view.reconstructed = true;
                    }
                });
            bool assignedQuadrature = false;
            if (_quadrature)
                _quadrature->VisitTyped([&](const auto &source)
                {
                    if constexpr (std::is_same_v<std::decay_t<decltype(view.sampling.quadrature)>, std::decay_t<decltype(source)>>)
                    {
                        view.sampling.quadrature = source;
                        assignedQuadrature = true;
                    }
                });
            DNDS_check_throw_info(!_sampling || view.reconstructed, "source sampling backend differs from FV geometry");
            DNDS_check_throw_info(!_quadrature || assignedQuadrature, "source quadrature backend differs from FV geometry");
            view.ValidateDevice(context.device);
            _view = view; });
    }
    void VolumeSourceGeometryRead::Complete(Runtime::Completion completion)
    {
        if (_sampling)
            _sampling->Complete(completion);
        if (_quadrature)
            _quadrature->Complete(completion);
        _metrics.Complete(completion);
    }
}
