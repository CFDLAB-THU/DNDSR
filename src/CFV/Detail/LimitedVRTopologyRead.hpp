#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Detail/LimitedVRKernels.hpp"

namespace DNDS::CFV::Detail
{
    /// Submission scope pins the same mesh publication as the FV plan. Stored
    /// incidence buffers are read only for the unstructured alternative.
    class LimitedVRTopologyRead
    {
        FiniteVolumeRead _geometry;
        std::optional<Runtime::Array<LocalIndex>::ReadLease> _offsets;
        std::optional<Runtime::Array<index>::ReadLease> _neighbors;
        std::optional<Runtime::Array<uint8_t>::ReadLease> _boundary;
        std::variant<LimitedVRStencilView, CartesianLimitedVRStencilView> _view;

    public:
        LimitedVRTopologyRead(const FiniteVolumePlan &metrics, const Runtime::Array<index> &neighbors,
                              const Runtime::Array<uint8_t> &boundary, Runtime::ExecutionContext context)
            : _geometry(metrics.AcquireRead(context))
        {
            _geometry.VisitTyped([&](const auto &metric)
                                 {
                if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, FiniteVolumeHostView>)
                {
                    _offsets.emplace(metrics.CellFaceOffsets().Read(context));
                    _neighbors.emplace(neighbors.Read(context));
                    _boundary.emplace(boundary.Read(context));
                    _view = LimitedVRStencilView{_offsets->View<Runtime::FixedRows<1>>(),
                        _neighbors->View<Runtime::FixedRows<1>>(), _boundary->View<Runtime::FixedRows<1>>()};
                }
                else
                    _view = CartesianLimitedVRStencilView{metric.activeFaces.active, metric.activeFaces.faces}; });
            std::visit([&](const auto &view)
                       { view.ValidateDevice(context.device); }, _view);
        }
        template <class F>
        decltype(auto) Visit(F &&function) const
        {
            return std::visit(std::forward<F>(function), _view);
        }
        void Complete(const Runtime::Completion &completion)
        {
            _geometry.Complete(completion);
            if (_offsets)
                _offsets->Complete(completion);
            if (_neighbors)
                _neighbors->Complete(completion);
            if (_boundary)
                _boundary->Complete(completion);
        }
    };
}
