#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::CFV::Detail
{
    struct CartesianBasisReadData;
    class CartesianBasisRead
    {
        std::shared_ptr<CartesianBasisReadData> _source;
        std::variant<CartesianPointBasisView<2>, CartesianPointBasisView<3>> _view;
        explicit CartesianBasisRead(const struct CartesianBasisPublication &, Runtime::ExecutionContext);
        void CheckReadable() const;
        friend struct CartesianBasisPublication;

    public:
        CartesianBasisRead(const CartesianBasisRead &) = delete;
        CartesianBasisRead &operator=(const CartesianBasisRead &) = delete;
        CartesianBasisRead(CartesianBasisRead &&) noexcept = default;
        CartesianBasisRead &operator=(CartesianBasisRead &&) noexcept = default;
        template <class F>
        decltype(auto) VisitTyped(F &&fn) const
        {
            CheckReadable();
            return std::visit(std::forward<F>(fn), _view);
        }
        void Complete(Runtime::Completion);
        void Wait();
        Math::ReconstructionBasisView FaceBasis(index face, int side, index point, int derivativeOrder, Math::SmallMatrix &scratch) const;
    };

    /// Independent immutable sampling operands. No reconstruction operator
    /// bank, per-cell moments, basis rows or numerical metric cache is retained.
    struct CartesianBasisPublication
    {
        FiniteVolumePlan metrics;
        Runtime::Array<Math::CartesianTaylorBasisParameters> parameters;
        Runtime::Array<real> referenceFaceBasis;
        int cachedDerivatives = 0;
        index facePoints = 0;
        int degree, modes;
        bool identityAxes;
        CartesianBasisPublication(FiniteVolumePlan, Runtime::Array<Math::CartesianTaylorBasisParameters>, int degree, bool identityAxes,
                                  Runtime::Array<real> referenceFaceBasis, int cachedDerivatives, index facePoints);
        void Validate() const;
        Runtime::Device Device() const { return metrics.Device(); }
        std::shared_ptr<const CartesianBasisPublication> Placed(Runtime::Device, Runtime::ExecutionContext) const;
        CartesianBasisRead AcquireRead(Runtime::ExecutionContext context = {}) const;
    };

    /// Capture independently retained host sampling operands, including when
    /// the source reconstruction has released its CFV host operator payloads.
    std::shared_ptr<const CartesianBasisPublication> CaptureCartesianBasis(
        const FiniteVolumePlan &, const std::shared_ptr<const ReconstructionData> &, Runtime::ExecutionContext = {});
}
