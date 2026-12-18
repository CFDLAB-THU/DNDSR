#pragma once

#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "CFV/Plans/CellPolynomialSampling.hpp"
#include "CFV/CPU/ReconstructionBasisKernels.hpp"

namespace DNDS::Cauchy
{
    /// Resolve geometry-associated polynomial providers once at the facade
    /// boundary. Numerical loops carry concrete borrowed views, never variants.
    template <class Stencil>
    struct StencilBasisTraits;

    template <>
    struct StencilBasisTraits<FiniteVolumeStencilView>
    {
        using HostFaceBasis = CFV::ReconstructionBasisEvaluationView;
        using PointBasis = CFV::ReconstructionPointBasisView;
        using VolumeSampling = CFV::StoredCellPolynomialSamplingView;
    };

    template <int dim>
    struct StencilBasisTraits<CartesianFiniteVolumeStencilView<dim>>
    {
        using HostFaceBasis = CFV::CartesianPointBasisView<dim>;
        using PointBasis = CFV::CartesianPointBasisView<dim>;
        using VolumeSampling = CFV::CartesianCellPolynomialSamplingView<dim>;
    };

    DNDS_DEVICE_CALLABLE inline int PointBasisModeCount(const CFV::ReconstructionPointBasisView &basis)
    {
        return basis.polynomial.size - 1;
    }
    template <int dim>
    DNDS_DEVICE_CALLABLE int PointBasisModeCount(const CFV::CartesianPointBasisView<dim> &basis)
    {
        return basis.modes;
    }

    template <class Stencil>
    typename StencilBasisTraits<Stencil>::PointBasis ReadStencilPointBasis(const CFV::ReconstructionBasisRead &read)
    {
        using Basis = typename StencilBasisTraits<Stencil>::PointBasis;
        std::optional<Basis> result;
        read.VisitTyped([&](const auto &basis)
                        {
            if constexpr (std::is_same_v<std::decay_t<decltype(basis)>, Basis>)
                result = basis; });
        DNDS_check_throw_info(result, "reconstruction basis does not match the numerical stencil type");
        return *result;
    }

    template <class Stencil>
    typename StencilBasisTraits<Stencil>::HostFaceBasis ReadStencilHostBasis(const CFV::ReconstructionBasisRead &read)
    {
        if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
            return read.EvaluationView();
        else
            return ReadStencilPointBasis<Stencil>(read);
    }

    /// Preserve the stored cache fast path and its arithmetic. Cartesian
    /// matrices use bounded caller scratch; coordinates/scale come from keys.
    template <class Stencil>
    CFV::Math::ReconstructionBasisView EvaluateStencilFaceBasis(
        const Stencil &stencil, const typename StencilBasisTraits<Stencil>::HostFaceBasis &basis,
        index face, int side, index point, int derivativeOrder, CFV::Math::SmallMatrix &scratch)
    {
        if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
            return CFV::CPU::EvaluateFaceBasis(basis, face, side, point, derivativeOrder, scratch);
        else
            return CFV::CPU::EvaluateFaceBasis(basis, stencil.metric.Geometry(), face, side, point, derivativeOrder, scratch);
    }
}
