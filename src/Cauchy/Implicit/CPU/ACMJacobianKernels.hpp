#pragma once
#include "Cauchy/Implicit/JacobianAssemblyMap.hpp"
#include "Cauchy/Config/LocalRows.hpp"
#include "Cauchy/Discretization/EquationPhysicsProfile.hpp"

#include "Cauchy/Implicit/ACMJacobianRow.hpp"
#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Discretization/FiniteVolumeViews.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "Cauchy/Physics/ACMFlux.hpp"
#include "Physics/RANS/Point.hpp"
#include "DNDS/Algebra/BlockMatrixStorage.hpp"
#include "DNDS/Algebra/DofComponentView.hpp"
#include <array>
#include <algorithm>
#include <cmath>

namespace DNDS::Cauchy::CPU
{
    template <class Stencil>
    struct ACMJacobianPreparationT
    {
        ACM::Parameters physics;
        Stencil stencil;
        SpanView<const BoundaryCondition> conditions;
        Algebra::DofComponentView<const real> input;
        RHSScalarView tau, radius;
        decltype(WallDistanceView::cellMean) wallMean;
        Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> diagonal;
        Algebra::BlockMatrixArrayView<real> offDiagonal;
        real physicalInverseDt, residualScale;
        std::array<bool, 6> active;
        EquationPhysicsProfile profile;
        bool physicalBoundary = true;
        RigidFrameParameters frame;
        RHSScalarView incoming;
        LocalRowSelection rows;
        /// The additive source entrance initialized this diagonal row.
        /// Laminar source-free requests may leave it uninitialized.
        bool sourcePrepared = false;
        JacobianAssemblyMap mapping{};
        RHSScalarView shiftedWallCenters{};
    };
    using ACMJacobianPreparation = ACMJacobianPreparationT<FiniteVolumeStencilView>;
    template <class Stencil>
    NumericalStatus PrepareACMFluxJacobian(const ACMJacobianPreparationT<Stencil> &) noexcept;
    inline NumericalStatus PrepareACMFluxJacobian(const ACMJacobianPreparation &request) noexcept
    {
        return PrepareACMFluxJacobian<FiniteVolumeStencilView>(request);
    }
}
