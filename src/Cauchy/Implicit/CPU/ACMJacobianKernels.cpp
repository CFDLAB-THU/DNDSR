#include "Cauchy/Implicit/CPU/ACMJacobianKernels.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy::CPU
{
    template <int C, class Stencil>
    static NumericalStatus Assemble(const ACMJacobianPreparationT<Stencil> &request)
    {
        return OMP::ForRowsStatus(0, request.rows.RowCount(), [&](index slot)
                                  { return ACM::AssembleRow<C>(request, request.stencil, request.rows.RowAt(slot), request.mapping); });
    }
    template <class Stencil>
    NumericalStatus PrepareACMFluxJacobian(const ACMJacobianPreparationT<Stencil> &request) noexcept
    {
        switch (request.profile)
        {
        case EquationPhysicsProfile::ACM:
            if (request.input.ComponentNumber() == 4)
                return Assemble<4>(request);
            break;
        case EquationPhysicsProfile::ACMSA:
            if (request.input.ComponentNumber() == 5)
                return Assemble<5>(request);
            break;
        case EquationPhysicsProfile::ACMTwoEquation:
            if (request.input.ComponentNumber() == 6)
                return Assemble<6>(request);
            break;
        default:
            break;
        }
        return {NumericalError::InvalidInput};
    }
    template NumericalStatus PrepareACMFluxJacobian(const ACMJacobianPreparationT<FiniteVolumeStencilView> &) noexcept;
    template NumericalStatus PrepareACMFluxJacobian(const ACMJacobianPreparationT<CartesianFiniteVolumeStencilView<2>> &) noexcept;
    template NumericalStatus PrepareACMFluxJacobian(const ACMJacobianPreparationT<CartesianFiniteVolumeStencilView<3>> &) noexcept;
}
