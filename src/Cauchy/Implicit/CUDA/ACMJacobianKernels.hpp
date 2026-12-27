#pragma once
#include "Cauchy/Implicit/JacobianAssemblyMap.hpp"
#include "Cauchy/Config/LocalRows.hpp"
#include "Cauchy/Discretization/EquationPhysicsProfile.hpp"

#include "Cauchy/Boundary/ACMBoundary.hpp"
#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "Cauchy/Implicit/CUDA/LinearBlockKernels.hpp"
#include "DNDS/Core/NumericalStatus.hpp"
#include "Physics/RANS/Point.hpp"

namespace DNDS::Cauchy::CUDA
{
    template <class Stencil>
    struct ACMJacobianInputT
    {
        struct Means
        {
            LinearReadRows owned, ghost;
            DNDS_DEVICE_CALLABLE real operator()(index row, int j) const
            {
                return row < owned.RowCount() ? owned(row, j) : ghost(row - owned.RowCount(), j);
            }
        } input;
        Geom::GeometryRows<Stencil, 1> stencil;
        struct BoundaryCollection
        {
            Runtime::ArrayView<const ACM::BoundaryParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> rows;
            DNDS_DEVICE_CALLABLE const ACM::BoundaryParameters &operator[](index i) const { return rows(i, 0); }
        } conditions;
        ACM::Parameters physics;
        LinearReadRows tau, radius;
        decltype(WallDistanceView::cellMean) wallMean;
        MatrixWriteRows diagonal;
        Algebra::BlockMatrixArrayView<real> offDiagonal;
        real physicalInverseDt, residualScale;
        std::array<bool, 6> active;
        EquationPhysicsProfile profile;
        bool physicalBoundary = true;
        bool sstScalarColumns = false;
        RigidFrameParameters frame;
        LinearReadRows incoming;
        bool sourcePrepared = false;
        JacobianAssemblyMap mapping{};
        VectorReadRows localSource{};
        LinearReadRows shiftedWallCenters{};
    };
    using ACMJacobianInput = ACMJacobianInputT<FiniteVolumeStencilView>;
    using ACMJacobianStatusRows = Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    /// One independent thread assembles one complete owned sparse row in its
    /// physical component frame. Every operand is resident through completion.
    template <class Stencil>
    void PrepareACMFluxJacobian(Runtime::ExecutionContext, const ACMJacobianInputT<Stencil> &, LocalRowSelection, ACMJacobianStatusRows);
    inline void PrepareACMFluxJacobian(Runtime::ExecutionContext context, const ACMJacobianInput &request,
                                       LocalRowSelection rows, ACMJacobianStatusRows status)
    {
        PrepareACMFluxJacobian<FiniteVolumeStencilView>(context, request, rows, status);
    }
}
