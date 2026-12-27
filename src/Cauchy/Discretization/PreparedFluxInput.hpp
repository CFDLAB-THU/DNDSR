#pragma once

#include "Cauchy/Discretization/BoundaryFluxInput.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/ImmersedColumns.hpp"

namespace DNDS::Cauchy::FiniteVolumeDetail
{
    /// Only completed numerical rows are visible to the selector. A modeled
    /// trace includes the physical-site projection onto Cartesian faces.
    struct PublishedFaceRows
    {
        const FiniteVolumeStencilStorage &stencil;
        const std::optional<BoundaryInputs> &incoming;
        const std::optional<Runtime::Array<real>> &shifted, &projected;
        OptionalRef<const Runtime::Array<real>> modeled;

        explicit PublishedFaceRows(const FiniteVolume::Workspace &work)
            : stencil(work.owner->stencil), incoming(work.incoming),
              shifted(work.owner->shiftedWallSites), projected(work.immersed)
        {
            if (work.immersedColumns)
                modeled.Emplace(work.immersedColumns->Traces());
        }
    };

    /// After CheckPreparedResidual, borrow the published face rows under the
    /// workspace session. No station pull or numerical reconstruction occurs.
    DNDS_LOCAL_OPERATOR inline OptionalRef<const Runtime::Array<real>> PreparedFluxInput(
        const FiniteVolume &plan, const PublishedFaceRows &rows, real time)
    {
        DNDS_check_throw_info(!plan.HasInterfaces() || rows.incoming,
                              "equation flux evaluation needs an incoming interface packet");
        if (rows.incoming)
        {
            plan.ValidateBoundaryInputs(*rows.incoming, time);
            return std::cref(BoundaryFluxInput(rows.stencil, *rows.incoming));
        }
        if (rows.modeled)
            return rows.modeled;
        if (rows.shifted)
            return std::cref(*rows.shifted);
        if (rows.projected)
            return std::cref(*rows.projected);
        return {};
    }
}
