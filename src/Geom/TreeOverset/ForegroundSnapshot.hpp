#pragma once

#include "MaterialGeometry.hpp"
#include "Geom/Access/EntityField.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// A stationary, owned-only material copy. Cells remain in the captured
    /// native owned order. Supplied nodal values and errors use an EntityField
    /// with two columns; cell interpolation errors use one column. Node ghosts
    /// are fetched through that exact EntitySpace. No distance is reconstructed.
    ///
    /// Capture is collective on the FG domain communicator, not the coupling
    /// communicator. Domain nonmembers do not call it. A subsequent overlay
    /// identifies the submitting coupling rank as the authoritative owner, so
    /// source rows never silently reuse a domain-rank number on another comm.
    struct ForegroundSnapshot
    {
        std::shared_ptr<const UnstructuredMeshState> source;
        EntitySpace cellSpace;
        uint32_t body = 0;
        uint64_t fieldVersion = 0;
        std::vector<MaterialCell> cells;

        static ForegroundSnapshot Capture(UnstructuredMesh &mesh, uint32_t body,
                                          EntityField<real> &nodalDistanceAndError,
                                          const EntityField<real> &cellInterpolationError,
                                          uint64_t fieldVersion);
    };
}
