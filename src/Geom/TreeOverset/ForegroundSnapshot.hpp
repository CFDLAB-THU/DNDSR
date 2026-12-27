#pragma once

#include "MaterialGeometry.hpp"
#include "Geom/Access/EntityField.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// A stationary, owned-only material copy. Cells remain in the captured
    /// native owned order. Supplied nodal values and errors use an EntityField
    /// with two columns and optionally two more for a separate numerical
    /// wall set. Cell interpolation errors use one column. Node ghosts
    /// are fetched through that exact EntitySpace. No distance is reconstructed.
    ///
    /// The controller supplies all FG slots, including absent ones. Owner
    /// ranks are translated into the coupling group for the joint node pull.
    /// Capture is the one-slot standalone adapter.
    struct ForegroundSnapshot
    {
        std::shared_ptr<const UnstructuredMeshState> source;
        EntitySpace cellSpace;
        uint32_t body = 0;
        uint64_t fieldVersion = 0;
        std::vector<MaterialCell> cells;
        std::vector<std::array<real, 16>> numericalDistance;

        /// Mesh and field pointers are borrowed through CaptureBatch.
        /// A missing mesh still names its body, generation and field pair.
        struct Input
        {
            UnstructuredMesh *mesh;
            uint32_t body;
            const EntityField<real> *distance;
            const EntityField<real> *error;
            uint64_t version;
            std::string distanceName, errorName;
        };
        static std::vector<std::optional<ForegroundSnapshot>> CaptureBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &, const std::vector<Input> &);
        static ForegroundSnapshot Capture(UnstructuredMesh &mesh, uint32_t body,
                                          EntityField<real> &nodalDistanceAndError,
                                          const EntityField<real> &cellInterpolationError,
                                          uint64_t fieldVersion);
    };
}
