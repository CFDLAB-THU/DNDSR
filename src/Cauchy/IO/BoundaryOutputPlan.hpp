#pragma once

#include "Cauchy/IO/BoundaryOutputGeometry.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/IO/NativeMeshOutput.hpp"

namespace DNDS::Cauchy
{
    class PreparedDomainGeometry;
    struct BoundaryOutputGeometry
    {
        /// Immutable file numbering and coordinates. Cartesian volumes
        /// use their own tree writer and leave volume empty.
        std::shared_ptr<const Geom::NativeMeshOutput> volume;
        /// Numerical gather map in FV order. Statistics require only rows
        /// and the optional CUDA mirror. File geometry is prepared lazily.
        Runtime::Array<BoundaryOutputRow> rows;
        std::optional<Runtime::RowTransferPlan> route;
        Runtime::Array<real> normals;
        std::shared_ptr<const std::vector<int>> zones;
        std::shared_ptr<const std::vector<std::pair<int, std::string>>> names;
        /// Unmasked patches retain boundary ownership and shared points.
        /// Active patches follow the owned active parent.
        std::shared_ptr<const Geom::NativeMeshOutput> patches;
        /// Reuse the immutable gather map on each accepted CUDA sample.
        std::optional<Runtime::Array<BoundaryOutputRow>> deviceRows;

        /// Local file row to numerical row. Empty for identity order
        /// and for remote file ownership, where route handles all rows.
        std::vector<index> fileToFV;
        bool HasFileLayout() const { return bool(patches); }

        /// Build an unpublished patch with local offsets. The outer
        /// preparation assigns global offsets after all groups are ready.
        static BoundaryOutputGeometry FromActiveFaces(Geom::NativeMeshOutput &, const PreparedDomainGeometry &,
                                                      const std::vector<BoundaryOutputRow> &,
                                                      std::vector<std::pair<int, std::string>>);
    };
}
