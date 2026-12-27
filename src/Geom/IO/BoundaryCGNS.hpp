#pragma once

#include "Geom/Boundary/BoundaryGeometry.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"

namespace DNDS::Geom
{
    enum class BoundaryDistribution
    {
        Metis,
        Even,
        ReaderOwned
    };
    struct BoundaryCGNSOptions
    {
        int physicalDimension = 3, readerRank = 0;
        BoundaryDistribution distribution = BoundaryDistribution::Metis;
        /// Empty means import labeled geometry without selecting any solids.
        std::vector<BoundaryWallSelection> walls;
        bool repartition = false;
        /// Opt in to exact intersection tests between selected CGNS facets.
        bool checkSelfIntersections = false;
        /// Optional logical plane. Input tolerance is explicit or the root's
        /// computed roundoff allowance; maximumSeamOffset is measured at ingress.
        std::optional<BoundarySymmetry> symmetry;
    };

    /// Process-local file ingress, with serial scratch. Supports unstructured
    /// cellDim=1/physicalDim=2 BAR_2 or cellDim=2/physicalDim=3 TRI_3/QUAD_4.
    /// BC PointList/PointRange must use CellCenter. P2, MIXED, vertex BCs and
    /// connectivity/periodic nodes are explicitly unsupported. Selected patches
    /// are assembled by body, with exact-coordinate seam and oriented incidence
    /// sanity checks. Collective ingress can select a whole-facet logical half
    /// wall and admits open incidence only on its declared symmetry seam.
    /// The optional exact sweep verifies the non-self-intersection
    /// assumption for selected bodies.
    BoundaryGeometry ReadBoundaryCGNSSerial(const std::string &path, int physicalDimension,
                                            const std::vector<BoundaryWallSelection> &walls = {},
                                            bool checkSelfIntersections = false);

    /// Collective ingress. Only the designated reader holds serial geometry.
    /// The default cuts source cells with the native METIS graph.
    BoundaryGeometry ReadBoundaryCGNS(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                      std::shared_ptr<Runtime::CommunicationContext> communication = {});
    void WriteBoundaryArchive(const BoundaryGeometry &wall, const std::string &path);
    BoundaryGeometry ReadBoundaryArchive(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                         std::shared_ptr<Runtime::CommunicationContext> communication = {});
}
