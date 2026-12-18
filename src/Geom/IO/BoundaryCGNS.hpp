#pragma once

#include "Geom/Boundary/BoundaryGeometry.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"

namespace DNDS::Geom
{
    enum class BoundaryDistribution
    {
        Even,
        ReaderOwned
    };
    struct BoundaryCGNSOptions
    {
        int physicalDimension = 3, readerRank = 0;
        BoundaryDistribution distribution = BoundaryDistribution::Even;
        /// Empty means import labeled geometry without selecting any solids.
        std::vector<BoundaryWallSelection> walls;
    };

    /// Process-local file ingress, with serial scratch. Supports unstructured
    /// cellDim=1/physicalDim=2 BAR_2 or cellDim=2/physicalDim=3 TRI_3/QUAD_4.
    /// BC PointList/PointRange must use CellCenter. P2, MIXED, vertex BCs and
    /// connectivity/periodic nodes are explicitly unsupported. Selected patches
    /// are assembled by body, with exact-coordinate seam and oriented incidence
    /// sanity checks; non-self-intersection remains an input assumption.
    BoundaryGeometry ReadBoundaryCGNSSerial(const std::string &path, int physicalDimension,
                                            const std::vector<BoundaryWallSelection> &walls = {});

    /// Collective ingress: only readerRank reads global geometry. Labels/body
    /// summaries replicate; primitive rows travel once via Runtime sparse row
    /// transfers. Non-reader storage is O(local primitives + labels + ranks).
    /// All ranks supply identical path/options and participate even if empty.
    /// The optional congruent context supplies the collective safety policy;
    /// this operation uses a fresh tag namespace.
    BoundaryGeometry ReadBoundaryCGNS(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                      std::shared_ptr<Runtime::CommunicationContext> communication = {});
}
