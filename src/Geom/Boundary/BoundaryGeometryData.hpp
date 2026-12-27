#pragma once

#include "Geom/Boundary/BoundaryGeometry.hpp"
#include "Geom/IO/BoundaryCGNS.hpp"
#include "Geom/Unstructured/OwnedMeshData.hpp"
#include "Geom/Unstructured/NativeMeshBuilder.hpp"
#include "Geom/IO/NativeArchiveRows.hpp"
#include <optional>

namespace DNDS::Geom::Detail
{
    /// Import/build implementation detail, never a mutable consumer facade.
    struct BoundaryGeometryData
    {
        int dimension = 0;
        bool supportsClassification = true;
        index globalPrimitives = 0, globalSourceElements = 0;
        std::shared_ptr<Runtime::CommunicationContext> distribution;
        std::vector<BoundaryLabel> labels;
        std::vector<BoundaryBody> bodies;
        std::optional<BoundarySymmetry> symmetry;
        bool selfIntersectionChecked = false;
        std::shared_ptr<UnstructuredMesh> mesh;
        // Per source cell: persistent ID, first primitive ID, source element,
        // section, BC and body. Query pieces are derived after placement.
        Runtime::Array<index> cellLabels, records;
        Runtime::Array<real> errors;
        std::vector<index> pieceCells;
        std::map<index, tPoint> centers;
        std::optional<Runtime::Array<index>::ReadLease> labelRead, recordRead;
        std::optional<Runtime::Array<real>::ReadLease> errorRead;
        Runtime::ArrayView<const index> recordView;
        Runtime::ArrayView<const real> errorView;
    };
    struct NativeWallInput
    {
        struct Cell
        {
            Elem::ElemType type;
            std::array<index, 4> nodes{};
            std::array<index, 6> labels{};
        };
        std::vector<std::array<real, 3>> points;
        std::vector<Cell> cells;
    };

    struct BoundaryGeometryBuilder
    {
        /// Each owned Line2/Tri3 belongs to one logical query set. Equal
        /// source IDs in different sets never compete for a nearest hit.
        static BoundaryGeometry PatchGroups(int dimension, Runtime::Array<real> coordinates,
                                            std::shared_ptr<Runtime::CommunicationContext> context,
                                            const std::vector<std::pair<index, index>> &sourcePieces,
                                            size_t groups, const std::vector<index> &groupIds);
        static BoundaryGeometry Build(std::shared_ptr<BoundaryGeometryData> data, NativeWallInput input,
                                      MPIInfo mpi);
        static BoundaryGeometry Publish(std::shared_ptr<BoundaryGeometryData> data);
    };
    std::string EncodeWallMetadata(const BoundaryGeometry &);
    void DecodeWallMetadata(const std::string &, BoundaryGeometryData &, const BoundaryCGNSOptions &);
    void CheckWallLabels(const NativeOwnedMeshData &owned, const Runtime::Array<index> &labels);
    std::pair<tPoint, real> QuadCenter(const tSmallCoords &coordinates);
    NativeWallInput ReadWallSource(const std::string &, const BoundaryCGNSOptions &,
                                   const std::shared_ptr<BoundaryGeometryData> &);
    std::string WallMetadata(const BoundaryGeometryData &);
    std::string WallDescription(MPIInfo, const std::string &, const BoundaryCGNSOptions &);
    NativeMeshInput PackWallInput(const std::shared_ptr<BoundaryGeometryData> &, const NativeWallInput &, MPIInfo,
                                  const EntitySpace &, const EntitySpace &, const EntitySpace &);
    struct WallArchiveInput
    {
        std::shared_ptr<BoundaryGeometryData> data;
        NativeArchiveRows rows;
        std::string meshNamespace;
        bool recut = false;
    };
    WallArchiveInput ReadWallArchiveRows(MPIInfo, const std::string &, const BoundaryCGNSOptions &,
                                         const std::shared_ptr<Runtime::CommunicationContext> &);
}
