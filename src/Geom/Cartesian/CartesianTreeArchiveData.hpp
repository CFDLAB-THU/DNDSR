#pragma once

#include "PeriodicAxesPolicy.hpp"
#include "Geom/DyadicTree/Sfc.hpp"
#include "Geom/IO/ArchiveProtocol.hpp"

namespace DNDS::Geom::Cartesian::TreeArchiveDetail
{
    /// File provider output. Leaf order, rank extents, balance and contacts
    /// must still be checked before these arrays become a mesh.
    template <int dim>
    struct Rows
    {
        unsigned height;
        uint64_t generation;
        DyadicTree::SfcOrdering order;
        DyadicTree::BalanceMode mode;
        CartesianRoot<dim> root;
        PeriodicAxes<dim> periodic;
        std::array<int32_t, 2 * dim> zones;
        Runtime::Array<uint32_t> keys;
        Runtime::Array<uint8_t> holes;
    };

    template <int dim>
    Rows<dim> ReadRows(const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer,
                       const std::string &name, Serializer::ArrayGlobalOffset partition);

    template <int dim, class Ordering, class Balance>
    std::string Metadata(unsigned height, Ordering ordering, Balance balance, uint64_t generation,
                         const CartesianRoot<dim> &root, const std::array<int32_t, 2 * dim> &zones,
                         unsigned periodicMask, int writerRanks)
    {
        return nlohmann::json{{"schema", "DNDS.CartesianTreeMesh"}, {"version", 2}, {"dimension", dim}, {"height", height}, {"ordering", uint64_t(ordering)}, {"key_layout", "uint32 anchors[dimension],level"}, {"balance", int(balance)}, {"generation", generation}, {"origin", root.origin}, {"axes", root.axes}, {"side", root.side}, {"boundary_zones", zones}, {"periodic_mask", periodicMask}, {"writer_ranks", writerRanks}, {"hole_convention", "0=active,1=hole"}}.dump();
    }

    /// Writes already validated owned rows and metadata. Balance/topology work
    /// belongs to the controller before this call. Caller has validated archive
    /// arguments and agreed metadata on io. I/O uses only that communicator.
    inline void WriteCaptured(const MPIInfo &io, Serializer::SerializerBaseSSP serializer,
                              const std::string &name, const std::string &metadata,
                              const Runtime::Array<uint32_t> &keys, const Runtime::Array<uint8_t> &holes)
    {
        Runtime::Detail::SerializerPath path(serializer);
        ArchiveProtocol::IO(io, serializer, [&]
                            {
            serializer->CreatePath(name);
            serializer->GoToPath(name);
            serializer->WriteString("metadata_json", metadata);
            if (serializer->IsPerRank()) serializer->WriteInt("writer_rank", io.rank);
            Runtime::WriteArray(keys, serializer, "leaf_keys", io);
            Runtime::WriteArray(holes, serializer, "holes", io); });
    }
}
