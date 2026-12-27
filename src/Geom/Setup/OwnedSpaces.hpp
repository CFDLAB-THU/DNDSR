#pragma once

#include "Geom/Access/EntitySpace.hpp"
#include "DNDS/Core/CheckedSize.hpp"
#include <map>

namespace DNDS::Geom
{
    /// New sibling families in node, cell and boundary order. Mesh rank
    /// order determines offsets even on a permuted control subgroup.
    struct OwnedSpaces
    {
        EntitySpace nodes, cells, boundaries;
        /// New order on each rank is original vertices followed by owned
        /// spans. Source numbering leases are held through local generation.
        index Vertex(int peer, index local) const { return (*nodes._global)(peer, local); }
        index Span(const EntitySpace &original, int peer, index local) const
        {
            return Vertex(peer, CheckedSize::Add(original._global->RLengths().at(peer), local));
        }

        struct Counts
        {
            MPIInfo mpi;
            index nodes, cells, boundaries;
        };
        static std::vector<std::optional<OwnedSpaces>> Build(
            const MPIInfo &control, const std::vector<std::optional<Counts>> &inputs);

        /// Borrow immutable counts from a detached image. Keep the image
        /// alive until the writer has copied the lengths into its metadata.
        struct RankRows
        {
            int rank;
            const std::vector<index> &lengths;
            const std::vector<index> &WriterRows(int writerRank, int writerSize) const;
        };
        static RankRows CaptureRows(const EntitySpace &space);

        struct Inventory
        {
            MPIInfo mpi;
            std::map<EntityKind, index> rows;
        };
        /// Supply a count for each present family, even on empty owners.
        /// All families of a slot share one process-local identity and epoch.
        static std::vector<std::map<EntityKind, EntitySpace>> BuildFamilies(
            const MPIInfo &control, const std::vector<std::optional<Inventory>> &inputs);
    };
}
