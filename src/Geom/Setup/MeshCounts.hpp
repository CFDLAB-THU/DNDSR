#pragma once
#include "Geom/Setup/MeshGroup.hpp"
#include <array>
#include <climits>

namespace DNDS::Geom::Setup
{
    /// One record per rank and slot. Prefixes follow the mesh rank order,
    /// including for a reversed subset. Never use this for entity fields.
    template <size_t width>
    class MeshCounts
    {
        using Counts = std::array<index, width>;
        std::vector<Counts> _counts;
        size_t _stride;

    public:
        template <class Lane, class Read>
        MeshCounts(const MeshGroup<Lane> &group, Read read) : _stride(group.slots.size())
        {
            static_assert(width > 0 && sizeof(Counts) == width * sizeof(index));
            if (!_stride)
                return;
            std::vector<Counts> local;
            MPI::LocalStage(group.control, [&]
                            {
                DNDS_check_throw_info(_stride <= size_t(INT_MAX) / width, "too many mesh counts");
                local.resize(_stride);
                _counts.resize(CheckedSize::Multiply(_stride, size_t(group.control.size)));
                for (const Lane &lane : group.members)
                    local[lane.slot] = read(lane); });
            const int count = int(width * _stride);
            DNDS_check_throw_info(MPI::Allgather(local.data(), count, DNDS_MPI_INDEX, _counts.data(), count,
                                                 DNDS_MPI_INDEX, group.control.comm) == MPI_SUCCESS,
                                  "cannot gather mesh counts");
        }

        /// Retrieve a member's contribution in mesh rank order.
        const Counts &Peer(const MeshMember &lane, int peer) const
        {
            return _counts.at(size_t(lane.controlRanks.at(peer)) * _stride + lane.slot);
        }

        std::pair<Counts, Counts> Prefix(const MeshMember &lane) const
        {
            Counts base{}, total{};
            for (int peer = 0; peer < lane.mpi.size; ++peer)
            {
                if (peer == lane.mpi.rank)
                    base = total;
                const auto &row = Peer(lane, peer);
                for (size_t j = 0; j < width; ++j)
                    total[j] = CheckedSize::Add(total[j], row[j]);
            }
            return {base, total};
        }
    };
}
