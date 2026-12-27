#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Boundary/BoundaryInputs.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace DNDS::CFV
{
    class DerivedDataTransfer;
}

namespace DNDS::Cauchy::Detail
{
    /// Active, midpoint, endpoint, incoming and accepted, in that order.
    /// Each entry is its physical packet column group, or noPacket.
    constexpr size_t boundaryRoles = 5, noPacket = boundaryRoles;
    using BoundaryPacketRoles = std::array<size_t, boundaryRoles>;

    /// One already deduplicated set of retained publications. The controller
    /// provides the same slot order on every rank. A nonmember supplies an
    /// empty slot and a member with zero local points still supplies its group.
    struct BoundaryPacketGroup
    {
        const FiniteVolume &destination, &source;
        const std::vector<BoundaryInputs> &inputs;
        CFV::DerivedDataTransfer &transfer;
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers;
        OptionalRef<const BoundaryPacketRoles> roles = {};
        std::vector<BoundaryInputs> moved;

        /// Collective identity check and one ragged payload on the control
        /// communicator. Publish the moved sets only after all groups succeed.
        static void Transfer(const std::shared_ptr<Runtime::CommunicationContext> &control,
                             std::vector<std::optional<BoundaryPacketGroup>> &groups);
    };

    /// Describe only shared publication data. Row counts, addresses, local
    /// donor handles and allocation versions may legitimately differ by rank.
    /// Encode fields individually to exclude struct padding and retain every
    /// bit of the integer generations, including values above 2^53.
    inline MPI::GroupDescription DescribeBoundaryPackets(const MPIInfo &group,
                                                         const std::vector<BoundaryInputs> &packets,
                                                         OptionalRef<const BoundaryPacketRoles> roles = {})
    {
        MPI::GroupDescription result{group.size, group.rank == 0, {}};
        const auto integer = [&](uint64_t value)
        {
            for (size_t i = 0; i < sizeof(value); ++i)
            {
                result.bytes.push_back(char(value & 255));
                value >>= 8;
            }
        };
        const auto scalar = [&](real value)
        {
            static_assert(sizeof(real) == sizeof(uint64_t));
            DNDS_check_throw_info(std::isfinite(value), "nonfinite boundary packet identity");
            uint64_t bits = 0;
            if (value != 0) // Both signs of zero represent the same time or pose.
                std::memcpy(&bits, &value, sizeof(bits));
            integer(bits);
        };
        const auto pose = [&](const Geom::RigidPose &p)
        {
            for (int i = 0; i < 3; ++i)
            {
                scalar(p.translation[i]);
                for (int j = 0; j < 3; ++j)
                    scalar(p.rotation(i, j));
            }
        };
        integer(packets.size());
        integer(roles ? roles->size() : 0);
        if (roles)
            for (auto column : *roles)
            {
                DNDS_check_throw_info(column == noPacket || column < packets.size(), "invalid boundary packet role");
                integer(column);
            }
        for (const auto &packet : packets)
        {
            scalar(packet.Time());
            const auto epoch = packet.Epoch();
            integer(epoch.acceptedStep);
            integer(epoch.trial);
            integer(epoch.stage);
            integer(epoch.coupledStage);
            integer(epoch.couplingIteration);
            // BoundaryInputs stores the equation in canonical component order.
            integer(packet.QuadratureValues().ComponentNumber());
            integer(packet.FaceCenterValues().ComponentNumber());
            integer(packet.QuadratureValues().PhysicalFieldNumber());
            for (index field = 0; field < packet.QuadratureValues().PhysicalFieldNumber(); ++field)
                integer(packet.QuadratureValues().PhysicalField(field).Width());
            integer(packet.InterfaceShield(true).HasValue());
            const auto &origins = packet.InterfaceSources();
            integer(origins.size());
            for (const auto &source : origins)
            {
                integer(source.donorDomain);
                integer(source.receiverDomain);
                integer(source.routeGeneration);
                pose(source.donorPose);
                pose(source.receiverPose);
            }
        }
        return result;
    }

    /// Select within a single authoritative boundary parent. The wire row
    /// contains point, unit normal, center flag, then the packet columns.
    /// Prefer exact geometry when rounding windows overlap. Identical repeated
    /// rule entries consume their exact matches in the original order.
    template <class Rows>
    index MatchBoundaryPoint(const BoundaryPoint &point, real span, const Rows &rows,
                             index begin, index end, const std::vector<bool> &used)
    {
        index match = -1;
        bool ambiguous = false;
        for (index j = begin; j < end; ++j)
        {
            if (rows(j, 6) != real(point.quadrature < 0))
                continue;
            bool close = true, exact = true;
            for (int axis = 0; axis < 3; ++axis)
            {
                const real x = rows(j, axis), y = point.point[axis];
                const real normalError = std::abs(rows(j, axis + 3) - point.normal[axis]);
                const real rounding = 16 * std::numeric_limits<real>::epsilon() * std::max(std::abs(x), std::abs(y));
                close = close && std::isfinite(x) && std::isfinite(y) && normalError <= 1e-11 &&
                        std::abs(x - y) <= 1e-11 * span + rounding;
                exact = exact && x == y && normalError == 0;
            }
            if (!close)
                continue;
            if (exact && !used[size_t(j - begin)])
                return j;
            ambiguous |= match >= 0;
            match = j;
        }
        DNDS_check_throw_info(match >= 0 && !ambiguous && !used[size_t(match - begin)],
                              "missing or ambiguous interface point correspondence");
        return match;
    }
}
