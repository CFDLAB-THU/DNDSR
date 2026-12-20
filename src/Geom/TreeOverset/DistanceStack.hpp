#pragma once

#include "Geom/Elements/Geometry/P1Queries.hpp"
#include <map>

namespace DNDS::Geom::TreeOverset
{
    enum class DistanceTag : uint8_t
    {
        Exterior,
        Finite,
        Solid,
        Unresolved
    };
    struct DistanceSample
    {
        DistanceTag tag = DistanceTag::Exterior;
        ElementsGeometry::ScalarInterval value{};
        index donorId = -1;
        real nominal = 0;
    };
    template <int dim>
    struct BodyDistanceStack
    {
        uint32_t body = 0;
        /// Geometric corners in axis-bit order. Priority never samples a center.
        std::array<DistanceSample, 1u << dim> samples;
        bool available = false, reserved = false;
        /// Optional common boundary-priority nomination from supplied FG
        /// nodal values. This is not a distance evaluation at a BG point.
        real selfNomination = std::numeric_limits<real>::infinity();
    };

    /// Wall-first plurality of same-corner nominal-distance winners.
    /// Point ties use body ID. Vote ties prefer a finite common-corner mean,
    /// then body ID. Repaired B uses nodal nominations when all abstain.
    /// Unknown/exterior/solid samples never enter finite score arithmetic.
    template <int dim>
    int64_t CornerOwner(const std::map<uint32_t, BodyDistanceStack<dim>> &stack, bool selfNomination = false)
    {
        constexpr int64_t BackgroundOnly = -1, MultiplyReserved = -2;
        int64_t reservation = BackgroundOnly;
        std::map<uint32_t, unsigned> votes;
        for (const auto &[bodyId, body] : stack)
        {
            if (body.reserved)
                reservation = reservation == BackgroundOnly ? int64_t(bodyId) : MultiplyReserved;
            if (body.available)
                votes.emplace(bodyId, 0);
        }
        if (reservation != BackgroundOnly)
            return reservation;
        for (unsigned corner = 0; corner < (1u << dim); ++corner)
        {
            int64_t winner = BackgroundOnly;
            real score = std::numeric_limits<real>::infinity();
            for (const auto &[bodyId, body] : stack)
                if (body.available && body.samples[corner].tag == DistanceTag::Finite)
                {
                    const real value = body.samples[corner].nominal;
                    DNDS_assert(std::isfinite(value));
                    if (winner == BackgroundOnly || value < score)
                    {
                        winner = int64_t(bodyId);
                        score = value;
                    }
                }
            if (winner != BackgroundOnly)
                ++votes.at(uint32_t(winner));
        }
        int64_t chosen = BackgroundOnly;
        unsigned best = 0;
        real bestMean = std::numeric_limits<real>::infinity();
        const bool abstained = std::all_of(votes.begin(), votes.end(), [](const auto &vote)
                                           { return vote.second == 0; });
        for (const auto &[bodyId, count] : votes)
        {
            real mean = 0;
            const auto &samples = stack.at(bodyId).samples;
            for (const auto &sample : samples)
                if (sample.tag == DistanceTag::Finite)
                    mean += sample.nominal / real(samples.size());
                else
                {
                    mean = std::numeric_limits<real>::infinity();
                    break;
                }
            if (selfNomination && abstained)
                mean = stack.at(bodyId).selfNomination;
            if (chosen == BackgroundOnly || count > best || (count == best && mean < bestMean))
            {
                chosen = int64_t(bodyId);
                best = count;
                bestMean = mean;
            }
        }
        return chosen;
    }

}
