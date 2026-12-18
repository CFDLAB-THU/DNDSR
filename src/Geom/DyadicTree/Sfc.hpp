#pragma once

#include "Node.hpp"
#include <algorithm>

namespace DNDS::Geom::DyadicTree
{
    enum class SfcOrdering : uint8_t
    {
        Morton,
        Hilbert
    };

    struct SfcInterval
    {
        uint64_t begin = 0, end = 0;
        bool Contains(uint64_t code) const { return begin <= code && code < end; }
    };

    /// Morton interleaving (axis zero is the most significant axis bit) or
    /// Skilling's full n-dimensional Hilbert transpose/Gray transformation.
    /// O(dim * height) encode/decode; no finest-level raster or orientation table
    /// indexed by the number of nodes. DOI: 10.1063/1.1751381.
    template <int dim>
    class SfcCodec
    {
        DyadicTopology<dim> _topology;
        SfcOrdering _ordering;
        using Coordinates = std::array<uint32_t, dim>;

        Coordinates ToTranspose(Coordinates x) const
        {
            if (!_topology.Height() || _ordering == SfcOrdering::Morton)
                return x;
            const uint32_t high = uint32_t(1) << (_topology.Height() - 1);
            // Undo the prefix-dependent axis exchanges and reflections.
            for (uint32_t bit = high; bit > 1; bit >>= 1)
            {
                const uint32_t lower = bit - 1;
                for (int axis = 0; axis < dim; ++axis)
                    if (x[axis] & bit)
                        x[0] ^= lower;
                    else
                    {
                        const uint32_t exchange = (x[0] ^ x[axis]) & lower;
                        x[0] ^= exchange;
                        x[axis] ^= exchange;
                    }
            }
            for (int axis = 1; axis < dim; ++axis)
                x[axis] ^= x[axis - 1];
            uint32_t correction = 0;
            for (uint32_t bit = high; bit > 1; bit >>= 1)
                if (x[dim - 1] & bit)
                    correction ^= bit - 1;
            for (auto &axis : x)
                axis ^= correction;
            return x;
        }
        Coordinates FromTranspose(Coordinates x) const
        {
            if (!_topology.Height() || _ordering == SfcOrdering::Morton)
                return x;
            const uint32_t carry = x[dim - 1] >> 1;
            for (int axis = dim - 1; axis > 0; --axis)
                x[axis] ^= x[axis - 1];
            x[0] ^= carry;
            // Reverse in ascending bit order and descending axis order.
            for (uint64_t bit = 2; bit < _topology.LatticeSize(); bit <<= 1)
            {
                const uint32_t lower = uint32_t(bit - 1);
                for (int axis = dim - 1; axis >= 0; --axis)
                    if (x[axis] & bit)
                        x[0] ^= lower;
                    else
                    {
                        const uint32_t exchange = (x[0] ^ x[axis]) & lower;
                        x[0] ^= exchange;
                        x[axis] ^= exchange;
                    }
            }
            return x;
        }

    public:
        using Key = DyadicNodeKey<dim>;
        SfcCodec(unsigned height, SfcOrdering ordering) : _topology(height), _ordering(ordering)
        {
            DNDS_check_throw_info(ordering == SfcOrdering::Morton || ordering == SfcOrdering::Hilbert,
                                  "unknown dyadic SFC ordering");
        }
        const DyadicTopology<dim> &Topology() const { return _topology; }
        SfcOrdering Ordering() const { return _ordering; }
        uint64_t Encode(const Coordinates &coordinates) const
        {
            for (auto coordinate : coordinates)
                DNDS_check_throw_info(coordinate < _topology.LatticeSize(), "SFC coordinate outside half-open root");
            const auto transposed = ToTranspose(coordinates);
            uint64_t code = 0;
            for (int bit = int(_topology.Height()) - 1; bit >= 0; --bit)
                for (int axis = 0; axis < dim; ++axis)
                    code = (code << 1) | ((transposed[axis] >> bit) & 1u);
            return code;
        }
        Coordinates Decode(uint64_t code) const
        {
            DNDS_check_throw_info(code < _topology.RootEnd(), "SFC code outside half-open root");
            Coordinates transposed{};
            for (unsigned bit = 0; bit < _topology.Height(); ++bit)
                for (int axis = dim - 1; axis >= 0; --axis)
                {
                    transposed[axis] |= uint32_t(code & 1u) << bit;
                    code >>= 1;
                }
            return FromTranspose(transposed);
        }
        SfcInterval Interval(const Key &key) const
        {
            _topology.Validate(key);
            const uint64_t span = uint64_t(1) << (dim * (_topology.Height() - key.level));
            const uint64_t begin = Encode(key.anchor) & ~(span - 1);
            return {begin, begin + span};
        }
        Key NodeAt(uint64_t code, unsigned level) const
        {
            DNDS_check_throw_info(level <= _topology.Height(), "SFC node level exceeds tree depth");
            Key key{Decode(code), uint8_t(level)};
            const uint32_t mask = ~uint32_t((uint64_t(1) << (_topology.Height() - level)) - 1);
            for (auto &coordinate : key.anchor)
                coordinate &= mask;
            return key;
        }
        unsigned GeometricChild(const Key &parent, unsigned curveOrdinal) const
        {
            DNDS_check_throw_info(parent.level < _topology.Height() && curveOrdinal < (1u << dim),
                                  "SFC child outside depth or ordinal range");
            const auto interval = Interval(parent);
            const auto child = NodeAt(interval.begin + curveOrdinal * ((interval.end - interval.begin) >> dim),
                                      parent.level + 1);
            return _topology.GeometricOctant(child);
        }
        unsigned CurveChild(const Key &parent, unsigned geometricOctant) const
        {
            const auto child = _topology.Child(parent, geometricOctant);
            const auto parentInterval = Interval(parent), childInterval = Interval(child);
            return unsigned((childInterval.begin - parentInterval.begin) / (childInterval.end - childInterval.begin));
        }
    };

    /// Half-open contiguous rank intervals, allowing empty ranks. Codes and
    /// owner ranks are distinct from local entity rows. O(P) storage/log(P) lookup.
    class SfcPartition
    {
        std::vector<uint64_t> _cuts;

    public:
        SfcPartition(std::vector<uint64_t> cuts, uint64_t rootEnd) : _cuts(std::move(cuts))
        {
            DNDS_check_throw_info(_cuts.size() >= 2 && _cuts.front() == 0 && _cuts.back() == rootEnd &&
                                      std::is_sorted(_cuts.begin(), _cuts.end()),
                                  "invalid SFC partition cuts");
        }
        const std::vector<uint64_t> &Cuts() const { return _cuts; }
        int Owner(uint64_t code) const
        {
            DNDS_check_throw_info(code < _cuts.back(), "SFC lookup outside half-open root");
            return int(std::upper_bound(_cuts.begin(), _cuts.end(), code) - _cuts.begin()) - 1;
        }
        SfcInterval RankInterval(int rank) const
        {
            DNDS_check_throw_info(rank >= 0 && size_t(rank) + 1 < _cuts.size(), "SFC rank outside directory");
            return {_cuts[size_t(rank)], _cuts[size_t(rank) + 1]};
        }
    };
}
