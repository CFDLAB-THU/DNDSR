#pragma once

#include "CartesianCellSpace.hpp"
#include "LeafOverlap.hpp"

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    struct OverlapPair
    {
        DyadicTree::LeafLocation<dim> source;
        index destination;
        int levelChange;
        bool migrated, sourceActive, destinationActive;

        bool SameKey() const { return levelChange == 0; }
        bool Gained() const { return destinationActive && !sourceActive; }
        bool Lost() const { return sourceActive && !destinationActive; }
    };

    struct OverlapCoverage
    {
        uint64_t active = 0, hole = 0; // finest-lattice volume units
        bool Mixed() const { return active && hole; }
        double ActiveFraction() const { return double(active) / double(active + hole); }
    };

    /// One direction of a transition. Each received field row belongs to
    /// one overlap, so restriction never introduces competing writers.
    template <int dim>
    class CartesianOverlap
    {
        std::vector<OverlapPair<dim>> _pairs;
        std::vector<index> _offsets, _gained, _lost;
        std::optional<Runtime::RowTransferPlan> _route;
        Setup::ExchangeCounters _exchange;
        unsigned _height;
        real _side;

    public:
        CartesianOverlap(const CartesianCellSpace<dim> &from, const CartesianCellSpace<dim> &to,
                         const CellActivity *oldMask, const CellActivity *newMask)
            : _height(from.Mesh().Topology().Topology().Height()), _side(from.Mesh().Root().side)
        {
            const auto &source = from.Mesh().Topology(), &destination = to.Mesh().Topology();
            const auto context = source.Context();
            const auto &a = from.Mesh().Root(), &b = to.Mesh().Root();
            Setup::AgreeControl(context, std::array<uint64_t, 2>{bool(oldMask), bool(newMask)});
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(a.origin == b.origin && a.axes == b.axes && a.side == b.side && from.Mesh().Periodic() == to.Mesh().Periodic(), "Cartesian transition root or periodic policy changed");
                if (oldMask) oldMask->ValidateFor(from.Cells());
                if (newMask) newMask->ValidateFor(to.Cells());
                _offsets.resize(size_t(destination.OwnedCount()) + 1); });
            std::vector<Runtime::RowRequest> requests;
            _exchange = VisitOverlaps(source, destination, [&](index row)
                                      { return oldMask ? oldMask->Flags()[row] : 1; }, [&](index row, const auto &leaf, uint64_t active)
                                      {
                    const auto target = destination.OwnedNode(row);
                    const auto slot = index(_pairs.size());
                    requests.push_back({leaf.owner, leaf.local, slot});
                    ++_offsets[size_t(row) + 1];
                    _pairs.push_back({leaf, row, int(target.level) - int(leaf.key.level), leaf.owner != destination.Rank(),
                                      bool(active), !newMask || bool(newMask->Flags()[row])});
                    if (_pairs.back().Gained()) _gained.push_back(slot);
                    if (_pairs.back().Lost()) _lost.push_back(slot); });
            std::partial_sum(_offsets.begin(), _offsets.end(), _offsets.begin());
            _route.emplace(context, source.OwnedCount(), index(_pairs.size()), requests,
                           std::vector<Runtime::VersionStamp>{from.Cells().Stamp(), to.Cells().Stamp()});
        }
        const auto &Pairs() const { return _pairs; }
        const auto &Offsets() const { return _offsets; }
        const auto &GainedSlots() const { return _gained; }
        const auto &LostSlots() const { return _lost; }
        const auto &Route() const { return *_route; }
        const auto &Exchange() const { return _exchange; }
        unsigned IntersectionLevel(index slot) const
        {
            const auto &pair = _pairs.at(slot);
            return unsigned(pair.source.key.level + std::max(pair.levelChange, 0));
        }
        real Volume(index slot) const
        {
            const auto side = std::ldexp(_side, -int(IntersectionLevel(slot)));
            return dim == 2 ? side * side : side * side * side;
        }
        OverlapCoverage Coverage(index destination) const
        {
            OverlapCoverage result;
            for (auto i = _offsets.at(destination); i < _offsets.at(destination + 1); ++i)
            {
                const auto span = uint64_t(1) << (dim * (_height - IntersectionLevel(i)));
                (_pairs[i].sourceActive ? result.active : result.hole) += span;
            }
            return result;
        }
    };

    /// Source and destination are final publications. Construct the inverse
    /// directly in old row order, including descendants on different ranks.
    template <int dim>
    class CartesianTransition
    {
        CartesianCellSpace<dim> _source, _destination;
        std::shared_ptr<const void> _oldMask, _newMask;
        CartesianOverlap<dim> _forward, _inverse;

    public:
        CartesianTransition(CartesianCellSpace<dim> source, CartesianCellSpace<dim> destination,
                            const CellActivity *oldMask = nullptr, const CellActivity *newMask = nullptr)
            : _source(std::move(source)), _destination(std::move(destination)),
              _oldMask(oldMask ? oldMask->Publication() : nullptr), _newMask(newMask ? newMask->Publication() : nullptr),
              _forward(_source, _destination, oldMask, newMask), _inverse(_destination, _source, newMask, oldMask) {}
        const auto &Source() const { return _source; }
        const auto &Destination() const { return _destination; }
        const auto &Forward() const { return _forward; }
        const auto &Inverse() const { return _inverse; }
        void ValidateFor(const CartesianCellSpace<dim> &source, const CartesianCellSpace<dim> &destination,
                         const CellActivity *oldMask = nullptr, const CellActivity *newMask = nullptr) const
        {
            DNDS_check_throw_info(_source.Cells().SameOrder(source.Cells()) && _destination.Cells().SameOrder(destination.Cells()) &&
                                      _oldMask == (oldMask ? oldMask->Publication() : nullptr) &&
                                      _newMask == (newMask ? newMask->Publication() : nullptr),
                                  "stale Cartesian transition");
        }
    };
}
