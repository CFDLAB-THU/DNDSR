#pragma once

#include "CartesianTransition.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    enum class CoarseningVote : uint8_t
    {
        Abstain,
        Permit,
        Veto
    };

    struct LeafRequest
    {
        unsigned minimumLevel = 0;
        CoarseningVote coarsening = CoarseningVote::Abstain;
    };

    struct LeafDecision
    {
        unsigned minimumFinalLevel, maximumFinalLevel;
        bool veto, migrated;
    };

    /// Immutable source-sized controls. Vetoes are lower bounds on the
    /// original spatial extent and survive every split, merge and rank cut.
    class AdaptationRequests
    {
        std::variant<CartesianCellSpace<2>, CartesianCellSpace<3>> _base;
        std::shared_ptr<const void> _epoch;
        uint64_t _version;
        std::vector<LeafRequest> _rows;

    public:
        template <int dim>
        AdaptationRequests(CartesianCellSpace<dim> source, uint64_t version, std::vector<LeafRequest> rows,
                           std::shared_ptr<const void> epoch = {})
            : _base(std::move(source)), _epoch(std::move(epoch)), _version(version), _rows(std::move(rows)) {}
        uint64_t Version() const { return _version; }
        const auto &Rows() const { return _rows; }

        /// One result per original request. The inverse overlap includes
        /// remote descendants and resolves the final, post-balance levels.
        template <int dim>
        std::vector<LeafDecision> Decisions(const CartesianTransition<dim> &transition,
                                            const std::shared_ptr<const void> &epoch = {}) const
        {
            ValidateFor(transition.Source(), epoch);
            const auto &inverse = transition.Inverse();
            DNDS_check_throw_info(_rows.size() + 1 == inverse.Offsets().size(), "invalid adaptation request extent");
            std::vector<LeafDecision> result;
            result.reserve(_rows.size());
            for (size_t row = 0; row < _rows.size(); ++row)
            {
                LeafDecision decision{UINT_MAX, 0, _rows[row].coarsening == CoarseningVote::Veto, false};
                for (index slot = inverse.Offsets()[row]; slot < inverse.Offsets()[row + 1]; ++slot)
                {
                    const auto &pair = inverse.Pairs()[slot];
                    const unsigned level = pair.source.key.level;
                    decision.minimumFinalLevel = std::min(decision.minimumFinalLevel, level);
                    decision.maximumFinalLevel = std::max(decision.maximumFinalLevel, level);
                    decision.migrated |= pair.migrated;
                }
                result.push_back(decision);
            }
            return result;
        }

        template <int dim>
        void ValidateFor(const CartesianCellSpace<dim> &space, const std::shared_ptr<const void> &epoch = {}) const
        {
            const auto *base = std::get_if<CartesianCellSpace<dim>>(&_base);
            DNDS_check_throw_info(base && base->Cells().SameOrder(space.Cells()) && _epoch == epoch, "stale adaptation request order or epoch");
        }
        /// A validated request publication may follow intermediate partitions
        /// and refinements of the same lattice throughout this update.
        template <int dim>
        class Binding
        {
            friend class AdaptationRequests;
            using Tree = DyadicTree::DistributedDyadicTree<dim>;
            Tree _source;
            real _side;
            std::vector<unsigned> _levels;

            Binding(Tree source, real side) : _source(std::move(source)), _side(side) {}

        public:
            /// Collective on the original context, including empty owners.
            Setup::ExchangeCounters Apply(const Tree &current, std::vector<real> &caps) const
            {
                _source.Context()->Preflight(caps.size() == size_t(current.OwnedCount()),
                                             "adaptation cap count differs from current partition");
                auto payload = [&](index row)
                { return _levels[size_t(row)]; };
                auto apply = [&](index row, const auto &, uint64_t level)
                {
                    if (level)
                        caps[size_t(row)] = std::min(caps[size_t(row)], std::ldexp(_side, -int(level)));
                };
                return VisitOverlaps(_source, current, payload, apply);
            }
        };

        /// Collective on source. Validate against the current publication once
        /// before any overlap exchange and retain the original spatial targets.
        template <int dim>
        Binding<dim> Bind(const DyadicTree::DistributedDyadicTree<dim> &source, const CartesianRoot<dim> &root,
                          uint64_t version, unsigned maximumLevel, const std::shared_ptr<const void> &epoch = {}) const
        {
            const auto context = source.Context();
            Setup::AgreeControl(context, std::array<uint64_t, 4>{dim, version, maximumLevel, bool(epoch)});
            Binding<dim> result(source, root.side);
            context->LocalStage([&]
                                {
                const auto *base = std::get_if<CartesianCellSpace<dim>>(&_base);
                DNDS_check_throw_info(base && base->Mesh().Topology().PublicationIdentity() == source.PublicationIdentity() &&
                                          base->Mesh().Root().origin == root.origin && base->Mesh().Root().axes == root.axes &&
                                          base->Mesh().Root().side == root.side && _epoch == epoch && _version == version &&
                                          maximumLevel <= source.Topology().Height() && _rows.size() == size_t(source.OwnedCount()),
                                      "stale adaptation request tree, root, epoch, version or row count");
                result._levels.reserve(_rows.size());
                for (index row = 0; row < source.OwnedCount(); ++row)
                {
                    const auto &request = _rows[size_t(row)];
                    DNDS_check_throw_info(request.minimumLevel <= maximumLevel &&
                                              unsigned(request.coarsening) <= unsigned(CoarseningVote::Veto),
                                          "inadmissible external adaptation request");
                    unsigned level = request.minimumLevel;
                    if (request.coarsening == CoarseningVote::Veto)
                        level = std::max(level, unsigned(source.OwnedNode(row).level));
                    DNDS_check_throw_info(level <= maximumLevel, "coarsening veto exceeds admitted depth");
                    result._levels.push_back(level);
                } });
            return result;
        }
    };
}
