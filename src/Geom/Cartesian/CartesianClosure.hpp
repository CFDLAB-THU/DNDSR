#pragma once

#include "PeriodicAxes.hpp"
#include "Geom/Access/GeometryRows.hpp"
#include "CartesianCellSpace.hpp"
#include <map>
#include <set>

namespace DNDS::Geom::Cartesian
{
    /// A stencil incidence can occur in several images of one material row.
    template <int dim>
    struct StencilNeighbor
    {
        index cell;
        typename PeriodicAxes<dim>::Image image;
        unsigned hop;
    };

    /// A separate halo order for wider stencils. The base mesh and its
    /// canonical face-ghost order are kept intact for existing field routes.
    template <int dim>
    class CartesianClosure
    {
        using Key = DyadicTree::DyadicNodeKey<dim>;
        using Image = typename PeriodicAxes<dim>::Image;
        using Location = DyadicTree::LeafLocation<dim>;
        using Vertex = std::pair<Key, Image>;
        CartesianCellSpace<dim> _base;
        EntitySpace _cells;
        PeriodicAxes<dim> _periodic;
        std::vector<index> _fromBase, _core, _dependent;
        std::vector<Key> _keys;
        std::shared_ptr<const void> _activity;
        Runtime::Array<StencilNeighbor<dim>> _neighbors;
        DyadicTree::TreeQueryCounters _queries;

        void Count(const DyadicTree::TreeQueryCounters &counters)
        {
            _queries.routeNodeVisits += counters.routeNodeVisits;
            _queries.localNodeVisits += counters.localNodeVisits;
            _queries.servedQueries += counters.servedQueries;
            _queries.exchange += counters.exchange;
        }

    public:
        CartesianClosure(CartesianCellSpace<dim> base, DyadicTree::BalanceMode mode, unsigned depth,
                         PeriodicAxes<dim> periodic = {}, const CellActivity *activity = nullptr)
            : _base(std::move(base)), _cells(_base.Cells()), _periodic(periodic.Mask() ? periodic : _base.Mesh().Periodic())
        {
            periodic = _periodic;
            const auto &tree = _base.Mesh().Topology();
            const auto context = tree.Context();
            Setup::AgreeControl(context, std::array<uint64_t, 4>{unsigned(mode), depth, periodic.Mask(), bool(activity)});
            context->Preflight(depth > 0 && depth <= unsigned(INT_MAX) && unsigned(mode) >= 1 && unsigned(mode) <= 3,
                               "invalid Cartesian stencil depth or contact mode");
            context->LocalStage([&]
                                { DNDS_check_throw_info(!_base.Mesh().Periodic().Mask() || periodic == _base.Mesh().Periodic(),
                                                        "Cartesian closure periodic override differs from its base topology"); });
            const auto read = _base.Mesh().AcquireRead();
            const auto mesh = read.HostView();
            const auto counts = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{uint64_t(mesh.ownedCells)});
            std::vector<index> offsets;
            std::map<Key, index> globals;
            std::map<Key, std::vector<Vertex>> graph;
            std::vector<Key> frontier;
            context->LocalStage([&]
                                {
                offsets.push_back(0);
                for (const auto &count : counts)
                    offsets.push_back(offsets.back() + index(count[0]));
                for (index row = 0; row < mesh.localCells; ++row)
                    globals.emplace(mesh.CellKey(row), _cells.LocalToGlobal(row));
                for (index row = 0; row < mesh.ownedCells; ++row)
                    frontier.push_back(mesh.CellKey(row)); });

            // Visit each distinct material row at most once per rank. Expansion
            // across images uses the same graph translated by integer shifts.
            for (unsigned layer = 0; layer < depth; ++layer)
            {
                const auto record = [&](size_t q, const Location &target, const Image &image, unsigned)
                {
                    const auto global = offsets[size_t(target.owner)] + target.local;
                    const auto entry = globals.emplace(target.key, global);
                    DNDS_check_throw_info(entry.first->second == global, "inconsistent Cartesian stencil owner");
                    graph.at(frontier[q]).emplace_back(target.key, image);
                };
                context->LocalStage([&]
                                    {
                    for (const auto &key : frontier) graph.try_emplace(key); });
                if (!layer && mode == DyadicTree::BalanceMode::Face)
                {
                    context->LocalStage([&]
                                        {
                        for (index row = 0; row < mesh.ownedCells; ++row)
                        {
                            auto &neighbors = graph.at(mesh.CellKey(row));
                            const auto faces = mesh.CellFaces(row);
                            for (index slot = 0; slot < index(faces.size()); ++slot)
                            {
                                const auto face = faces[slot];
                                const auto other = mesh.OtherCell(row, face, slot);
                                if (other != UnInitIndex)
                                    neighbors.emplace_back(mesh.CellKey(other), mesh.NeighborImage(face, mesh.FaceParentSlot(row, slot)));
                            }
                        } });
                }
                else
                {
                    const auto result = tree.BoundaryLeafNeighbors(frontier, mode);
                    Count(result.counters);
                    context->LocalStage([&]
                                        {
                        const auto read = result.leaves.Read();
                        const auto rows = ReadIncidenceRows(read);
                        for (size_t row = 0; row < frontier.size(); ++row)
                            for (const auto &target : rows[row])
                                record(row, target, {}, 0); });
                }
                // The initial face layer already contains retained seam
                // images. Legacy explicit overlays and wider layers still query.
                if (layer || mode != DyadicTree::BalanceMode::Face || !_base.Mesh().Periodic().Mask())
                    Count(periodic.Contacts(tree, frontier, mode, record));
                if (layer + 1 < depth)
                {
                    context->LocalStage([&]
                                        {
                        std::set<Key> next;
                        for (const auto &key : frontier)
                            for (const auto &neighbor : graph.at(key))
                                if (!graph.count(neighbor.first)) next.insert(neighbor.first);
                        frontier.assign(next.begin(), next.end()); });
                    if (!MPI::AllreduceValue<MPI::Reduction::Max>(int(!frontier.empty()), context->Communicator()))
                        break;
                }
            }

            std::vector<index> ghosts;
            context->LocalStage([&]
                                {
                for (const auto &[key, global] : globals)
                    if (global < offsets[tree.Rank()] || global >= offsets[tree.Rank()+1])
                        ghosts.push_back(global);
                std::sort(ghosts.begin(), ghosts.end()); });
            if (MPI::AllreduceValue<MPI::Reduction::Max>(int(index(ghosts.size()) != _cells.NumGhost()), context->Communicator()))
                _cells = _cells.WithGhosts(ghosts);

            // Fetch activity for the complete geometric candidate set before
            // finding shortest paths. Filtering the terminal rows alone would
            // allow a two-hop path to cross an inactive intermediate cell.
            std::vector<uint8_t> active;
            if (activity)
            {
                Runtime::Array<uint8_t> flags;
                context->LocalStage([&]
                                    {
                    activity->ValidateFor(_base.Cells());
                    _activity = activity->Publication();
                    active = activity->Flags();
                    flags = Runtime::BuildArrayRows<uint8_t>(active.size(), [](size_t) { return 1; },
                             [&](size_t i, auto row) { row[0] = active[i]; }, 1); });
                EntityField<uint8_t> field(_cells, flags);
                const auto halo = field.BuildHaloRoute(_cells);
                auto binding = halo.Bind(field, _cells);
                binding.Begin().Wait();
                context->LocalStage([&]
                                    {
                    const auto ghostRead = binding.GhostValues().Read();
                    const auto ghost = ReadGeometryRows<1>(ghostRead);
                    for (index row = 0; row < _cells.NumGhost(); ++row)
                        active.push_back(ghost(row, 0)); });
            }

            context->LocalStage([&]
                                {
                _keys.resize(size_t(_cells.NumLocal()));
                const auto order = _cells.ReadNumbering();
                for (auto &[key, id] : globals)
                {
                    const auto local = order.GlobalToLocal(id);
                    DNDS_check_throw_info(local, "Cartesian closure lost a required ghost");
                    id = *local;
                    _keys[size_t(id)] = key;
                }
                for (index row = 0; row < mesh.localCells; ++row)
                    _fromBase.push_back(globals.at(mesh.CellKey(row)));
                std::vector<std::vector<StencilNeighbor<dim>>> rows(size_t(mesh.ownedCells));
                for (index row = 0; row < mesh.ownedCells; ++row)
                {
                    if (activity && !active[row]) continue;
                    std::set<Vertex> layer{{mesh.CellKey(row), Image{}}}, visited = layer;
                    bool remote = false;
                    for (unsigned hop = 1; hop <= depth && !layer.empty(); ++hop)
                    {
                        std::set<Vertex> next;
                        for (const auto &[key, image] : layer)
                            for (auto target : graph.at(key))
                            {
                                if (activity && !active[globals.at(target.first)]) continue;
                                for (int i = 0; i < dim; ++i) target.second[i] += image[i];
                                if (visited.insert(target).second) next.insert(target);
                            }
                        for (const auto &[key, image] : next)
                        {
                            const auto other = globals.at(key);
                            remote |= other >= mesh.ownedCells;
                            rows[size_t(row)].push_back({other, image, hop});
                        }
                        layer.swap(next);
                    }
                    (remote ? _dependent : _core).push_back(row);
                }
                _neighbors = Runtime::BuildArrayRows<StencilNeighbor<dim>>(rows.size(),
                    [&](size_t i) { return rows[i].size(); },
                    [&](size_t i, auto out) { std::copy(rows[i].begin(), rows[i].end(), out.begin()); }); });
        }
        const EntitySpace &Cells() const { return _cells; }
        const CartesianCellSpace<dim> &Base() const { return _base; }
        const PeriodicAxes<dim> &Periodic() const { return _periodic; }
        const Key &CellKey(index row) const { return _keys.at(size_t(row)); }
        index FromBase(index row) const { return _fromBase.at(size_t(row)); }
        const auto &Core() const { return _core; }
        const auto &HaloDependent() const { return _dependent; }
        const auto &Queries() const { return _queries; }
        void ValidateFor(const EntitySpace &base, const CellActivity *activity = nullptr) const
        {
            DNDS_check_throw_info(_base.Cells().SameOrder(base) && _activity == (activity ? activity->Publication() : nullptr),
                                  "stale Cartesian closure");
        }
        auto ReadNeighbors() const { return _neighbors.Read(); }
    };
}
