#include "CartesianActiveComponents.hpp"
#include <numeric>

namespace DNDS::Geom::Cartesian::ComponentDetail
{
    struct Label
    {
        index component = UnInitIndex;
        uint8_t anchored = 0;
    };
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Geom::Cartesian::ComponentDetail::Label>
    {
        static ElementSchema Get()
        {
            using T = Geom::Cartesian::ComponentDetail::Label;
            return ElementSchema::Record("Geom.Cartesian.ActiveComponentLabel.v1", sizeof(T),
                                         {{"component", offsetof(T, component), ElementScalar::I64},
                                          {"anchored", offsetof(T, anchored), ElementScalar::U8}},
                                         "DNDS::Geom::Cartesian::ComponentDetail::Label", alignof(T));
        }
    };
}

namespace DNDS::Geom::Cartesian::ComponentDetail
{
    ActiveComponentSummary Analyze(const TreeOverset::ActiveCellFaces &source,
                                   const std::vector<uint8_t> &anchors, uint64_t maximumRounds)
    {
        const auto cells = source.Cells();
        const auto context = cells.Communication();
        DNDS_check_throw_info(context, "active-component setup requires a domain communication context");
        context->LocalStage([&]
                            {
            source.Validate();
            DNDS_check_throw_info(source.GetDevice() == Runtime::Device::Host() &&
                                  (anchors.empty() || anchors.size() == size_t(cells.NumOwned())),
                                  "active-component anchors must match owned host rows");
            for (auto flag : anchors)
                DNDS_check_throw_info(flag <= 1, "active-component anchor flags must be binary"); });
        Setup::AgreeControl(context, std::array<uint64_t, 1>{maximumRounds});
        const auto read = source.AcquireRead();
        const auto faces = read.HostView();
        const index owned = cells.NumOwned();
        std::vector<index> parent, cellComponent;
        std::vector<uint8_t> componentAnchors;
        context->LocalStage([&]
                            {
            parent.resize(size_t(owned));
            std::iota(parent.begin(), parent.end(), index(0));
            std::vector<uint8_t> heights(size_t(owned), 0);
            const auto find = [&](index cell)
            {
                while (parent[size_t(cell)] != cell)
                {
                    parent[size_t(cell)] = parent[size_t(parent[size_t(cell)])];
                    cell = parent[size_t(cell)];
                }
                return cell;
            };
            for (index cell = 0; cell < owned; ++cell)
                for (const auto &incidence : faces.CellFaces(cell))
                    if (incidence.kind == TreeOverset::ActiveFaceKind::Neighbor && incidence.neighbor < owned)
                    {
                        auto a = find(cell), b = find(incidence.neighbor);
                        if (a != b)
                        {
                            if (heights[size_t(a)] < heights[size_t(b)]) std::swap(a, b);
                            parent[size_t(b)] = a;
                            if (heights[size_t(a)] == heights[size_t(b)]) ++heights[size_t(a)];
                        }
                    }
            std::vector<index> rootComponent(size_t(owned), UnInitIndex);
            cellComponent.assign(size_t(owned), UnInitIndex);
            for (index cell = 0; cell < owned; ++cell)
                if (faces.IsActive(cell))
                {
                    auto &component = rootComponent[size_t(find(cell))];
                    if (component == UnInitIndex)
                    {
                        component = index(componentAnchors.size());
                        componentAnchors.push_back(0);
                    }
                    cellComponent[size_t(cell)] = component;
                    if (!anchors.empty()) componentAnchors[size_t(component)] |= anchors[size_t(cell)];
                } });
        auto components = EntitySpace::CreateOwned(EntityKind::Cell, MPIInfo(context->Communicator()),
                                                   index(componentAnchors.size()))
                              .WithCommunication(context);
        ActiveComponentSummary summary;
        summary.localComponents = componentAnchors.size();
        summary.globalLocalComponents = uint64_t(components.NumGlobal());
        if (summary.globalLocalComponents == 0)
            return summary;

        Runtime::Array<index> ids;
        context->LocalStage([&]
                            { ids = Runtime::BuildArrayRows<index>(size_t(owned), [](size_t)
                                                                   { return size_t(1); }, [&](size_t row, auto out)
                                                                   { out[0] = cellComponent[row] == UnInitIndex ? UnInitIndex : components.LocalToGlobal(cellComponent[row]); }, 1); });
        EntityField<index> cellIds(cells, ids);
        const auto cellRoute = cellIds.BuildHaloRoute(cells);
        auto cellBinding = cellRoute.Bind(cellIds, cells);
        cellBinding.Begin().Wait();
        std::vector<std::pair<index, index>> edges;
        std::vector<index> remoteIds;
        context->LocalStage([&]
                            {
            const auto ghostRead = cellBinding.GhostValues().Read();
            const auto ghost = ghostRead.View();
            for (index cell = 0; cell < owned; ++cell)
                for (const auto &incidence : faces.CellFaces(cell))
                    if (incidence.kind == TreeOverset::ActiveFaceKind::Neighbor && incidence.neighbor >= owned)
                    {
                        const index other = ghost(incidence.neighbor-owned, 0);
                        DNDS_check_throw_info(other >= 0 && other < components.NumGlobal(),
                                              "active remote cell has no component");
                        edges.emplace_back(cellComponent[size_t(cell)], other);
                        remoteIds.push_back(other);
                    }
            summary.localBoundaryIncidences = edges.size();
            std::sort(edges.begin(), edges.end());
            edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
            std::sort(remoteIds.begin(), remoteIds.end());
            remoteIds.erase(std::unique(remoteIds.begin(), remoteIds.end()), remoteIds.end()); });
        components = components.WithGhosts(remoteIds);
        summary.localRemoteComponents = remoteIds.size();
        Runtime::Array<Label> labels;
        context->LocalStage([&]
                            {
            for (auto &edge : edges)
            {
                const auto local = components.GlobalToLocal(edge.second);
                DNDS_check_throw_info(local && *local >= components.NumOwned(), "missing remote component route");
                edge.second = *local - components.NumOwned();
            }
            labels = Runtime::BuildArrayRows<Label>(componentAnchors.size(), [](size_t) { return size_t(1); },
                [&](size_t row, auto out) { out[0] = {components.LocalToGlobal(index(row)), componentAnchors[row]}; }, 1); });
        EntityField<Label> field(components, labels, Runtime::ElementSchema::For<Label>());
        const auto route = field.BuildHaloRoute(components);
        auto binding = route.Bind(field, components);
        const uint64_t cap = maximumRounds ? std::min(maximumRounds, summary.globalLocalComponents) : summary.globalLocalComponents;
        bool converged = false;
        for (uint64_t round = 0; round < cap; ++round)
        {
            binding.Begin().Wait();
            int changed = 0;
            context->LocalStage([&]
                                {
                const auto ghostRead = binding.GhostValues().Read();
                const auto ghost = ghostRead.View();
                auto write = labels.Write();
                auto values = write.View();
                for (const auto &edge : edges)
                {
                    auto &value = values(edge.first, 0);
                    const auto &other = ghost(edge.second, 0);
                    const Label next{std::min(value.component, other.component), uint8_t(value.anchored | other.anchored)};
                    changed |= next.component != value.component || next.anchored != value.anchored;
                    value = next;
                } });
            ++summary.rounds;
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(changed, context->Communicator()))
            {
                converged = true;
                break;
            }
        }
        DNDS_check_throw_info(converged, "active-component propagation exceeded its round cap");
        std::array<uint64_t, 2> totals{};
        context->LocalStage([&]
                            {
            const auto values = labels.Read();
            for (index row = 0; row < components.NumOwned(); ++row)
                if (values.View()(row, 0).component == components.LocalToGlobal(row))
                {
                    ++totals[0];
                    totals[1] += values.View()(row, 0).anchored != 0;
                } });
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(totals, context->Communicator());
        summary.components = totals[0];
        summary.anchoredComponents = totals[1];
        return summary;
    }
}
