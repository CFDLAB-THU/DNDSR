#include "CartesianActiveComponents.hpp"
#include "Geom/Access/GeometryRows.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "Geom/Setup/MeshCounts.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <map>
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
    using Labels = Runtime::Array<Label>;
    using Indices = Runtime::Array<index>;
    using Halo = Setup::EntityHaloBatch;
    enum Progress
    {
        Done,
        Changed,
        Exhausted
    };

    struct Member : Setup::MeshMember
    {
        const ActiveComponentInput &input;
        ActiveComponentSummary summary;
        std::vector<index> cellComponent;
        std::vector<uint8_t> componentAnchors;
        std::vector<std::pair<index, index>> edges;
        index first = 0, firstGlobal = 0, firstGhost = 0;

        static MPIInfo Group(const ActiveComponentInput &in)
        {
            in.faces.Validate();
            const auto &context = in.faces.Cells().Communication();
            DNDS_check_throw_info(context, "active-component setup requires a domain communication context");
            return MPIInfo(context->Communicator());
        }

        explicit Member(const ActiveComponentInput &in) : MeshMember(Group(in)), input(in) {}

        DNDS_LOCAL_OPERATOR std::string Describe() const { return std::to_string(input.maximumRounds); }

        DNDS_LOCAL_OPERATOR int Contract()
        {
            const auto &anchors = input.ownedAnchors;
            const index owned = input.faces.Cells().NumOwned();
            DNDS_check_throw_info(input.faces.GetDevice() == Runtime::Device::Host() &&
                                      (anchors.empty() || anchors.size() == size_t(owned)),
                                  "active-component anchors must match owned host rows");
            for (auto flag : anchors)
                DNDS_check_throw_info(flag <= 1, "active-component anchor flags must be binary");
            const auto read = input.faces.AcquireRead();
            const auto faces = read.HostView();
            std::vector<index> parent(size_t(owned), 0);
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
                            if (heights[size_t(a)] < heights[size_t(b)])
                                std::swap(a, b);
                            parent[size_t(b)] = a;
                            if (heights[size_t(a)] == heights[size_t(b)])
                                ++heights[size_t(a)];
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
                    if (!anchors.empty())
                        componentAnchors[size_t(component)] |= anchors[size_t(cell)];
                }
            summary.localComponents = componentAnchors.size();
            return componentAnchors.empty() ? Done : Changed;
        }

        // Exchange owner-local packed row numbers. A fragment's label,
        // unlike its transport row, follows its own mesh's rank ordering.
        DNDS_LOCAL_OPERATOR void Pack(Indices::WriteLease &ids, Labels::WriteLease &labels, index &cursor) const
        {
            for (const auto local : cellComponent)
                ids.View()(cursor++, 0) = local == UnInitIndex ? UnInitIndex : first + local;
            for (index i = 0; i < index(componentAnchors.size()); ++i)
                labels.View()(first + i, 0) = Label{firstGlobal + i, componentAnchors[i]};
        }

        DNDS_LOCAL_OPERATOR void Connect(const Indices::ReadLease &halo, std::vector<Runtime::RowRequest> &requests)
        {
            const auto read = input.faces.AcquireRead();
            const auto faces = read.HostView();
            const auto numbering = input.faces.Cells().ReadNumbering();
            // Deduplicate per remote fragment, even if several owned
            // fragments touch it or the mesh repeats a periodic incidence.
            std::map<std::pair<int, index>, index> remote;
            for (index cell = 0; cell < faces.ownedCells; ++cell)
                for (const auto &incidence : faces.CellFaces(cell))
                    if (incidence.kind == TreeOverset::ActiveFaceKind::Neighbor && incidence.neighbor >= faces.ownedCells)
                    {
                        const auto ghost = incidence.neighbor - faces.ownedCells;
                        const auto row = halo.View()(firstGhost + ghost, 0);
                        DNDS_check_throw_info(row >= 0 && row != UnInitIndex, "active remote cell has no component");
                        const auto owner = numbering.OwnerRow(numbering.LocalToGlobal(incidence.neighbor)).first;
                        const int peer = controlRanks.at(owner);
                        const auto [it, inserted] = remote.emplace(std::make_pair(peer, row), index(requests.size()));
                        if (inserted)
                            requests.push_back({peer, row, it->second});
                        edges.emplace_back(first + cellComponent[cell], it->second);
                    }
            summary.localBoundaryIncidences = edges.size();
            summary.localRemoteComponents = remote.size();
            std::sort(edges.begin(), edges.end());
            edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
            cellComponent.clear();
        }

        DNDS_LOCAL_OPERATOR int Advance(const Labels::ReadLease &incoming, Labels::WriteLease &owned)
        {
            const auto ghost = ReadGeometryRows<1>(incoming);
            const auto values = owned.View<Runtime::FixedRows<1, 1>>();
            bool changed = false;
            for (const auto &edge : edges)
            {
                auto &value = values(edge.first, 0);
                const auto &other = ghost(edge.second, 0);
                const Label next{std::min(value.component, other.component), uint8_t(value.anchored | other.anchored)};
                changed |= next.component != value.component || next.anchored != value.anchored;
                value = next;
            }
            ++summary.rounds;
            if (!changed)
                return Done;
            const auto cap = input.maximumRounds ? std::min(input.maximumRounds, summary.globalLocalComponents) : summary.globalLocalComponents;
            return summary.rounds < cap ? Changed : Exhausted;
        }

        DNDS_LOCAL_OPERATOR void Count(const Labels::ReadLease &labels, std::vector<uint64_t> &totals) const
        {
            const auto values = ReadGeometryRows<1>(labels);
            for (index i = 0; i < index(componentAnchors.size()); ++i)
                if (values(first + i, 0).component == firstGlobal + i)
                {
                    ++totals[2 * slot];
                    totals[2 * slot + 1] += values(first + i, 0).anchored != 0;
                }
        }
    };
}

namespace DNDS::Geom::Cartesian
{
    std::vector<std::optional<ActiveComponentSummary>> FindActiveComponentsBatch(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<ActiveComponentInput>> &inputs)
    {
        using namespace ComponentDetail;
        DNDS_check_throw_info(control, "active-component setup requires a control context");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Member> group(mpi, control, inputs);
        auto active = group.Maxima([](Member &mesh)
                                   { return mesh.Contract(); });
        std::vector<std::optional<ActiveComponentSummary>> result;
        MPI::LocalStage(mpi, [&]
                        {
            result.resize(inputs.size());
            for (Member &mesh : group.members)
                result[mesh.slot] = mesh.summary; });
        const auto pending = [&]
        { return std::find(active.begin(), active.end(), Changed) != active.end(); };
        if (!pending())
            return result;

        // Prefixes preserve the one-mesh algorithm's labels and round count,
        // including on a subset whose rank order differs from control.
        Setup::MeshCounts<1> counts(group, [](const Member &mesh)
                                    { return std::array<index, 1>{index(mesh.summary.localComponents)}; });
        std::vector<Halo::Space> spaces;
        index fragments = 0, ghosts = 0;
        MPI::LocalStage(mpi, [&]
                        {
            spaces.resize(inputs.size());
            for (Member &mesh : group.members)
            {
                const auto &cells = mesh.input.faces.Cells();
                const auto [prefix, total] = counts.Prefix(mesh);
                mesh.firstGlobal = prefix[0];
                mesh.summary.globalLocalComponents = total[0];
                mesh.first = fragments;
                mesh.firstGhost = ghosts;
                fragments = CheckedSize::Add(fragments, index(mesh.summary.localComponents));
                ghosts = CheckedSize::Add(ghosts, cells.NumGhost());
                spaces[mesh.slot] = {std::cref(cells), mesh.mpi.comm};
            } });
        Labels labels, replies;
        std::vector<Runtime::RowRequest> requests;
        {
            const auto route = Halo::Compile(control, spaces);
            Indices ids;
            MPI::LocalStage(mpi, [&]
                            {
                labels = Labels(Runtime::RowLayout::Dense(fragments, 1));
                ids = Indices(Runtime::RowLayout::Dense(route.SourceRows(), 1));
                auto id = ids.Write();
                auto value = labels.Write();
                index cursor = 0;
                for (const Member &mesh : group.members)
                    mesh.Pack(id, value, cursor);
                DNDS_check_throw_info(cursor == route.SourceRows() && ghosts == route.DestinationRows(), "invalid active-component halo"); });
            const auto halo = Setup::Transfer(route, ids);
            MPI::LocalStage(mpi, [&]
                            {
                const auto read = halo.Read();
                for (Member &mesh : group.members)
                    mesh.Connect(read, requests); });
        }

        const Runtime::RowTransferPlan route(control, fragments, index(requests.size()), requests);
        const Runtime::PayloadPlan payload(route, labels.Layout(), Runtime::ElementSchema::For<Label>());
        MPI::LocalStage(mpi, [&]
                        { replies = Labels(payload.DestinationLayout()); });
        const auto binding = payload.Bind(labels, replies);
        while (pending())
        {
            binding.Begin().Wait();
            // A rank with no local changes must still serve its peers until
            // its entire mesh has settled. Retain converged labels unchanged.
            active = group.Maxima([&](Member &mesh)
                                  {
                if (!active[mesh.slot]) return int(Done);
                const auto incoming = replies.Read();
                auto owned = labels.Write();
                return mesh.Advance(incoming, owned); });
            DNDS_check_throw_info(std::find(active.begin(), active.end(), Exhausted) == active.end(),
                                  "active-component propagation exceeded its round cap");
        }
        std::vector<uint64_t> totals;
        MPI::LocalStage(mpi, [&]
                        {
            totals.resize(inputs.size() * 2);
            const auto read = labels.Read();
            for (const Member &mesh : group.members)
                mesh.Count(read, totals); });
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{totals.data(), totals.size()}, mpi.comm);
        for (Member &mesh : group.members)
        {
            mesh.summary.components = totals[2 * mesh.slot];
            mesh.summary.anchoredComponents = totals[2 * mesh.slot + 1];
            result[mesh.slot] = mesh.summary;
        }
        return result;
    }
}
