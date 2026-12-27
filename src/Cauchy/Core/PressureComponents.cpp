#include "PressureComponents.hpp"
#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include <numeric>

namespace DNDS::Cauchy::Pressure
{
    namespace R = Runtime;
    namespace
    {
        struct LocalDomain
        {
            std::vector<index> fragment;
            std::vector<BoundaryPoint> centers, quadrature;
            const Geom::Cartesian::CartesianCellNumbering *numbering = nullptr;
        };
        struct Edge
        {
            index receiver;
            int owner;
            index domain, cell;
            bool ordinary;
            auto Key() const { return std::tie(receiver, owner, domain, cell, ordinary); }
        };
        struct Vertex
        {
            Label identity, minimum;
            bool physical = false;
            bool fromAnchor = false, toAnchor = false;
        };

        // Each undirected edge joins ordinary fluid fragments. Directed
        // samples send pressure information from donor to receiver only.
        class Graph
        {
            const DomainPlacement &placement;
            const index background;
            std::vector<Vertex> vertices;
            std::vector<Edge> edges;
            std::vector<LocalDomain> domains;

            auto Key(const Label &key) const
            {
                return std::make_tuple(key.domain != background, key.domain, key.cell);
            }

            void AddDomain(index d, const Domain &domain)
            {
                const auto &fv = domain.Discretization();
                const auto &metrics = fv.Metrics();
                const auto owned = metrics.NumCell();
                const auto ids = CheckpointMetadata::CellIds(domain);
                const auto persistent = ids.Read();
                auto &local = domains[d];
                if (metrics.IsCartesian())
                    local.numbering = &metrics.CartesianNumbering();
                local.centers = fv.BoundaryFaces();
                local.quadrature = fv.BoundaryPoints();
                auto &labels = local.fragment;
                labels.assign(owned, -1);
                const auto adjacency = fv.JacobianColumns();
                // This graph is built on the controller, including when the
                // metric publication already lives on a CUDA device.
                std::vector<uint8_t> active(owned, 1);
                if (const auto *rows = metrics.OversetRows())
                    for (auto cell : rows->inactive)
                        active.at(cell) = 0;
                else if (metrics.IsCartesian())
                {
                    const auto host = metrics.Placed(R::Device::Host(), {metrics.Device(), nullptr});
                    const auto read = host.AcquireRead();
                    read.VisitCells([&](auto cells)
                                    {
                        for (index i=0;i<owned;++i)
                            active[i]=cells.IsActive(i); });
                }
                {
                    std::vector<index> work;
                    for (index i = 0; i < owned; ++i)
                    {
                        if (!active[i] || labels[i] >= 0)
                            continue;
                        const index id = index(vertices.size());
                        auto &vertex = vertices.emplace_back();
                        vertex.identity = {d, persistent.View()(i, 0)};
                        work.clear();
                        labels[i] = id;
                        work.push_back(i);
                        while (!work.empty())
                        {
                            const auto cell = work.back();
                            work.pop_back();
                            vertex.identity.cell = std::min(vertex.identity.cell, persistent.View()(cell, 0));
                            for (auto other : adjacency[cell])
                                if (other < owned && labels[other] < 0)
                                {
                                    DNDS_check_throw_info(active[other], "pressure stencil enters a hole");
                                    labels[other] = id;
                                    work.push_back(other);
                                }
                        }
                    }
                }
                const auto numbering = metrics.Cells().ReadNumbering();
                for (index cell = 0; cell < owned; ++cell)
                    for (auto other : adjacency[cell])
                        if (other >= owned)
                        {
                            const auto [rank, row] = numbering.OwnerRow(numbering.LocalToGlobal(other));
                            edges.push_back({labels[cell], placement.SimulationRank(d, rank), d, row, true});
                        }
                for (const auto &point : local.centers)
                    if (!point.interface && fv.IsPressureAnchorZone(point.zone))
                        vertices.at(labels.at(point.cell)).physical = true;
            }

            void Propagate()
            {
                const auto context = placement.ControlContext();
                const auto n = index(edges.size());
                std::vector<std::vector<index>> targets(placement.Size());
                R::Array<index> addresses(R::RowLayout::Dense(n, 3));
                {
                    auto write = addresses.Write();
                    for (index i = 0; i < n; ++i)
                    {
                        const auto &e = edges[i];
                        targets.at(e.owner).push_back(i);
                        write.View()(i, 0) = e.domain;
                        write.View()(i, 1) = e.cell;
                        write.View()(i, 2) = e.ordinary;
                    }
                }
                const auto batch = R::SparseBatchExchange::Build(context, n, std::move(targets));
                const auto requests = batch.Exchange(addresses);
                const auto m = requests.RowCount();
                std::vector<index> donor(m);
                const auto keys = requests.Read();
                context->LocalStage([&]
                                    {
                    for (index j=0;j<m;++j)
                    {
                        const auto &domain=domains.at(keys.View()(j,0));
                        index cell=keys.View()(j,1);
                        // Ordinary partition edges already carry owner compact
                        // rows. Directed interface samples carry material leaves.
                        if (!keys.View()(j,2) && domain.numbering)
                            cell=domain.numbering->LeafToCell(cell);
                        DNDS_check_throw_info(cell>=0 && cell<index(domain.fragment.size()),
                                              "invalid pressure donor row");
                        donor[j]=domain.fragment[cell];
                        DNDS_check_throw_info(donor[j]>=0,"pressure graph has an inactive donor");
                    } });
                // Requests and replies are one-to-one per edge. Only interface
                // and partition incidences travel, including empty participants.
                R::Array<index> send(R::RowLayout::Dense(n, 5)), receive(R::RowLayout::Dense(m, 5));
                R::Array<index> reply(receive.Layout()), returned(send.Layout());
                const auto bind = [](R::RowTransferPlan route, auto &src, auto &dst)
                {
                    return R::PayloadPlan(route, src.Layout(), dst.Layout(), R::ElementSchema::For<index>())
                        .Bind(src, dst, R::TransferTransport::Direct, {R::TransferMode::Transient});
                };
                const auto outward = bind(batch.Route(), send, receive);
                const auto inward = bind(batch.Route().Reverse(), reply, returned);
                const auto pack = [](auto view, index row, const Vertex &v)
                {
                    view(row, 0) = v.minimum.domain;
                    view(row, 1) = v.minimum.cell;
                    view(row, 2) = v.minimum.referenced;
                    view(row, 3) = v.fromAnchor;
                    view(row, 4) = v.toAnchor;
                };
                bool changed;
                const auto merge = [&](Vertex &v, auto view, index row, bool forward, bool backward)
                {
                    Label other{view(row, 0), view(row, 1)};
                    if (Key(other) < Key(v.minimum))
                    {
                        v.minimum.domain = other.domain;
                        v.minimum.cell = other.cell;
                        changed = true;
                    }
                    const auto update = [&](bool &flag, bool value)
                    {
                        if (value && !flag)
                        {
                            flag = true;
                            changed = true;
                        }
                    };
                    update(v.minimum.referenced, view(row, 2));
                    update(v.fromAnchor, forward && view(row, 3));
                    update(v.toAnchor, backward && view(row, 4));
                };
                // First propagate weak minima, physical references and their
                // forward reachability. Then test both directions on free groups.
                for (auto &v : vertices)
                {
                    v.minimum = v.identity;
                    v.minimum.referenced = v.fromAnchor = v.physical;
                }
                for (int phase = 0; phase < 2; ++phase)
                {
                    if (phase)
                        for (auto &v : vertices)
                            if (!v.minimum.referenced)
                                v.fromAnchor = v.toAnchor = Key(v.minimum) == Key(v.identity);
                    do
                    {
                        changed = false;
                        {
                            auto write = send.Write();
                            for (index i = 0; i < n; ++i)
                                pack(write.View(), i, vertices[edges[i].receiver]);
                        }
                        outward.Begin().Wait();
                        {
                            auto read = receive.Read();
                            auto write = reply.Write();
                            for (index j = 0; j < m; ++j)
                            {
                                auto &v = vertices[donor[j]];
                                merge(v, read.View(), j, keys.View()(j, 2), true);
                                pack(write.View(), j, v);
                            }
                        }
                        inward.Begin().Wait();
                        {
                            auto read = returned.Read();
                            for (index i = 0; i < n; ++i)
                                merge(vertices[edges[i].receiver], read.View(), i, true, edges[i].ordinary);
                        }
                    } while (MPI::AllreduceValue<MPI::Reduction::Max>(int(changed), placement.Control()));
                }
                context->LocalStage([&]
                                    {
                    for (const auto &v:vertices)
                        DNDS_check_throw_info(v.fromAnchor && (v.minimum.referenced || v.toAnchor),
                            "unresolved pressure dependency at domain "+std::to_string(v.identity.domain)+
                            " cell "+std::to_string(v.identity.cell)+" in component "+std::to_string(v.minimum.domain)+
                            "/"+std::to_string(v.minimum.cell)); });
            }

        public:
            Graph(const DomainPlacement &p, index bg) : placement(p), background(bg), domains(p.DomainNumber()) {}
            Membership Build(const SimulationConfig &config, const std::vector<std::unique_ptr<Domain>> &local,
                             const std::vector<InterfaceDonorRow> &samples)
            {
                placement.ControlContext()->LocalStage([&]
                                                       {
                    for (auto d:placement.LocalDomains())
                        if (config.Domains()[d].settings.connectedPressure) AddDomain(d,*local[d]);
                    for (const auto &sample:samples)
                    {
                        if (!config.Domains()[sample.receiver].settings.connectedPressure) continue;
                        const auto &receiver=domains.at(sample.receiver);
                        const auto &point=(sample.center ? receiver.centers : receiver.quadrature).at(sample.packetRow);
                        const auto fragment=receiver.fragment.at(point.cell);
                        DNDS_check_throw_info(point.interface && fragment>=0,"invalid pressure receiver");
                        edges.push_back({fragment,sample.donorRank,sample.donor,sample.donorOwnedCell,false});
                    }
                    std::sort(edges.begin(),edges.end(),[](const auto &a,const auto &b){return a.Key()<b.Key();});
                    edges.erase(std::unique(edges.begin(),edges.end(),[](const auto &a,const auto &b){return a.Key()==b.Key();}),edges.end()); });
                Propagate();
                Membership result(domains.size());
                for (auto d : placement.LocalDomains())
                    for (auto node : domains[d].fragment)
                        result[d].push_back(node < 0 ? Label{} : vertices[node].minimum);
                return result;
            }
        };
    }

    Membership Resolve(const SimulationConfig &config, const DomainPlacement &placement,
                       const std::vector<std::unique_ptr<Domain>> &domains, const std::vector<InterfaceDonorRow> &samples)
    {
        index bg = -1;
        if (config.TreeOverset())
            for (index d = 0; d < placement.DomainNumber(); ++d)
                if (placement.Group(d).name == config.TreeOverset()->background)
                    bg = d;
        return Graph(placement, bg).Build(config, domains, samples);
    }
}
