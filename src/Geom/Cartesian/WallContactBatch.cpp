#include "WallContactBatch.hpp"
#include "Geom/Setup/MeshCredits.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <cstring>
#include <sstream>

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        // Fixed-width wire record permits both dimensions in the same exchange.
        // Floating point values retain their exact bit patterns.
        struct Record
        {
            int peer = 0;
            std::array<index, 11> data{};
            static constexpr int width = 11;
            void Pack(SpanView<index> dst) const { std::copy(data.begin(), data.end(), dst.data()); }
            static Record Unpack(int peer, SpanView<const index> src)
            {
                Record r;
                r.peer = peer;
                std::copy_n(src.data(), width, r.data.begin());
                return r;
            }
        };
        index Bits(real value)
        {
            static_assert(sizeof(index) == sizeof(real));
            index out;
            std::memcpy(&out, &value, sizeof(out));
            return out;
        }
        real Real(index value)
        {
            real out;
            std::memcpy(&out, &value, sizeof(out));
            return out;
        }

        struct Lane : Setup::MeshMember
        {
            const WallContactBatch::Slot::value_type &input;
            std::vector<Record> outgoing, received;
            struct Packet
            {
                index row;
                int peer;
            };
            std::vector<Packet> pending;
            size_t first = 0, next = 0;
            std::variant<RootQueryGeometry<2>, RootQueryGeometry<3>> frame;
            std::vector<std::vector<int>> routes;

            explicit Lane(const std::variant<WallContactBatch::Input<2>, WallContactBatch::Input<3>> &value)
                : MeshMember(std::visit([](const auto &v)
                                        { return MPIInfo(v.tree.Context()->Communicator()); }, value)),
                  input(value), frame(std::visit([](const auto &v) -> decltype(frame)
                                                 { return RootQueryGeometry(v.root, v.tree.Topology().Height()); }, value))
            {
                std::visit([](const auto &v)
                           { v.source.ValidateDistributedFor(*v.tree.Context()); }, input);
            }
            std::string Describe() const
            {
                return std::visit([](const auto &v)
                                  {
                    std::ostringstream out; out << v.tree.Generation() << '/' << v.budget << '/' << v.computeNominal << '/' << v.source.PhysicalDimension(); return out.str(); }, input);
            }
            DNDS_LOCAL_OPERATOR void Prepare()
            {
                std::visit([&](const auto &v)
                           {
                    v.counters={};
                    DNDS_check_throw_info(v.budget > 0 && v.budget <= size_t(INT64_MAX) && v.facets.size() == size_t(v.source.Size()), "invalid bounded wall contact input"); }, input);
            }
            template <int dim>
            std::optional<Packet> Select(const WallContactBatch::Input<dim> &v)
            {
                const auto &geometry = std::get<RootQueryGeometry<dim>>(frame);
                const auto latticeRoot = v.tree.Bounds(v.tree.Topology().Root());
                auto &c = v.counters;
                while (true)
                {
                    if (next == routes.size())
                    {
                        first += routes.size();
                        next = 0;
                        routes.clear();
                        if (first == v.facets.size())
                            return {};
                        const size_t n = std::min(std::min(v.budget, size_t(64) * size_t(OMP::DistributedThreads())), v.facets.size() - first);
                        routes.resize(n);
                        std::vector<DyadicTree::TreePredicateQueryCounters> counts(n);
                        std::vector<uint64_t> exact(n);
                        std::vector<std::optional<real>> gaps(n);
                        for (size_t i = 0; i < n; ++i)
                            if (v.facets[first + i])
                                gaps[i] = v.padding(v.source.Primitive(index(first + i)).bodyId, v.source.RepresentationError(index(first + i)));
                        OMP::ForSetupRows(0, index(n), [&](index i)
                                          {
                            if (!gaps[size_t(i)]) return;
                            const auto &facet = *v.facets[first + size_t(i)];
                            const auto bounds = facet.Bounds();
                            v.tree.VisitIntersectingRanks(latticeRoot, [&](const auto &node) {
                                const auto box = RootQueryGeometry<dim>::Expand(geometry.CellBounds(node), *gaps[size_t(i)]);
                                if (!geometry.Intersects(bounds, box)) return false;
                                ++exact[size_t(i)]; return facet.HasBoxContact(box);
                            }, [&](int peer) { routes[size_t(i)].push_back(peer); }, &counts[size_t(i)]); });
                        for (size_t i = 0; i < n; ++i)
                        {
                            c.exactTests += exact[i];
                            c.tree.tree.routeNodeVisits += counts[i].tree.routeNodeVisits;
                            c.tree.rankPredicateTests += counts[i].rankPredicateTests;
                            c.tree.emittedRanks += counts[i].emittedRanks;
                        }
                    }
                    auto &peers = routes[next];
                    if (peers.empty())
                    {
                        ++next;
                        continue;
                    }
                    Packet packet{index(first + next), peers.back()};
                    peers.pop_back();
                    ++c.routedFacets;
                    return packet;
                }
            }
            size_t Capacity() const
            {
                return std::visit([](const auto &v)
                                  { return v.budget; }, input);
            }
            DNDS_LOCAL_OPERATOR std::optional<Packet> Next()
            {
                return std::visit([&](const auto &v)
                                  { return Select(v); }, input);
            }
            DNDS_LOCAL_OPERATOR void Pack(Setup::MeshCredits<Lane> &credits)
            {
                std::visit([&](const auto &v)
                           {
                    auto &c=v.counters;
                    c.peakPending=std::max(c.peakPending,uint64_t(pending.size()));
                    c.credits+=credits.Traffic(*this);
                    c.rounds+=credits.Active(*this);
                    credits.Pack(*this,[&](const Packet &p) {
                        Record r; r.peer = p.peer;
                        r.data[0] = v.source.Primitive(p.row).bodyId;
                        r.data[1] = Bits(v.source.RepresentationError(p.row));
                        const auto points = v.source.Geometry(p.row).Coordinates();
                        for (int j = 0; j < points.size(); ++j) r.data[size_t(j) + 2] = Bits(points.data()[j]);
                        outgoing.push_back(r);
                        ++v.counters.facets.issuedRows;
                        v.counters.facets.sentRows += p.peer != mpi.rank;
                    }); }, input);
            }
            template <int dim>
            void ConsumeImpl(const WallContactBatch::Input<dim> &v)
            {
                auto &c = v.counters;
                DNDS_check_throw_info(received.size() <= v.budget, "wall facet receiver credit bound failed");
                c.peakReceived = std::max(c.peakReceived, uint64_t(received.size()));
                c.servedFacets += received.size();
                const auto &geometry = std::get<RootQueryGeometry<dim>>(frame);
                const auto latticeRoot = v.tree.Bounds(v.tree.Topology().Root());
                for (const auto &r : received)
                {
                    c.facets.receivedRows += r.peer != mpi.rank;
                    const index body = r.data[0];
                    const auto gap = v.padding(body, Real(r.data[1]));
                    DNDS_check_throw_info(gap, "wall facet receiver has no matching body padding");
                    std::array<real, 3 * dim> points;
                    for (int j = 0; j < 3 * dim; ++j)
                        points[size_t(j)] = Real(r.data[size_t(j) + 2]);
                    if (const auto &plane = v.source.Symmetry(); plane && body >= 0)
                        for (int j = 0; j < dim; ++j)
                        {
                            const tPoint x = plane->Snap(tPointConstMap(points.data() + 3 * j));
                            std::copy_n(x.data(), 3, points.data() + 3 * j);
                        }
                    const auto facet = ElementsGeometry::PreparedSimplex::Prepare(ElementsGeometry::P1GeometryView(dim == 2 ? Elem::Line2 : Elem::Tri3, points.data(), dim));
                    const auto bounds = facet.Bounds();
                    const auto box = [&](const auto &node)
                    { return RootQueryGeometry<dim>::Expand(geometry.CellBounds(node), *gap); };
                    v.tree.VisitOwnedLeaves(latticeRoot, [&](const auto &node)
                                            {
                        const auto b = box(node);
                        if (!geometry.Intersects(bounds, b)) return false;
                        if ((bounds.upper - bounds.lower).maxCoeff() <= 2 * std::ldexp(v.root.side, -int(node.level))) return true;
                        ++c.exactTests; return facet.HasBoxContact(b); }, [&](index leaf)
                                            {
                        const auto node = v.tree.OwnedNode(leaf);
                        ++c.exactTests;
                        if (!facet.HasBoxContact(box(node))) return;
                        bool nominal = v.computeNominal;
                        if (nominal && *gap) { ++c.exactTests; nominal = facet.HasBoxContact(geometry.CellBounds(node)); }
                        v.emit(leaf, body, nominal, *gap); }, &c.tree);
                }
                received.clear();
            }
            DNDS_LOCAL_OPERATOR void Consume()
            {
                std::visit([&](const auto &v)
                           { ConsumeImpl(v); }, input);
            }
        };
    }

    void WallContactBatch::Run(const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<Slot> &slots)
    {
        DNDS_check_throw_info(control, "wall contact batch requires control context");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Lane> batch(mpi, control, slots);
        MPI::LocalStage(mpi, [&]
                        { for (Lane &lane : batch.members) lane.Prepare(); });
        using Exchange = Setup::MeshRecords<Lane, Record>;
        for (uint64_t round = 0;; ++round)
        {
            Setup::MeshCredits<Lane> credits;
            if (!credits.Prepare(batch, round))
                break;
            MPI::LocalStage(mpi, [&]
                            { for(Lane &lane:batch.members) lane.Pack(credits); });
            auto posted = Exchange::Submit(batch);
            posted.Wait();
            MPI::LocalStage(mpi, [&]
                            {
                for (Lane &lane : batch.members) lane.Consume();
                Setup::MeshCredits<Lane>::ReleaseRecords(batch); });
        }
        MPI::LocalStage(mpi, [&]
                        { for (Lane &lane : batch.members) std::visit([&](const auto &v) {
            const uint64_t bytes = Record::width * sizeof(index);
            v.counters.facets.sentBytes = v.counters.facets.sentRows * bytes;
            v.counters.facets.receivedBytes = v.counters.facets.receivedRows * bytes;
        }, lane.input); });
    }
}
