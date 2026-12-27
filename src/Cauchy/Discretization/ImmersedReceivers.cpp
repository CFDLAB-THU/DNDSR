#include "ImmersedObservations.hpp"
#include "ImmersedLeafSizes.hpp"
#include "FiniteVolume.hpp"
#include "ImmersedWall.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "Geom/Cartesian/RootQueryGeometry.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include <utility>

namespace DNDS::Cauchy::ImmersedDetail
{
    /// Patch and primitive numbers can repeat on different surfaces. The
    /// material catalog slot is stable across ranks during preparation.
    struct ReceiverPatch
    {
        index body, patch;
        bool operator==(const ReceiverPatch &other) const { return body == other.body && patch == other.patch; }
    };

    /// Deliver the physical site and its identity in the same sparse row.
    struct ReceiverAssignment
    {
        index body, leaf, patch, primitive, site, ownerRank, ownerRow;
        real point[3], normal[3], weight;
    };
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Cauchy::ImmersedDetail::ReceiverPatch>
    {
        static ElementSchema Get()
        {
            using T = Cauchy::ImmersedDetail::ReceiverPatch;
            return ElementSchema::Record("Cauchy.ReceiverPatch.v1", sizeof(T),
                                         {{"body", offsetof(T, body), ElementScalar::I64}, {"patch", offsetof(T, patch), ElementScalar::I64}},
                                         {}, alignof(T));
        }
    };

    template <>
    struct ElementSchemaProvider<Cauchy::ImmersedDetail::ReceiverAssignment>
    {
        static ElementSchema Get()
        {
            using T = Cauchy::ImmersedDetail::ReceiverAssignment;
            using S = ElementScalar;
            return ElementSchema::Record("Cauchy.ReceiverAssignment.v1", sizeof(T),
                                         {{"body", offsetof(T, body), S::I64},
                                          {"leaf", offsetof(T, leaf), S::I64},
                                          {"patch", offsetof(T, patch), S::I64},
                                          {"primitive", offsetof(T, primitive), S::I64},
                                          {"site", offsetof(T, site), S::I64},
                                          {"ownerRank", offsetof(T, ownerRank), S::I64},
                                          {"ownerRow", offsetof(T, ownerRow), S::I64},
                                          {"point", offsetof(T, point), S::F64, 3},
                                          {"normal", offsetof(T, normal), S::F64, 3},
                                          {"weight", offsetof(T, weight), S::F64}},
                                         {}, alignof(T));
        }
    };
}

namespace DNDS::Cauchy
{
    using Geom::tPoint;

    ImmersedCurvature ImmersedCurvature::Fit(int dim, real h, const std::vector<std::pair<index, tPoint>> &offsets)
    {
        ImmersedCurvature result;
        if (offsets.empty())
            return result;
        Eigen::MatrixXd design(offsets.size(), dim), inverse;
        Eigen::VectorXd weights(offsets.size());
        for (size_t j = 0; j < offsets.size(); ++j)
        {
            const auto &dx = offsets[j].second;
            DNDS_check_throw_info(h > 0 && dx.norm() > 0, "degenerate gradient-neighbor offset");
            weights[j] = h / dx.norm();
            design.row(j) = dx.head(dim).transpose() * (weights[j] / h);
        }
        result.complete = HardEigen::EigenSVDInverse(design, inverse, 1e-10, 1e-13).rank == dim;
        for (size_t j = 0; j < offsets.size(); ++j)
        {
            tPoint w = tPoint::Zero();
            w.head(dim) = inverse.col(j) * (weights[j] / h);
            result.entries.push_back({offsets[j].first, w});
        }
        return result;
    }

    namespace
    {
        namespace C = Geom::Cartesian;
        namespace R = Runtime;

        template <class Point>
        tPoint World(const Point &x)
        {
            tPoint v = tPoint::Zero();
            std::copy(x.begin(), x.end(), v.data());
            return v;
        }

        template <int dim>
        void AssignSites(const CartesianDomainSource<dim> &source, const ImmersedWall &wall,
                         const std::vector<BoundaryPoint> &faces, std::vector<ImmersedReceiver> &sites)
        {
            const auto &tree = source.space.Mesh().Topology();
            const auto &context = tree.Context();
            const C::RootQueryGeometry<dim> root(source.space.Mesh().Root(), tree.Topology().Height());
            const auto poses = wall.At(0, context);
            const auto meshRead = source.space.Mesh().AcquireRead();
            const auto grid = meshRead.HostView();
            using ImmersedDetail::ReceiverAssignment;
            using ImmersedDetail::ReceiverPatch;
            ImmersedDetail::WallQuadrature quadrature;
            context->LocalStage([&]
                                { quadrature = ImmersedDetail::Quadrature(wall, poses); });
            const auto &rule = quadrature.rule;
            const auto h = ImmersedDetail::LeafSizes(source.space, rule);
            std::vector<Geom::DyadicTree::LatticeBox<dim>> boxes;
            // Only surface-adjacent leaves have receiver metadata. Keep every
            // subface in FV order for the local nearest-face tie break.
            std::map<index, std::vector<std::pair<ReceiverPatch, index>>> rows;
            context->LocalStage([&]
                                {
                std::map<int, index> byZone;
                for (size_t b = 0; b < wall.bodies.size(); ++b)
                {
                    const auto zone = wall.bodies[b].surface.Zone();
                    const bool unique = byZone.emplace(zone, index(b)).second;
                    DNDS_check_throw_info(unique, "immersed bodies need distinct receiver zones");
                }
                std::vector<index> patches(faces.size(), -1);
                if (wall.stationary)
                    OMP::ForSetupRows(0, index(faces.size()), [&](index j)
                                      {
                        const auto &face = faces[size_t(j)];
                        if (!byZone.count(face.zone)) return;
                        const auto leaf = source.numbering->CellToLeaf(face.cell);
                        patches[size_t(j)] = wall.stationary->Project(Geom::tPointConstMap(face.point.data()),
                            2 * grid.CellSide(leaf), World(grid.CellCenter(leaf))).patch;
                    });
                for (size_t j = 0; j < faces.size(); ++j)
                {
                    const auto &f = faces[j];
                    const auto b = byZone.find(f.zone);
                    if (b == byZone.end()) continue;
                    const auto leaf = source.numbering->CellToLeaf(f.cell);
                    rows[leaf].emplace_back(ReceiverPatch{b->second, patches[j]}, index(j));
                }
                boxes.resize(rule.size());
                OMP::ForSetupRows(0, index(rule.size()), [&](index j)
                                  {
                    const auto &p = rule[size_t(j)].point;
                    tPoint r = tPoint::Constant(3 * h[size_t(j)]);
                    if constexpr (dim == 2) r.z() = 0;
                    const auto box = root.LatticeEnclosure({p - r, p + r});
                    DNDS_check_throw_info(box, "immersed quadrature outside tree");
                    boxes[size_t(j)] = *box;
                }); });
            const auto hits = tree.IntersectBoxes(boxes);
            std::map<std::pair<int, index>, index> slots;
            std::vector<R::RowRequest> requests;
            R::Array<ReceiverPatch> patches;
            context->LocalStage([&]
                                {
                tree.ValidateFor(hits);
                const auto read = hits.leaves.Read();
                for (size_t j = 0; j < rule.size(); ++j)
                    for (const auto &hit : read.View()[j])
                    {
                        auto [it, added] = slots.try_emplace({hit.owner, hit.local}, index(requests.size()));
                        if (added) requests.push_back({hit.owner, hit.local, it->second});
                    }
                patches = R::BuildArrayRows<ReceiverPatch>(tree.OwnedCount(),
                    [&](size_t i){ auto it = rows.find(i); return it == rows.end() ? size_t(0) : it->second.size(); },
                    [&](size_t i, auto out){
                        auto it = rows.find(i);
                        if (it != rows.end())
                            for (size_t k = 0; k < it->second.size(); ++k) out[k] = it->second[k].first;
                    }); });
            // A hit can serve quadrature sites from several bodies. Query the
            // leaf once and require the pair, even for analytic patch -1.
            const R::RowTransferPlan lookup(context, tree.OwnedCount(), index(requests.size()), requests);
            const auto received = Geom::Setup::Transfer(lookup, patches);
            R::Array<ReceiverAssignment> outbound;
            std::vector<std::vector<index>> send;
            const MPIInfo mpi(context->Communicator());
            context->LocalStage([&]
                                {
                send.resize(size_t(mpi.size));
                const auto read = hits.leaves.Read();
                const auto reply = received.Read();
                const auto hitRows = read.View();
                const auto patchRows = reply.View();
                const auto &slotMap = std::as_const(slots);
                std::vector<index> winners(rule.size());
                OMP::ForSetupRows(0, index(rule.size()), [&](index j)
                                  {
                    const auto &q = rule[size_t(j)];
                    const auto b = quadrature.owners[size_t(j)];
                    const ReceiverPatch target{index(b), q.patch};
                    std::optional<std::array<real, 4>> best;
                    index winner = -1;
                    for (const auto &hit : hitRows[j])
                    {
                        const auto slot = slotMap.at({hit.owner, hit.local});
                        const auto labels = patchRows[slot];
                        if (std::find(labels.begin(), labels.end(), target) == labels.end()) continue;
                        const tPoint x = root.Sample(hit.key, 1u << dim);
                        const tPoint dx = x - q.point;
                        const std::array<real, 4> key{dx.squaredNorm(), x.x(), x.y(), x.z()};
                        if ((best && key >= *best) || dx.dot(q.normal) <= 0 || dx.norm() > 3 * h[j] || (q.visible && !q.visible(x))) continue;
                        bool clear = true;
                        for (size_t other = 0; other < wall.bodies.size(); ++other)
                            if (other != b)
                            {
                                const auto [center, radius] = wall.bodies[other].surface.BoundingBall(poses[other].pose);
                                const auto t = std::clamp(dx.dot(center - q.point) / dx.squaredNorm(), real(0), real(1));
                                if ((q.point + t * dx - center).norm() <= radius) clear = false;
                            }
                        if (!clear) continue;
                        best = key;
                        winner = slot;
                    }
                    DNDS_check_throw_info(winner >= 0, "missing visible same-patch Cartesian receiver at physical quadrature site " + std::to_string(q.primitive));
                    winners[size_t(j)] = winner;
                });
                outbound = R::BuildArrayRows<ReceiverAssignment>(R::RowLayout::Dense(rule.size(), 1), [&](size_t j, auto out)
                {
                    const auto &q = rule[j];
                    const auto &row = requests[size_t(winners[j])];
                    send[row.sourceRank].push_back(index(j));
                    out[0] = ReceiverAssignment{index(quadrature.owners[j]), row.sourceRow, q.patch, q.primitive, q.site, q.ownerRank, q.ownerRow,
                                                {q.point.x(), q.point.y(), q.point.z()}, {q.normal.x(), q.normal.y(), q.normal.z()}, q.weight};
                }); });
            const auto route = R::SparseBatchExchange::Build(context, outbound.RowCount(), std::move(send));
            const auto incoming = route.Exchange(outbound);
            context->LocalStage([&]
                                {
                const auto records = incoming.Read();
                const auto receivedSites = records.View();
                const auto &faceRows = std::as_const(rows);
                const auto &offsets = route.ReceiveOffsets();
                const size_t first = sites.size();
                // The combined route delivers source-major rows. A stable
                // counting scatter restores body, source, quadrature order
                // so the floating-point load reduction retains its inputs.
                std::vector<size_t> next(wall.bodies.size(), 0), positions(size_t(incoming.RowCount()));
                for (index i = 0; i < incoming.RowCount(); ++i)
                    ++next.at(size_t(receivedSites(i, 0).body));
                size_t start = first;
                for (auto &count : next)
                {
                    const size_t n = count;
                    count = start;
                    start += n;
                }
                sites.resize(start);
                for (index i = 0; i < incoming.RowCount(); ++i)
                    positions[size_t(i)] = next[size_t(receivedSites(i, 0).body)]++;
                OMP::ForSetupRows(0, incoming.RowCount(), [&](index i)
                                  {
                    const int rank = int(std::upper_bound(offsets.begin(), offsets.end(), i) - offsets.begin() - 1);
                    const auto &q = receivedSites(i, 0);
                    const auto &surface = wall.bodies[size_t(q.body)].surface;
                    const tPoint origin = Geom::tPointConstMap(poses[size_t(q.body)].sample.center.data());
                    const tPoint point = Geom::tPointConstMap(q.point);
                    const ReceiverPatch target{q.body, q.patch};
                    index receiver = -1;
                    std::array<real, 4> best{};
                    for (const auto &[label, j] : faceRows.at(q.leaf))
                    {
                        if (!(label == target)) continue;
                        const tPoint x = Geom::tPointConstMap(faces[j].point.data());
                        const std::array<real, 4> key{(point - x).squaredNorm(), x.x(), x.y(), x.z()};
                        if (receiver < 0 || key < best) { receiver = j; best = key; }
                    }
                    DNDS_check_throw_info(receiver >= 0, "missing routed immersed receiver");
                    const auto numeric = source.numbering->LeafToCell(q.leaf);
                    DNDS_check_throw_info(numeric != UnInitIndex, "immersed receiver has no numerical cell");
                    sites[positions[size_t(i)]] = {surface.Body(), numeric, receiver, point, Geom::tPointConstMap(q.normal), point - origin,
                                                   World(grid.CellCenter(q.leaf)), q.weight, grid.CellSide(q.leaf), surface.Zone(), rank != tree.Rank(),
                                                   q.primitive, q.site, int(q.ownerRank), q.ownerRow};
                }); });
        }
    }

    ImmersedObservations::ImmersedObservations(const FiniteVolume &fv)
    {
        const auto &geometry = fv.PreparedGeometry();
        const int degree = fv.Settings().numerics.reconstruction == "variational" ? fv.Settings().numerics.cfv.maxOrder : 1;
        const auto faces = fv.BoundaryFaces();
        std::map<index, ImmersedCurvature> curvature;
        geometry.VisitSource([&](const auto &source)
                             {
            if constexpr (!std::is_same_v<std::decay_t<decltype(source)>,ssp<Geom::UnstructuredMesh>>)
            {
                AssignSites(source,*geometry.Immersed(),faces,_sites);
                fv.Metrics().Communication()->LocalStage([&]{
                    const auto read=source.space.Mesh().AcquireRead();
                    const auto grid=read.HostView();
                    const auto activeRead=source.solid.AcquireRead();
                    const auto active=activeRead.HostView();
                    const int dim=geometry.Dimension();
                    Geom::tGPoint axes=Geom::tGPoint::Identity();
                    for (int i=0;i<dim;++i)
                        for (int j=0;j<dim;++j) axes(i,j)=grid.root.axes[i][j];
                    _basis=CFV::Math::MakeCartesianTaylorBasis(dim,degree,axes);
                    if (degree>1 || !fv.Equation().IsACM()) return;
                    for (const auto &q:_sites)
                    {
                        if (curvature.count(q.cell)) continue;
                        std::vector<std::pair<index,tPoint>> offsets;
                        const auto leaf=source.numbering->CellToLeaf(q.cell);
                        for (auto f:grid.CellFaces(leaf))
                        {
                            const auto other=grid.OtherCell(leaf,f);
                            if (other<0 || !active.IsActive(other) || grid.IsPeriodicFace(f)) continue;
                            const auto numeric=source.numbering->LeafToCell(other);
                            DNDS_check_throw_info(numeric != UnInitIndex,"active curvature neighbor has no numerical cell");
                            offsets.emplace_back(numeric,World(grid.CellCenter(other))-q.center);
                        }
                        auto fit=ImmersedCurvature::Fit(dim,q.side,offsets);
                        for (auto &entry:fit.entries) entry.side=grid.CellSide(source.numbering->CellToLeaf(entry.neighbor));
                        curvature.emplace(q.cell,std::move(fit));
                    }
                });
            } });
        Pack(fv, curvature);
    }
}
