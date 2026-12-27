#include "StationaryWallSupport.hpp"
#include "BoundaryTreeContacts.hpp"
#include "WallFootprint.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Boundary/NearestCandidates.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Spatial/BoundingBoxTree.hpp"
#include "Geom/Setup/MeshCredits.hpp"
#include "Geom/Setup/MeshCounts.hpp"
#include "Geom/Setup/GatherRound.hpp"
#include <cstring>
#include <sstream>
#include <map>
#include <mutex>
#include <variant>

namespace DNDS::Geom::Cartesian
{
    namespace Q = ElementsGeometry;
    namespace
    {
        using Hit = Q::BoundarySegmentContact;
        struct Facet
        {
            BoundaryPrimitive id;
            int ownerRank = -1;
            real error;
            Q::PreparedBoundarySimplex geometry;
            tSmallCoords nodes;
            tPoint normal, physicalNormal;
            real area;

            static tPoint AreaVector(const tSmallCoords &nodes)
            {
                const tPoint e = nodes.col(1) - nodes.col(0);
                if (nodes.cols() == 2)
                    return {e.y(), -e.x(), 0};
                return .5 * e.cross(tPoint(nodes.col(2) - nodes.col(0)));
            }

            Facet(BoundaryPrimitive id, real error, const Q::P1GeometryView &view, int winding, const tSmallCoords &logical)
                : id(id), error(error), geometry(Q::PreparedBoundarySimplex::Prepare(
                                            Q::P1GeometryView(view.Type(), logical.data(), logical.cols()))),
                  nodes(view.Coordinates()), normal(AreaVector(logical)), physicalNormal(AreaVector(nodes))
            {
                area = physicalNormal.norm();
                DNDS_check_throw_info(std::isfinite(area) && area > 0, "degenerate stationary wall primitive");
                physicalNormal *= winding / area;
                normal *= winding / normal.norm();
            }

            tPoint FeatureNormal(const Q::BoundaryClosestWitness &witness, const std::optional<BoundarySymmetry> &plane) const
            {
                if (nodes.cols() == 2 || witness.FeatureDimension() != 0)
                    return normal;
                const auto weights = witness.BarycentricWeights();
                for (int i = 0; i < 3; ++i)
                    if (weights[i].lower == 1)
                    {
                        const auto vertex = [&](int j) -> tPoint
                        { return plane ? plane->Snap(nodes.col(j)) : tPoint(nodes.col(j)); };
                        const tPoint a = vertex((i + 1) % 3) - vertex(i);
                        const tPoint b = vertex((i + 2) % 3) - vertex(i);
                        return normal * std::atan2(a.cross(b).norm(), a.dot(b));
                    }
                DNDS_check_throw_info(false, "missing incident wall vertex");
                return {};
            }
        };

        SpatialBox SegmentBox(const Q::GeometryPoint &a, const Q::GeometryPoint &b)
        {
            const auto from = a.Bounds(), to = b.Bounds();
            return {from.lower.cwiseMin(to.lower), from.upper.cwiseMax(to.upper)};
        }
    }

    struct StationaryWallSupport::SetupData
    {
        std::variant<std::monostate, CartesianSolidMask<2>, CartesianSolidMask<3>> certificate;
        std::vector<SolidCellRecord> centers;
    };

    struct StationaryWallSupport::Data
    {
        std::vector<Facet> facets;
        std::optional<BoundarySymmetry> symmetry;
        std::vector<size_t> quadrature;
        int owner = -1, zone = -1;
        std::optional<BoundingBoxTree> boxes;
        StationaryWallCounters counters;
        real maximumRepresentationError = 0;

        struct Projection
        {
            Q::GeometryPoint point;
            tPoint normal;
            size_t facet;
            bool fluid;
        };

        enum class Query
        {
            CenterSign,
            Projection
        };

        Projection Closest(const Q::GeometryPoint &x, real range, Query query) const
        {
            const auto box = x.Bounds().Expanded(range);
            NearestCandidates candidates(x, range);
            boxes->QueryBox({box.lower, box.upper}, [&](index i)
                            { candidates.Add(i, facets[i].geometry); });
            uint64_t tests = 0;
            auto ties = candidates.Closest([&](index i) -> const auto &
                                           { return facets[i].geometry; }, tests);
            DNDS_check_throw_info(!ties.empty(), "incomplete stationary wall support or projection beyond range");
            std::sort(ties.begin(), ties.end(), [&](const auto &a, const auto &b)
                      { return facets[a.first].id.id < facets[b.first].id.id; });
            // Separate equally distant *different* features. Only facets at
            // the same exact nearest point contribute to its pseudonormal.
            std::map<std::string, std::vector<size_t>> groups;
            for (size_t i = 0; i < ties.size(); ++i)
                groups[ties[i].second.Point().CanonicalEncoding()].push_back(i);
            std::optional<Projection> result;
            for (const auto &[key, group] : groups)
            {
                const auto &[first, hit] = ties[group.front()];
                if (query == Query::Projection && first != ties.front().first)
                    continue;
                const auto feature = hit.FeatureDimension();
                const int dim = hit.Nodes();
                const bool seam = symmetry && feature < dim - 1 &&
                                  std::abs(symmetry->Distance(hit.Point().Approximate().value)) <= symmetry->tolerance;
                // The importer checked the complete link. Distinguish an open
                // fan at a seam vertex from a closed body tangent to the plane.
                bool open = seam && feature == dim - 2 && group.size() == 1;
                if (seam && dim == 3 && feature == 0)
                {
                    std::map<std::array<real, 3>, int> incident;
                    for (auto entry : group)
                    {
                        const auto &[facet, witness] = ties[entry];
                        const auto weights = witness.BarycentricWeights();
                        for (int j = 0; j < 3; ++j)
                            if (weights[j].lower != 1)
                            {
                                const tPoint xj = facets[facet].nodes.col(j);
                                ++incident[{xj.x(), xj.y(), xj.z()}];
                            }
                    }
                    int ends = 0;
                    for (const auto &[vertex, count] : incident)
                    {
                        const bool end = count == 1 && std::abs(symmetry->Distance(tPointConstMap(vertex.data()))) <= symmetry->tolerance;
                        DNDS_check_throw_info(end || count == 2, "incomplete immersed wall seam link");
                        ends += int(end);
                    }
                    DNDS_check_throw_info(!ends || ends == 2, "invalid immersed wall seam endpoints");
                    open = ends == 2;
                }
                DNDS_check_throw_info((feature == dim - 1 && group.size() == 1) ||
                                          (feature == dim - 2 && group.size() == 2) || (dim == 3 && feature == 0 && group.size() >= 3) || open,
                                      "incomplete incident wall star at facet " + std::to_string(facets[first].id.id));
                tPoint n = tPoint::Zero();
                for (auto entry : group)
                    n += facets[ties[entry].first].FeatureNormal(ties[entry].second, symmetry);
                if (open)
                    n -= n.dot(symmetry->inward) * symmetry->inward;
                const auto length = n.norm();
                DNDS_check_throw_info(length > 128 * std::numeric_limits<real>::epsilon(), "vanishing wall pseudonormal");
                n /= length;
                const auto point = hit.Point();
                // An immersed face sample may lie on either side of the
                // wall. Project it without asking for a material sign.
                if (query == Query::Projection)
                    return Projection{point, n, first, false};
                const tPoint delta = x.Approximate().value - point.Approximate().value;
                const real side = n.dot(delta);
                const bool contact = hit.WithinDistance(0);
                const real scale = std::max({range, x.Approximate().value.norm(), point.Approximate().value.norm()});
                DNDS_check_throw_info(contact || std::abs(side) > 128 * std::numeric_limits<real>::epsilon() * scale,
                                      "uncertain sign at immersed wall feature");
                const bool fluid = !contact && side > 0;
                DNDS_check_throw_info(!result || result->fluid == fluid, "inconsistent nearest-feature wall signs");
                if (!result || first == ties.front().first)
                    result.emplace(Projection{point, n, first, fluid});
            }
            return *result;
        }

        bool Clear(const Q::GeometryPoint &a, const Q::GeometryPoint &b, std::optional<size_t> startFacet = {}) const
        {
            bool clear = true;
            boxes->QueryBox(SegmentBox(a, b), [&](index i)
                            {
                if (!clear) return;
                const auto &geometry = facets[i].geometry;
                // a is an exact point of the emitting facet. The open
                // segment cannot touch that plane if b is off the plane.
                if (startFacet == size_t(i) && geometry.OrientedSide(b)) return;
                const auto hit = geometry.Segment(a,b);
                clear = hit == Hit::None || (startFacet && hit == Hit::Start); });
            return clear;
        }

        // A single transverse entry into the solid allows a terminal
        // extension. An exit, tangency or second sheet does not.
        struct TerminalContact
        {
            std::optional<index> patch, unresolvedFacet;
        };

        TerminalContact TerminalPatch(const Q::GeometryPoint &center, const Q::GeometryPoint &site) const
        {
            TerminalContact result;
            boxes->QueryBox(SegmentBox(center, site), [&](index i)
                            {
                if (result.unresolvedFacet) return;
                const auto &facet = facets[i];
                const auto contact = facet.geometry.Segment(center,site);
                if (contact == Hit::None) return;
                const index label = facet.id.boundaryLabel >= 0 ? facet.id.boundaryLabel : facet.id.sectionLabel;
                const bool end = contact == Hit::End;
                if ((end || contact == Hit::Interior) && (!result.patch || (end && *result.patch == label)) &&
                    facet.normal.dot(center.Approximate().value - site.Approximate().value) > 0)
                    result.patch = label;
                else
                    result.unresolvedFacet = facet.id.id; });
            return result;
        }

        static std::string Format(const Q::GeometryPoint &point)
        {
            const auto x = point.Approximate().value;
            return fmt::format("({:.17g},{:.17g},{:.17g})", x.x(), x.y(), x.z());
        }

        static WallIntercept Intercept(const std::shared_ptr<const Data> &data, size_t i,
                                       Q::GeometryPoint point, const tPoint &normal, real area)
        {
            const auto &id = data->facets[i].id;
            WallIntercept site{point.Approximate().value, normal, area};
            site.primitive = id.id;
            site.ownerRank = data->facets[i].ownerRank;
            site.patch = id.boundaryLabel >= 0 ? id.boundaryLabel : id.sectionLabel;
            site.visible = [data, i, point = std::move(point)](const tPoint &target)
            { return data->Clear(point, Q::GeometryPoint::FromCoordinates(target), i); };
            return site;
        }
    };

    namespace
    {
        static_assert(sizeof(real) == sizeof(index));
        index SupportBits(real value)
        {
            index out;
            std::memcpy(&out, &value, sizeof(out));
            return out;
        }
        real SupportReal(index value)
        {
            real out;
            std::memcpy(&out, &value, sizeof(out));
            return out;
        }
        struct SupportRecord
        {
            int peer = 0;
            std::array<index, 17> data{};
            static constexpr int width = 17;
            void Pack(SpanView<index> dst) const { std::copy(data.begin(), data.end(), dst.data()); }
            static SupportRecord Unpack(int peer, SpanView<const index> src)
            {
                SupportRecord r;
                r.peer = peer;
                std::copy_n(src.data(), width, r.data.begin());
                return r;
            }
        };
    }

    struct StationarySupportBatch::Lane : Setup::MeshMember
    {
        const Slot::value_type &input;
        std::shared_ptr<StationaryWallSupport::Data> data = std::make_shared<StationaryWallSupport::Data>();
        std::shared_ptr<StationaryWallSupport::SetupData> setup = std::make_shared<StationaryWallSupport::SetupData>();
        std::shared_ptr<std::vector<SolidCellKind>> certificateKinds = std::make_shared<std::vector<SolidCellKind>>();
        std::vector<std::optional<Q::PreparedSimplex>> owned;
        std::vector<real> bounds;
        std::vector<std::optional<Q::QueryBox>> envelopes;
        std::map<index, size_t> local;
        std::vector<SpatialBox> boxes;
        struct Packet
        {
            index row;
            int peer;
        };
        std::vector<Packet> pending;
        std::vector<SupportRecord> outgoing, received;
        size_t nextRow = 0, nextPeer = 0;
        uint64_t rounds = 0, peakReceived = 0, sentBytes = 0;
        explicit Lane(const Slot::value_type &v) : MeshMember(std::visit([](const auto &x)
                                                                         { return MPIInfo(x.space.Mesh().Topology().Context()->Communicator()); }, v)),
                                                   input(v) {}
        std::string Describe() const
        {
            return std::visit([](const auto &v)
                              { std::ostringstream o; o << v.space.Mesh().Topology().Generation() << '/' << v.body << '/' << v.zone << '/' << v.budget << '/' << v.boundary.Source().PhysicalDimension(); return o.str(); }, input);
        }
        /// The controller admits the ownership context before any facet
        /// work. MPI_Comm_compare is local but requires both group handles.
        void CheckMembership() const
        {
            std::visit([](const auto &v)
                       { v.boundary.Source().ValidateDistributedFor(*v.space.Mesh().Topology().Context()); }, input);
        }
        template <int dim>
        DNDS_LOCAL_OPERATOR void PrepareFacets(const Input<dim> &v)
        {
            const auto &space = v.space;
            const auto &mesh = space.Mesh();
            const auto &tree = mesh.Topology();
            const auto &source = v.boundary.Source();
            const auto &certified = v.certified;
            const auto body = v.body;
            const auto zone = v.zone;
            data->owner = tree.Rank();
            data->zone = zone;
            data->symmetry = source.Symmetry();
            DNDS_check_throw_info(v.budget > 0 && v.budget <= size_t(INT64_MAX), "invalid wall support budget");
            certified.ValidateFor(space);
            DNDS_check_throw_info(source.PhysicalDimension() == dim && source.Bodies().size() == 1 &&
                                      source.Bodies().front().id == body && source.Bodies().front().components == 1 &&
                                      source.Bodies().front().orientation != 0 && zone > 0,
                                  "expected one closed stationary wall");
            owned.resize(source.Size());
            OMP::ForSetupRows(0, source.Size(), [&](index i)
                              {
                if (source.Primitive(i).bodyId == body)
                {
                    const auto face = source.PredicateGeometry(i);
                    // The root is convex and these facets are planar P1
                    // simplices. Checking the owned vertices is sufficient
                    // even for a long, concave body near one side of the root.
                    for (int node=0;node<dim;++node)
                    {
                        Point<dim> point;
                        std::copy_n(face.Coordinates().col(node).data(),dim,point.begin());
                        const auto q = mesh.Root().Normalized(point);
                        for (int axis = 0; axis < dim; ++axis)
                        {
                            const bool seam = data->symmetry && std::abs(data->symmetry->Distance(face.Coordinates().col(node))) <= data->symmetry->tolerance;
                            DNDS_check_throw_info((q[axis] > 0 || (seam && data->symmetry->side == 2 * axis)) &&
                                                  (q[axis] < 1 || (seam && data->symmetry->side == 2 * axis + 1)),
                                                  "stationary immersed surface touches or leaves an undeclared Cartesian root boundary");
                        }
                    }
                    owned[i] = Q::PreparedSimplex::Prepare(Q::P1GeometryView(face.Type(), face.Coordinates().data(), dim));
                } });
            data->counters.ownedFacets = std::count_if(owned.begin(), owned.end(), [](const auto &facet)
                                                       { return facet.has_value(); });
            const auto error = source.Bodies().front().maximumRepresentationError;
            data->maximumRepresentationError = error;
        }

        template <int dim>
        DNDS_LOCAL_OPERATOR void Initialize(const Input<dim> &v)
        {
            PrepareFacets(v);
            const auto &mesh = v.space.Mesh();
            const auto &certified = v.certified;
            const auto error = data->maximumRepresentationError;
            const RootQueryGeometry<dim> root(mesh.Root(), mesh.Topology().Topology().Height());
            DNDS_check_throw_info(root.HasExactLattice() && !mesh.Periodic().Mask(), "stationary refinement envelopes require an exact nonperiodic tree");
            const auto read = mesh.AcquireRead();
            const auto grid = read.HostView();
            const auto mr = certified.AcquireRead();
            const auto masks = mr.HostView();
            std::optional<Q::QueryBox> merged;
            for (index row = 0; row < grid.localCells; ++row)
            {
                if (masks.Record(row).kind != SolidCellKind::ForcingBand)
                    continue;
                const auto key = grid.CellKey(row);
                const real width = std::ldexp(mesh.Root().side, -int(key.level));
                const auto padded = root.CellBounds(key).Expanded(Q::NonnegativeSumUpper(7 * width, error));
                if (merged)
                {
                    merged->lower = merged->lower.cwiseMin(padded.lower);
                    merged->upper = merged->upper.cwiseMax(padded.upper);
                }
                else
                    merged = padded;
            }
            bounds.resize(size_t(mpi.size) * 7);
            if (merged)
            {
                const size_t offset = 7 * size_t(mpi.rank);
                bounds[offset] = 1;
                std::copy_n(merged->lower.data(), 3, bounds.begin() + offset + 1);
                std::copy_n(merged->upper.data(), 3, bounds.begin() + offset + 4);
            }
        }
        DNDS_LOCAL_OPERATOR void Initialize()
        {
            std::visit([&](const auto &v)
                       { Initialize(v); }, input);
        }
        DNDS_LOCAL_OPERATOR void AcceptBounds()
        {
            envelopes.resize(size_t(mpi.size));
            for (size_t r = 0; r < envelopes.size(); ++r)
                if (bounds[7 * r])
                    envelopes[r] = Q::QueryBox{tPointConstMap(bounds.data() + 7 * r + 1), tPointConstMap(bounds.data() + 7 * r + 4)};
        }
        size_t Capacity() const
        {
            return std::visit([](const auto &v)
                              { return v.budget; }, input);
        }
        template <int dim>
        DNDS_LOCAL_OPERATOR std::optional<Packet> NextImpl(const Input<dim> &)
        {
            while (nextRow < owned.size())
            {
                if (owned[nextRow])
                    while (nextPeer < envelopes.size())
                    {
                        const auto peer = nextPeer++;
                        if (envelopes[peer] && RootQueryGeometry<dim>::Intersects(owned[nextRow]->Bounds(), *envelopes[peer]))
                            return Packet{index(nextRow), int(peer)};
                    }
                ++nextRow;
                nextPeer = 0;
            }
            return {};
        }
        DNDS_LOCAL_OPERATOR std::optional<Packet> Next()
        {
            return std::visit([&](const auto &v)
                              { return NextImpl(v); }, input);
        }
        DNDS_LOCAL_OPERATOR void Pack(Setup::MeshCredits<Lane> &credits)
        {
            rounds += credits.Active(*this);
            credits.Pack(*this, [&](const Packet &p)
                         { std::visit([&](const auto &v)
                                      {
                const auto &source=v.boundary.Source(); const auto id=source.Primitive(p.row);
                SupportRecord r; r.peer=p.peer;
                r.data={id.id,id.sourceElement,id.sectionLabel,id.boundaryLabel,id.bodyId,index(id.sourceType),id.piece,SupportBits(source.RepresentationError(p.row))};
                const auto geometry = source.Geometry(p.row);
                const auto xyz = geometry.Coordinates();
                for (int j=0;j<xyz.size();++j) r.data[size_t(j)+8]=SupportBits(xyz.data()[j]);
                outgoing.push_back(r); if(p.peer!=mpi.rank) sentBytes += uint64_t((SupportRecord::width + 1) * sizeof(index)); }, input); });
        }
        /// Preserve the physical facet for integration and a snapped
        /// copy for the logical symmetry plane. The unique centroid owner
        /// is independent of the number of ranks retaining the facet.
        template <int dim, class Record, class Coordinates>
        DNDS_LOCAL_OPERATOR void Retain(const Input<dim> &v, const Record &record, const Coordinates &xyz, real uncertainty)
        {
            const auto &mesh = v.space.Mesh();
            const auto &tree = mesh.Topology();
            const auto &description = v.boundary.Source().Bodies().front();
            const auto [it, added] = local.try_emplace(record[0], data->facets.size());
            const auto slot = it->second;
            if (!added)
                return;
            {
                BoundaryPrimitive id{record[0], record[1], record[2], record[3], record[4], Elem::ElemType(record[5]), record[6]};
                const Q::P1GeometryView face(dim == 2 ? Elem::Line2 : Elem::Tri3, xyz.data(), dim);
                tSmallCoords logical = face.Coordinates();
                if (data->symmetry)
                    for (int j = 0; j < dim; ++j)
                        logical.col(j) = data->symmetry->Snap(logical.col(j));
                data->facets.emplace_back(id, uncertainty, face, description.orientation, logical);
                const auto bounds = data->facets.back().geometry.Bounds();
                boxes.push_back({bounds.lower.cwiseMin(face.Bounds().lower), bounds.upper.cwiseMax(face.Bounds().upper)});
            }
            // The half-open containing leaf owns this physical integral.
            // This matches the point placement in the force sampler.
            const tPoint x = data->facets[slot].nodes.rowwise().mean();
            Point<dim> p;
            std::copy_n(x.data(), dim, p.begin());
            auto q = mesh.Root().Normalized(p);
            if (data->symmetry && std::abs(data->symmetry->Distance(x)) <= data->symmetry->tolerance)
            {
                const int side = data->symmetry->side;
                auto &coord = q[side / 2];
                coord = side % 2 ? std::min(coord, std::nextafter(real(1), real(0))) : std::max(coord, real(0));
            }
            std::array<uint32_t, dim> location{};
            for (int axis = 0; axis < dim; ++axis)
            {
                DNDS_check_throw_info(q[axis] >= 0 && q[axis] < 1, "wall quadrature outside root");
                location[axis] = uint32_t(q[axis] * tree.Topology().LatticeSize());
            }
            data->facets[slot].ownerRank = tree.Directory().Owner(tree.Codec().Encode(location));
            if (data->facets[slot].ownerRank == tree.Rank())
                data->quadrature.push_back(slot);
        }

        template <int dim>
        DNDS_LOCAL_OPERATOR void ConsumeImpl(const Input<dim> &v)
        {
            DNDS_check_throw_info(received.size() <= v.budget, "wall facet receiver credit bound failed");
            peakReceived = std::max(peakReceived, uint64_t(received.size()));
            for (const auto &r : received)
            {
                const auto &record = r.data;
                std::array<real, 3 * dim> xyz;
                for (int j = 0; j < 3 * dim; ++j)
                    xyz[size_t(j)] = SupportReal(record[size_t(j) + 8]);
                const real uncertainty = SupportReal(record[7]);
                Retain(v, record, xyz, uncertainty);
            }
            received.clear();
        }
        DNDS_LOCAL_OPERATOR void Consume()
        {
            std::visit([&](const auto &v)
                       { ConsumeImpl(v); }, input);
        }
        template <int dim>
        DNDS_LOCAL_OPERATOR void FinishImpl(const Input<dim> &v)
        {
            const auto &space = v.space;
            const auto &mesh = space.Mesh();
            const auto &tree = mesh.Topology();
            const auto &certified = v.certified;
            const auto body = v.body;
            const auto zone = v.zone;
            const auto error = data->maximumRepresentationError;
            const RootQueryGeometry<dim> root(mesh.Root(), tree.Topology().Height());
            data->counters.retainedFacets = data->facets.size();
            data->counters.rounds = rounds;
            data->counters.peakReceived = peakReceived;
            data->counters.sentBytes = sentBytes;
            data->boxes.emplace(boxes, BoundingBoxBackend::Native);
            const auto lease = certified.AcquireRead();
            const auto rows = lease.HostView();
            setup->centers.resize(tree.OwnedCount());
            certificateKinds->resize(tree.OwnedCount());
            OMP::ForSetupRows(0, tree.OwnedCount(), [&](index i)
                              {
                auto record = rows.Record(i);
                (*certificateKinds)[size_t(i)] = record.kind;
                if (record.kind == SolidCellKind::ForcingBand)
                {
                    const auto key = tree.OwnedNode(i);
                    const real h = std::ldexp(mesh.Root().side, -int(key.level));
                    const real radius = Q::NonnegativeSumUpper(2*h, error);
                    const auto side = data->Closest(root.ExactSample(key, 1u << dim), radius, StationaryWallSupport::Data::Query::CenterSign);
                    record = side.fluid ? SolidCellRecord{} : SolidCellRecord{body, zone, SolidCellKind::Hole};
                }
                setup->centers[i] = record; });
            data->counters.bandCenters = std::count(certificateKinds->begin(), certificateKinds->end(), SolidCellKind::ForcingBand);
            setup->certificate = certified;
        }
        DNDS_LOCAL_OPERATOR void Finish()
        {
            std::visit([&](const auto &v)
                       { FinishImpl(v); }, input);
        }
    };

    template <int dim>
    StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<dim> &space,
                                                         CartesianSolidMask<dim> certified,
                                                         const PreparedBoundaryQueries &boundary,
                                                         index body, int zone, size_t budget)
    {
        return Prepare(space, std::move(certified), boundary, body, zone, budget, Purpose::Solver);
    }

    template <int dim>
    StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<dim> &space,
                                                         CartesianSolidMask<dim> certified,
                                                         const PreparedBoundaryQueries &boundary,
                                                         index body, int zone, size_t budget, Purpose purpose)
    {
        const auto &mesh = space.Mesh();
        const auto &tree = mesh.Topology();
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 1>{uint64_t(purpose)});
        StationarySupportBatch::Slot slot{StationarySupportBatch::Input<dim>{space, certified, boundary, body, zone, budget}};
        if (purpose == Purpose::FaceRefinement)
        {
            auto result = StationarySupportBatch::Build(context, {slot});
            return std::move(result.front().value());
        }

        // The solver also needs geometry near clear boxes for projection
        // and donor visibility. Keep its distributed tree pruning and share
        // the local admission, ownership and classification with repair.
        const auto &in = std::get<StationarySupportBatch::Input<dim>>(*slot);
        StationarySupportBatch::Lane lane(*slot);
        context->LocalStage([&]
                            { lane.CheckMembership();
                              lane.PrepareFacets(in); });
        const auto &source = boundary.Source();
        const auto stats = WallDetail::VisitBoundaryTreeContacts(
            tree, mesh.Root(), source, lane.owned, false, budget, size_t(tree.OwnedCount()), false,
            [&](index, real)
            { return std::optional<real>(lane.data->maximumRepresentationError); },
            [&](const auto &record, const auto &xyz, real error)
            { lane.Retain(in, record, xyz, error); }, 7);
        const auto count = MPI::AllreduceValue<MPI::Reduction::Sum>(index(lane.data->quadrature.size()), context->Communicator());
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(count == source.Bodies().front().primitives, "missing or duplicate physical wall quadrature ownership");
            lane.rounds = stats.rounds;
            lane.peakReceived = stats.peakReceived;
            lane.sentBytes = stats.facets.sentBytes;
            lane.FinishImpl(in); });
        return StationaryWallSupport(std::move(lane.data), std::move(lane.setup), std::move(lane.certificateKinds));
    }

    std::vector<std::optional<StationaryWallSupport>> StationarySupportBatch::Build(const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<Slot> &slots)
    {
        DNDS_check_throw_info(control, "stationary support batch requires control context");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Lane> batch(mpi, control, slots);
        MPI::LocalStage(mpi, [&]
                        { for (Lane &lane : batch.members)
                          {
                              lane.CheckMembership();
                              lane.Initialize();
                          } });
        Setup::GatherRound gathers(mpi, batch.members.size(), 1);
        for (Lane &lane : batch.members)
            gathers.PostFixed(lane.mpi, lane.bounds, 7, MPI_DOUBLE);
        gathers.Wait();
        MPI::LocalStage(mpi, [&]
                        { for (Lane &lane : batch.members) lane.AcceptBounds(); });
        for (uint64_t round = 0;; ++round)
        {
            Setup::MeshCredits<Lane> credits;
            if (!credits.Prepare(batch, round))
                break;
            MPI::LocalStage(mpi, [&]
                            { for (Lane &lane : batch.members) lane.Pack(credits); });
            auto exchange = Setup::MeshRecords<Lane, SupportRecord>::Submit(batch);
            exchange.Wait();
            MPI::LocalStage(mpi, [&]
                            {
                for (Lane &lane : batch.members) lane.Consume();
                Setup::MeshCredits<Lane>::ReleaseRecords(batch); });
        }
        Setup::MeshCounts<1> counts(batch, [](const Lane &lane)
                                    { return std::array<index, 1>{index(lane.data->quadrature.size())}; });
        MPI::LocalStage(mpi, [&]
                        { for (Lane &lane : batch.members) {
            const auto total=counts.Prefix(lane).second[0];
            const auto expected=std::visit([](const auto &v) { return v.boundary.Source().Bodies().front().primitives; },lane.input);
            DNDS_check_throw_info(total==expected,"missing or duplicate physical wall quadrature ownership");
            lane.Finish();
        } });
        std::vector<std::optional<StationaryWallSupport>> result;
        MPI::LocalStage(mpi, [&]
                        {
            result.resize(slots.size());
            for (Lane &lane : batch.members)
                result[lane.slot]=StationaryWallSupport(lane.data,lane.setup,lane.certificateKinds); });
        return result;
    }

    template <int dim, class OnFailure>
    void StationaryWallSupport::CheckFaces(const CartesianCellSpace<dim> &space,
                                           const CartesianSolidMask<dim> &numerical, int fluxOrder, int reconstructionOrder,
                                           bool requireInteriorFaceVisibility,
                                           OnFailure onFailure) const
    {
        const auto &tree = space.Mesh().Topology();
        DNDS_check_throw_info(_setup, "stationary face validation requires the setup certificates");
        const auto &certificate = std::get<CartesianSolidMask<dim>>(_setup->certificate);
        certificate.ValidateFor(space);
        const auto certificateRead = certificate.AcquireRead();
        const auto certified = certificateRead.HostView();
        numerical.ValidateFor(space);
        const auto read = space.Mesh().AcquireRead();
        const auto grid = read.HostView();
        const auto mask = numerical.AcquireRead();
        const auto active = mask.HostView();
        const RootQueryGeometry<dim> root(space.Mesh().Root(), tree.Topology().Height());
        std::vector<Point<dim - 1>> samples;
        if (requireInteriorFaceVisibility)
        {
            samples.emplace_back();
            for (int order : {fluxOrder, reconstructionOrder})
            {
                const Elem::Quadrature rule(Elem::Element{dim == 2 ? Elem::Line2 : Elem::Quad4}, order);
                for (int q = 0; q < rule.GetNumPoints(); ++q)
                {
                    const auto reference = std::get<0>(rule.GetQuadraturePointInfo(q));
                    Point<dim - 1> x;
                    std::copy_n(reference.data(), dim - 1, x.begin());
                    samples.push_back(x);
                }
            }
            SortUnique(samples);
        }
        OMP::ForSetupRows(0, tree.OwnedCount(), [&](index row)
                          {
                if (!active.IsActive(row)) return;
                std::optional<Q::GeometryPoint> center;
                for (const auto face : grid.CellFaces(row))
                {
                    const auto other = grid.OtherCell(row, face);
                    if (other < 0 || !active.IsActive(other) || grid.IsPeriodicFace(face)) continue;
                    if (other < row) continue;
                    // For aligned dyadic boxes the common face and both
                    // center paths stay in their union, also across a 2:1
                    // split. Reuse the whole-box certificates, never the
                    // numerical center decisions, to skip clear pairs.
                    if (root.HasExactLattice() && certified.Record(row).kind == SolidCellKind::Fluid &&
                        certified.Record(other).kind == SolidCellKind::Fluid) continue;
                    if (!center) center.emplace(root.ExactSample(tree.OwnedNode(row), 1u << dim));
                    const auto neighborKey = grid.CellKey(other);
                    const auto neighbor = root.ExactSample(neighborKey, 1u << dim);
                    if (!_data->Clear(*center, neighbor))
                    {
                        onFailure(row, other, neighborKey.level, "immersed wall separates active centers at owned leaf " +
                                  std::to_string(row) + " from " + Data::Format(*center) + " to " + Data::Format(neighbor));
                        continue;
                    }
                    for (const auto &reference : samples)
                    {
                        const auto x = grid.FacePoint(face,reference);
                        tPoint point = tPoint::Zero();
                        std::copy_n(x.begin(), dim, point.data());
                        const auto site = Q::GeometryPoint::FromCoordinates(point);
                        const auto checkPath = [&](const Q::GeometryPoint &from)
                        {
                            const auto hit = _data->TerminalPatch(from, site);
                            if (hit.unresolvedFacet)
                                onFailure(row, other, neighborKey.level, "unresolved interior face path at wall facet " +
                                          std::to_string(*hit.unresolvedFacet) + " from " + Data::Format(from) + " to " + Data::Format(site));
                            return hit;
                        };
                        const auto left = checkPath(*center);
                        if (left.unresolvedFacet) break;
                        const auto right = checkPath(neighbor);
                        if (right.unresolvedFacet) break;
                        if (left.patch != right.patch)
                        {
                            onFailure(row, other, neighborKey.level, "conflicting wall patches on an interior flux path at leaf " +
                                      std::to_string(row) + " at " + Data::Format(site));
                            break;
                        }
                    }
                } });
    }

    template <int dim>
    void StationaryWallSupport::ValidateFaces(const CartesianCellSpace<dim> &space,
                                              const CartesianSolidMask<dim> &numerical, int fluxOrder, int reconstructionOrder,
                                              bool requireInteriorFaceVisibility) const
    {
        space.Mesh().Topology().Context()->LocalStage([&]
                                                      { CheckFaces(space, numerical, fluxOrder, reconstructionOrder, requireInteriorFaceVisibility, [](index, index, unsigned, const std::string &failure)
                                                                   { DNDS_check_throw_info(false, failure + ", refine wall support"); }); });
    }

    template <int dim>
    StationaryWallRefinement StationaryWallSupport::MarkFacesForRefinement(const CartesianCellSpace<dim> &space,
                                                                           const CartesianSolidMask<dim> &numerical,
                                                                           unsigned maximumLevel, int fluxOrder, int reconstructionOrder,
                                                                           bool requireInteriorFaceVisibility) const
    {
        StationaryWallRefinement result;
        space.Mesh().Topology().Context()->LocalStage([&]
                                                      { result = MarkFacesForRefinementLocal(space, numerical, maximumLevel, fluxOrder, reconstructionOrder, requireInteriorFaceVisibility); });
        return result;
    }

    template <int dim>
    StationaryWallRefinement StationaryWallSupport::MarkFacesForRefinementLocal(const CartesianCellSpace<dim> &space,
                                                                                const CartesianSolidMask<dim> &numerical,
                                                                                unsigned maximumLevel, int fluxOrder, int reconstructionOrder,
                                                                                bool requireInteriorFaceVisibility) const
    {
        const auto &tree = space.Mesh().Topology();
        StationaryWallRefinement result;
        std::mutex failureMutex;
        index firstFailure = tree.OwnedCount();
        DNDS_check_throw_info(maximumLevel <= tree.Topology().Height(), "wall refinement exceeds tree depth");
        result.owned.resize(size_t(tree.OwnedCount()));
        CheckFaces(space, numerical, fluxOrder, reconstructionOrder, requireInteriorFaceVisibility, [&](index row, index other, unsigned otherLevel, const std::string &failure)
                   {
            const auto level = tree.OwnedNode(row).level;
            std::lock_guard<std::mutex> lock(failureMutex);
            if (level < maximumLevel) result.owned[size_t(row)] = 1;
            if (other < tree.OwnedCount() && otherLevel < maximumLevel) result.owned[size_t(other)] = 1;
            ++result.failedFaces;
            if (level >= maximumLevel && otherLevel >= maximumLevel) ++result.atMaximumLevel;
            if (row < firstFailure)
            {
                firstFailure = row;
                result.firstFailure = failure;
            } });
        return result;
    }

    RegionBoxRelation StationaryWallSupport::CertifyRefinedBox(const Q::QueryBox &box, const Q::GeometryPoint &center,
                                                               real parentSide) const
    {
        const auto error = _data->maximumRepresentationError;
        const auto expanded = box.Expanded(error);
        bool touches = false;
        _data->boxes->QueryBox({expanded.lower, expanded.upper}, [&](index i)
                               {
            if (touches) return;
            const auto &facet = _data->facets[i];
            const int dim = facet.nodes.cols();
            const auto geometry = Q::PreparedSimplex::Prepare(Q::P1GeometryView(
                dim == 2 ? Elem::Line2 : Elem::Tri3, facet.nodes.data(), dim));
            touches = geometry.HasBoxContact(expanded); });
        if (touches)
            return RegionBoxRelation::Uncertain;
        // A clear child can be farther from the wall than twice its own
        // width. The parent's contact certificate bounds the required range.
        const auto nearest = _data->Closest(center, Q::NonnegativeSumUpper(2 * parentSide, error), Data::Query::CenterSign);
        return nearest.fluid ? RegionBoxRelation::Outside : RegionBoxRelation::Inside;
    }

    WallIntercept StationaryWallSupport::Project(const tPoint &x, real range, const tPoint &owner) const
    {
        const auto hit = _data->Closest(Q::GeometryPoint::FromCoordinates(x), range, Data::Query::Projection);
        const auto visibleFromOwner = [&](const WallIntercept &sample)
        { return sample.normal.dot(owner - sample.point) > 0 && sample.visible(owner); };
        const auto face = Data::Intercept(_data, hit.facet, hit.point, hit.normal, 0);
        if (visibleFromOwner(face))
            return face;

        // A grazing face can be closer to the wall across a ridge from its
        // owner. Try the owner's foot, retaining the bound from the face.
        const auto ownerHit = _data->Closest(Q::GeometryPoint::FromCoordinates(owner), range, Data::Query::Projection);
        auto fallback = Data::Intercept(_data, ownerHit.facet, ownerHit.point, ownerHit.normal, 0);
        DNDS_check_throw_info((fallback.point - x).norm() <= range && visibleFromOwner(fallback),
                              "occluded projection from fluid owner to wall primitive " + std::to_string(face.primitive) +
                                  "; owner-center projection is occluded or outside the wall sample range");
        return fallback;
    }

    bool StationaryWallSupport::IsFluid(const tPoint &point, real range) const
    {
        DNDS_check_throw_info(std::isfinite(range) && range > 0, "stationary wall side query needs a positive finite range");
        return _data->Closest(Q::GeometryPoint::FromCoordinates(point), range, Data::Query::CenterSign).fluid;
    }

    bool StationaryWallSupport::ClearLocalSegment(const tPoint &start, const tPoint &end, index emittingPrimitive) const
    {
        DNDS_check_throw_info(start.allFinite() && end.allFinite(), "nonfinite immersed visibility segment");
        std::optional<std::pair<Q::GeometryPoint, Q::GeometryPoint>> exact;
        bool clear = true;
        _data->boxes->QueryBox({start.cwiseMin(end), start.cwiseMax(end)}, [&](index i)
                               {
            const auto &facet=_data->facets[i];
            if (clear && facet.id.id!=emittingPrimitive)
            {
                if (!exact)
                    exact.emplace(Q::GeometryPoint::FromCoordinates(start), Q::GeometryPoint::FromCoordinates(end));
                clear = facet.geometry.Segment(exact->first, exact->second) == Hit::None;
            } });
        return clear;
    }

    void StationaryWallSupport::Overlaps(const WallFootprint &part, const WallIntercept &reference,
                                         const tPoint &owner, real h, std::vector<WallOverlap> &out) const
    {
        // At most two cell widths of normal extension plus a subface radius.
        // The complete query and the owner segment lie inside the retained halo.
        const real radius = part.span[0] + part.span[1];
        const real reach = std::min(2 * h, (part.center - reference.point).norm() + radius);
        const tPoint pad = tPoint::Constant(reach + radius);
        _data->boxes->QueryBox({part.center - pad, part.center + pad}, [&](index i)
                               {
            const auto &f = _data->facets[i];
            const auto label = f.id.boundaryLabel >= 0 ? f.id.boundaryLabel : f.id.sectionLabel;
            if (label != reference.patch || f.physicalNormal.dot(reference.normal) <= 0)
                return;
            const auto &n = f.physicalNormal;
            if (n.dot(owner - f.nodes.col(0)) <= 0 || std::abs(n.dot(part.center - f.nodes.col(0))) > 2 * h)
                return;
            std::array<tPoint, 3> vertices;
            for (int j = 0; j < part.dimension; ++j)
                vertices[j] = f.nodes.col(j);
            tPoint witness;
            const real area = part.Overlap({vertices.data(), part.dimension}, n, witness);
            if (area > 0 && (part.center - witness).norm() <= reach + radius &&
                (reference.primitive == f.id.id || ClearLocalSegment(witness, owner, f.id.id)))
                out.push_back({f.id.id, f.ownerRank, area}); });
    }

    std::vector<WallIntercept> StationaryWallSupport::Quadrature() const
    {
        std::vector<WallIntercept> rule(_data->quadrature.size());
        OMP::ForSetupRows(0, index(rule.size()), [&](index row)
                          {
            const auto i = _data->quadrature[size_t(row)];
            const auto &f = _data->facets[i];
            const auto center = Q::P1GeometryView(f.geometry.Type(), f.nodes.data(), f.nodes.cols()).NodeAverage();
            auto site = Data::Intercept(_data, i, center, f.physicalNormal, f.area);
            site.site = f.id.id;
            site.ownerRow = row;
            site.ownerRank = _data->owner;
            rule[size_t(row)] = std::move(site); });
        return rule;
    }
    std::vector<PhysicalWallCell> StationaryWallSupport::OutputCells() const
    {
        std::vector<PhysicalWallCell> result;
        result.reserve(_data->quadrature.size());
        for (auto i : _data->quadrature)
        {
            const auto &f = _data->facets[i];
            result.push_back(PhysicalWallCell::Imported(f.id, _data->zone, f.nodes, {}));
        }
        return result;
    }
    const StationaryWallCounters &StationaryWallSupport::Counters() const { return _data->counters; }
    bool StationaryWallSupport::IsAmbiguousLeaf(index ownedLeaf) const
    {
        return CertificateKind(ownedLeaf) == SolidCellKind::ForcingBand;
    }
    SolidCellKind StationaryWallSupport::CertificateKind(index ownedLeaf) const
    {
        DNDS_check_throw_info(_certificateKinds && ownedLeaf >= 0 && size_t(ownedLeaf) < _certificateKinds->size(),
                              "stationary wall certificate kind not available for leaf");
        return (*_certificateKinds)[size_t(ownedLeaf)];
    }

    const std::vector<SolidCellRecord> &StationaryWallSupport::Centers() const
    {
        DNDS_check_throw_info(_setup, "stationary center records are available during setup only");
        return _setup->centers;
    }

    template StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<2> &, CartesianSolidMask<2>, const PreparedBoundaryQueries &, index, int, size_t);
    template StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<3> &, CartesianSolidMask<3>, const PreparedBoundaryQueries &, index, int, size_t);
    template StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<2> &, CartesianSolidMask<2>, const PreparedBoundaryQueries &, index, int, size_t, Purpose);
    template StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<3> &, CartesianSolidMask<3>, const PreparedBoundaryQueries &, index, int, size_t, Purpose);
    template StationaryWallRefinement StationaryWallSupport::MarkFacesForRefinementLocal(const CartesianCellSpace<2> &, const CartesianSolidMask<2> &, unsigned, int, int, bool) const;
    template StationaryWallRefinement StationaryWallSupport::MarkFacesForRefinementLocal(const CartesianCellSpace<3> &, const CartesianSolidMask<3> &, unsigned, int, int, bool) const;
    template void StationaryWallSupport::ValidateFaces(const CartesianCellSpace<2> &, const CartesianSolidMask<2> &, int, int, bool) const;
    template void StationaryWallSupport::ValidateFaces(const CartesianCellSpace<3> &, const CartesianSolidMask<3> &, int, int, bool) const;
    template StationaryWallRefinement StationaryWallSupport::MarkFacesForRefinement(const CartesianCellSpace<2> &, const CartesianSolidMask<2> &, unsigned, int, int, bool) const;
    template StationaryWallRefinement StationaryWallSupport::MarkFacesForRefinement(const CartesianCellSpace<3> &, const CartesianSolidMask<3> &, unsigned, int, int, bool) const;
}
