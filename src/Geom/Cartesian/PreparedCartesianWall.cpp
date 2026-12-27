#include "PreparedCartesianWall.hpp"
#include "WallContactBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <sstream>
#include "DNDS/Core/OMP.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <tuple>

namespace DNDS::Geom::Cartesian
{
    namespace Q = ElementsGeometry;
    namespace R = Runtime;
    namespace
    {
        using BoxKey = std::array<uint64_t, 6>;
        BoxKey Key(const Q::QueryBox &box)
        {
            box.Validate();
            return SolidDetail::BoxControl(box);
        }
        using PreparedFaceKey = std::tuple<index, BoxKey, std::string>;
        PreparedFaceKey Key(index body, const Q::QueryBox &box, const Q::GeometryPoint &center)
        {
            return {body, Key(box), center.CanonicalEncoding()};
        }
    }

    template <int dim>
    struct PreparedCartesianWall<dim>::Data
    {
        CartesianCellSpace<dim> space;
        PreparedBoundaryQueries boundary;
        std::vector<WallBodyZones> zones;
        CartesianWallSettings settings;
        CartesianWallCounters counters;
        std::vector<CartesianWallBodySummary> summaries;
        std::map<BoxKey, index> queries;
        std::map<PreparedFaceKey, int32_t> faces;
        R::Array<index> inside;
        R::Array<CartesianWallContact> contacts;
        std::unique_ptr<typename R::Array<index>::ReadLease> insideRead;
        std::unique_ptr<typename R::Array<CartesianWallContact>::ReadLease> contactRead;

        Data(CartesianCellSpace<dim> cells, PreparedBoundaryQueries source, std::vector<WallBodyZones> labels,
             CartesianWallSettings options)
            : space(std::move(cells)), boundary(std::move(source)), zones(std::move(labels)), settings(options) {}
        void Validate() const
        {
            space.ValidateFor(space.Mesh());
            boundary.ValidateFor(boundary.Source());
        }
        RegionBoxRelation Classify(index body, const Q::QueryBox &box) const
        {
            const auto found = queries.find(Key(box));
            DNDS_check_throw_info(found != queries.end(), "Cartesian wall classifier has no prepared support for this box/probe");
            for (const auto &contact : contactRead->View()[found->second])
                if (contact.body == body)
                    return RegionBoxRelation::Uncertain;
            for (const auto insideBody : insideRead->View()[found->second])
                if (insideBody == body)
                    return RegionBoxRelation::Inside;
            return RegionBoxRelation::Outside;
        }
    };

    /// Candidate work owns all query results until the entire control
    /// group accepts the summaries. No classifier can escape a failed round.
    template <int dim>
    struct CartesianWallBatch::Work
    {
        using Wall = PreparedCartesianWall<dim>;
        using Data = typename Wall::Data;
        const CartesianTreeMesh<dim> &mesh;
        const DyadicTree::DistributedDyadicTree<dim> &tree;
        const BoundaryGeometry &source;
        const std::vector<tPoint> &fluidProbes;
        RootQueryGeometry<dim> geometry;
        size_t owned;
        std::shared_ptr<Data> data;
        std::vector<Q::QueryBox> boxes;
        std::vector<std::vector<CartesianWallContact>> contacts;
        std::vector<std::vector<index>> inside;
        std::vector<std::optional<Q::PreparedSimplex>> facets;
        WallDetail::ContactCounters routed;
        std::vector<BoundaryPointQuery> queries;
        std::vector<BoundaryPointRelation> relations;
        std::vector<BoundaryNearestQuery> faceQueries;
        std::vector<PreparedFaceKey> faceKeys;
        std::vector<std::optional<BoundaryNearestWitness>> faceWitnesses;
        std::vector<size_t> representatives, singleBodyLabels;
        std::vector<uint64_t> totals;

        explicit Work(Input<dim> &input)
            : mesh(input.space.Mesh()), tree(mesh.Topology()), source(input.boundary.Source()), fluidProbes(input.probes),
              geometry(mesh.Root(), tree.Topology().Height()), owned(size_t(tree.OwnedCount()))
        {
            source.ValidateDistributedFor(*tree.Context());
            auto &space = input.space;
            auto &zones = input.zones;
            const auto &settings = input.settings;
            space.ValidateFor(mesh);
            DNDS_check_throw_info(source.PhysicalDimension() == dim && mesh.GetDevice() == R::Device::Host(),
                                  "Cartesian wall requires matching host geometry dimension");
            DNDS_check_throw_info(settings.maximumFacetsPerRound > 0 && settings.maximumFacetsPerRound <= size_t(INT64_MAX),
                                  "invalid Cartesian wall facet budget");
            std::sort(zones.begin(), zones.end(), [](const auto &a, const auto &b)
                      { return a.body < b.body; });
            DNDS_check_throw_info(zones.size() == source.Bodies().size(), "Cartesian wall needs zones for every selected body");
            for (size_t body = 0; body < zones.size(); ++body)
            {
                auto &labels = zones[body];
                DNDS_check_throw_info(labels.body == source.Bodies()[body].id && labels.defaultZone > 0,
                                      "Cartesian wall body/default-zone mismatch");
                std::sort(labels.patches.begin(), labels.patches.end());
                for (size_t patch = 0; patch < labels.patches.size(); ++patch)
                {
                    DNDS_check_throw_info(labels.patches[patch].first >= 0 && labels.patches[patch].second > 0 &&
                                              (patch == 0 || labels.patches[patch - 1].first != labels.patches[patch].first),
                                          "invalid Cartesian wall patch-zone map");
                    const auto id = labels.patches[patch].first;
                    DNDS_check_throw_info(id < index(source.Labels().size()) &&
                                              (source.Labels()[size_t(id)].kind == BoundaryLabelKind::Section ||
                                               source.Labels()[size_t(id)].kind == BoundaryLabelKind::BoundaryCondition),
                                          "wall patch mapping must identify a BC or section");
                }
            }
            for (const auto &probe : fluidProbes)
            {
                Q::QueryBox{probe, probe}.Validate();
                if constexpr (dim == 2)
                    DNDS_check_throw_info(probe[2] == 0, "2D Cartesian wall probe must stay in XY");
            }
            DNDS_check_throw_info(zones.size() <= size_t(INT_MAX) / 2, "too many selected Cartesian walls");
            totals.resize(2 * zones.size());
            data = std::make_shared<Data>(space, input.boundary, std::move(zones), settings);
        }

        std::string Describe() const
        {
            std::ostringstream out;
            auto word = [&](uint64_t v)
            { out << v << ','; };
            word(dim);
            word(tree.Generation());
            word(data->settings.generation);
            word(data->settings.maximumFacetsPerRound);
            for (auto value : mesh.Root().origin)
                word(SolidDetail::Bits(value));
            for (const auto &row : mesh.Root().axes)
                for (auto value : row)
                    word(SolidDetail::Bits(value));
            word(SolidDetail::Bits(mesh.Root().side));
            word(data->zones.size());
            for (const auto &labels : data->zones)
            {
                word(labels.body);
                word(labels.defaultZone);
                word(labels.patches.size());
                for (const auto &patch : labels.patches)
                {
                    word(patch.first);
                    word(patch.second);
                }
            }
            word(fluidProbes.size());
            for (const auto &probe : fluidProbes)
                for (auto w : SolidDetail::BoxControl({probe, probe}))
                    word(w);
            return out.str();
        }

        DNDS_LOCAL_OPERATOR void PrepareContacts(WallContactBatch::Slot &slot)
        {
            DNDS_check_throw_info(fluidProbes.size() <= size_t(INT64_MAX) - owned, "Cartesian wall query extent overflow");
            contacts.resize(owned + fluidProbes.size());
            inside.resize(contacts.size());
            boxes.resize(contacts.size());
            OMP::ForSetupRows(0, tree.OwnedCount(), [&](index row)
                              { boxes[size_t(row)] = geometry.CellBounds(tree.OwnedNode(row)); });
            for (size_t i = 0; i < fluidProbes.size(); ++i)
                boxes[owned + i] = {fluidProbes[i], fluidProbes[i]};
            facets.resize(size_t(source.Size()));
            OMP::ForSetupRows(0, source.Size(), [&](index row)
                              {
                if (source.Primitive(row).bodyId >= 0)
                {
                    const auto face = source.PredicateGeometry(row);
                    facets[size_t(row)].emplace(Q::PreparedSimplex::Prepare(Q::P1GeometryView(face.Type(), face.Coordinates().data(), face.Coordinates().cols())));
                    DNDS_check_throw_info(facets[size_t(row)]->ValidateGeometry() == Q::QueryStatus::Inside,
                                          "invalid represented wall simplex");
                } });

            slot.emplace(WallContactBatch::Input<dim>{
                tree, mesh.Root(), source, facets, data->settings.maximumFacetsPerRound, true,
                [](index, real error) -> std::optional<real>
                { return error; },
                [this](index row, index body, bool nominal, real gap)
                { Mark(size_t(row), body, nominal, gap); }, routed});
        }
        void Mark(size_t row, index body, bool nominal, real padding)
        {
            auto &values = contacts[row];
            const auto found = std::find_if(values.begin(), values.end(), [&](const auto &value)
                                            { return value.body == body; });
            if (found == values.end())
                values.push_back({body, uint8_t(nominal), padding});
            else
            {
                found->nominal |= uint8_t(nominal);
                found->padding = std::max(found->padding, padding);
            }
        }

        /// Traverse clear material-space components. Periodic adjacency
        /// cannot certify parity across a translated copy of the wall.
        template <class Visit>
        void Flood(const CartesianMeshView<dim> &view, size_t seed, std::vector<uint8_t> &visited,
                   std::vector<index> &rows, Visit visit) const
        {
            rows.clear();
            rows.push_back(index(seed));
            visited[seed] = 1;
            for (size_t head = 0; head < rows.size(); ++head)
            {
                const auto row = rows[head];
                visit(size_t(row));
                for (const auto face : view.CellFaces(row))
                {
                    if (view.IsPeriodicFace(face))
                        continue;
                    const index other = view.OtherCell(row, face);
                    if (other >= 0 && size_t(other) < owned && !visited[size_t(other)])
                    {
                        visited[size_t(other)] = 1;
                        rows.push_back(other);
                    }
                }
            }
        }

        void BlockContacts(index body, std::vector<uint8_t> &visited) const
        {
            OMP::ForSetupRows(0, index(owned), [&](index row)
                              {
                const auto &hits=contacts[row];
                visited[row]=std::any_of(hits.begin(),hits.end(),[&](const auto &hit){return hit.body==body;}); });
        }

        DNDS_LOCAL_OPERATOR void PrepareQueries(BoundaryQueryBatch::Slot &slot)
        {
            data->counters.routedFacets = routed.routedFacets;
            data->counters.servedFacets = routed.servedFacets;
            data->counters.facetRounds = routed.rounds;
            data->counters.peakPendingFacets = routed.peakPending;
            data->counters.peakReceivedFacets = routed.peakReceived;
            data->counters.rankRequestMetadataBytes = routed.rankRequestMetadataBytes;
            data->counters.exactContactTests = routed.exactTests;
            data->counters.tree = routed.tree;
            data->counters.credits = routed.credits;
            data->counters.facets = routed.facets;
            const auto meshRead = mesh.AcquireRead();
            const auto view = meshRead.HostView();
            unsigned parityAxis = 0;
            int parityDirection = 1;
            if (source.Symmetry())
            {
                const auto &normal = source.Symmetry()->inward;
                for (unsigned axis = 1; axis < unsigned(dim); ++axis)
                    if (std::abs(normal[axis]) > std::abs(normal[parityAxis]))
                        parityAxis = axis;
                parityDirection = normal[parityAxis] < 0 ? -1 : 1;
            }

            std::vector<uint8_t> visited(owned);
            std::vector<index> rows;
            if (source.Bodies().size() == 1)
                singleBodyLabels.resize(owned, SIZE_MAX);
            for (size_t b = 0; b < source.Bodies().size(); ++b)
            {
                const auto &body = source.Bodies()[b];
                BlockContacts(body.id, visited);
                data->counters.bodyLeafScans += owned;
                totals[2 * b + 1] = std::count(visited.begin(), visited.end(), uint8_t(1));
                for (size_t seed = 0; seed < owned; ++seed)
                    if (!visited[seed])
                    {
                        const auto id = queries.size();
                        Flood(view, seed, visited, rows, [&](size_t row)
                              { if(!singleBodyLabels.empty()) singleBodyLabels[row]=id; });
                        queries.push_back({body.id, geometry.ExactSample(tree.OwnedNode(index(seed)), 1u << dim), parityAxis, parityDirection});
                        representatives.push_back(seed);
                    }
            }
            data->counters.localComponents = queries.size();
            for (const auto &body : source.Bodies())
                for (const auto &probe : fluidProbes)
                    queries.push_back({body.id, Q::GeometryPoint::FromCoordinates(probe), parityAxis, parityDirection});
            std::map<PreparedFaceKey, index> unique;
            const auto append = [&](index body, const FaceKey<dim> &faceKey, real radius)
            {
                DNDS_check_throw_info(std::isfinite(radius), "wall face has no finite nearest radius");
                const auto center = geometry.ExactFacePoint(faceKey, tPoint::Zero());
                auto bounds = center.Bounds();
                for (unsigned corner = 0; corner < (1u << (dim - 1)); ++corner)
                {
                    tPoint reference = tPoint::Zero();
                    for (int axis = 0; axis < dim - 1; ++axis)
                        reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                    const auto vertex = geometry.ExactFacePoint(faceKey, reference).Bounds();
                    bounds.lower = bounds.lower.cwiseMin(vertex.lower);
                    bounds.upper = bounds.upper.cwiseMax(vertex.upper);
                }
                const auto key = Key(body, bounds, center);
                const auto inserted = unique.emplace(key, index(faceQueries.size()));
                if (inserted.second)
                {
                    faceKeys.push_back(key);
                    faceQueries.push_back({body, center, radius});
                }
                else
                    faceQueries[size_t(inserted.first->second)].maximumDistance =
                        std::min(faceQueries[size_t(inserted.first->second)].maximumDistance, radius);
            };
            for (size_t row = 0; row < owned; ++row)
                for (const auto &contact : contacts[row])
                {
                    const auto support = RootQueryGeometry<dim>::Expand(boxes[row], contact.padding);
                    const real radius = support.DiameterUpper();
                    const auto rowFaces = view.CellFaces(index(row));
                    for (index slot = 0; slot < index(rowFaces.size()); ++slot)
                    {
                        const auto face = rowFaces[slot];
                        append(contact.body, view.IntegrationFaceKeyInParent(face, view.FaceParentSlot(index(row), slot)), radius);
                    }
                }
            // The body's parent may be a remote ghost or a contact-free solid
            // cell. Prepare its exact material-frame seam key here, in the same
            // bounded nearest batch; do not replicate or wrap the wall itself.
            // This adds at most two local-face queries per selected body/seam.
            if (mesh.Periodic().Mask())
                for (index face = 0; face < view.localFaces; ++face)
                    if (view.IsPeriodicFace(face))
                        for (unsigned parent = 0; parent < 2; ++parent)
                        {
                            const auto key = view.IntegrationFaceKeyInParent(face, parent);
                            const auto center = geometry.ExactFacePoint(key, tPoint::Zero()).Bounds();
                            for (const auto &body : source.Bodies())
                            {
                                auto support = RootQueryGeometry<dim>::Expand({body.lower, body.upper}, body.maximumRepresentationError);
                                if ((center.upper.array() < support.lower.array()).any() ||
                                    (center.lower.array() > support.upper.array()).any())
                                    continue;
                                support.lower = support.lower.cwiseMin(center.lower);
                                support.upper = support.upper.cwiseMax(center.upper);
                                append(body.id, key, support.DiameterUpper());
                            }
                        }
            data->counters.preparedFaces = faceQueries.size();

            for (const auto &body : source.Bodies())
                if (body.maximumRepresentationError > 0)
                    for (const auto &probe : fluidProbes)
                        faceQueries.push_back({body.id, Q::GeometryPoint::FromCoordinates(probe), body.maximumRepresentationError});
            slot.emplace(BoundaryQueryBatch::Input{data->boundary, queries, faceQueries, relations, faceWitnesses,
                                                   data->counters.parity, data->counters.nearest});
        }

        /// A single wall reuses its local flood labels. Multiple walls keep
        /// one seed per component. Revisit only positive components after
        /// parity, avoiding a dense leaf-by-body table.
        DNDS_LOCAL_OPERATOR void Classify()
        {
            const auto meshRead = mesh.AcquireRead();
            const auto view = meshRead.HostView();
            const auto &bodies = source.Bodies();
            std::vector<uint8_t> visited(owned);
            std::vector<index> rows;
            size_t component = 0, probeQuery = representatives.size(), nearest = faceKeys.size();
            for (size_t b = 0; b < bodies.size(); ++b)
            {
                const auto &body = bodies[b];
                bool started = false;
                auto record = [&](size_t row)
                {inside[row].push_back(body.id); ++totals[2*b]; };
                while (component < representatives.size() && queries[component].body == body.id)
                {
                    const auto id = component++;
                    DNDS_check_throw_info(relations.at(id) != BoundaryPointRelation::Boundary,
                                          "contact-free wall component has a boundary representative");
                    if (!singleBodyLabels.empty() || relations[id] != BoundaryPointRelation::Inside)
                        continue;
                    if (!started)
                    {
                        BlockContacts(body.id, visited);
                        started = true;
                    }
                    Flood(view, representatives[id], visited, rows, record);
                }
                for (size_t row = 0; row < singleBodyLabels.size(); ++row)
                    if (singleBodyLabels[row] != SIZE_MAX && relations[singleBodyLabels[row]] == BoundaryPointRelation::Inside)
                        record(row);
                for (size_t probe = 0; probe < fluidProbes.size(); ++probe)
                {
                    const auto relation = relations.at(probeQuery++);
                    if (relation == BoundaryPointRelation::Inside)
                        inside[owned + probe].push_back(body.id);
                    else if (relation == BoundaryPointRelation::Boundary)
                        Mark(owned + probe, body.id, true, 0);
                    if (body.maximumRepresentationError > 0)
                    {
                        const auto &near = faceWitnesses.at(nearest++);
                        if (near)
                            Mark(owned + probe, body.id, near->closest.WithinDistance(0), body.maximumRepresentationError);
                    }
                }
            }
            DNDS_check_throw_info(probeQuery == relations.size() && nearest == faceWitnesses.size(), "invalid wall query results");
        }

        DNDS_LOCAL_OPERATOR Wall Publish(const std::vector<uint64_t> &counts, size_t offset)
        {
            const auto &zones = data->zones;
            for (size_t b = 0; b < zones.size(); ++b)
                data->summaries.push_back({zones[b].body, counts[offset + 2 * b], counts[offset + 2 * b + 1]});
            for (size_t row = 0; row < faceKeys.size(); ++row)
            {
                DNDS_check_throw_info(faceWitnesses[row], "wall contact certificate failed its bounded nearest face query");
                const auto &witness = *faceWitnesses[row];
                const auto labels = std::lower_bound(zones.begin(), zones.end(), witness.primitive.bodyId,
                                                     [](const auto &entry, index body)
                                                     { return entry.body < body; });
                DNDS_check_throw_info(labels != zones.end() && labels->body == witness.primitive.bodyId, "wall face body zone is unavailable");
                const index patch = witness.primitive.boundaryLabel >= 0 ? witness.primitive.boundaryLabel : witness.primitive.sectionLabel;
                const auto mapped = std::lower_bound(labels->patches.begin(), labels->patches.end(), std::make_pair(patch, int32_t(0)));
                const int32_t zone = mapped != labels->patches.end() && mapped->first == patch ? mapped->second : labels->defaultZone;
                data->faces.emplace(faceKeys[row], zone);
            }
            OMP::ForSetupRows(0, index(boxes.size()), [&](index row)
                              {
                std::sort(inside[row].begin(), inside[row].end());
                std::sort(contacts[row].begin(), contacts[row].end(), [](const auto &a, const auto &b) { return a.body < b.body; }); });
            for (size_t row = 0; row < boxes.size(); ++row)
            {
                if (row < owned)
                {
                    data->counters.contactIncidences += contacts[row].size();
                    data->counters.insideIncidences += inside[row].size();
                    data->counters.multiBodyContactCells += contacts[row].size() > 1;
                    data->counters.overlappingInsideCells += inside[row].size() > 1;
                }
                const auto inserted = data->queries.emplace(Key(boxes[row]), index(row));
                if (!inserted.second)
                {
                    const size_t old = size_t(inserted.first->second);
                    DNDS_check_throw_info(inside[old] == inside[row] && contacts[old].size() == contacts[row].size(),
                                          "duplicate prepared wall box has inconsistent certificates");
                    for (size_t hit = 0; hit < contacts[row].size(); ++hit)
                        DNDS_check_throw_info(contacts[old][hit].body == contacts[row][hit].body,
                                              "duplicate prepared wall box has inconsistent contact bodies");
                }
            }
            data->inside = R::BuildArrayRows<index>(inside.size(), [&](size_t row)
                                                    { return inside[row].size(); }, [&](size_t row, auto out)
                                                    { std::copy(inside[row].begin(), inside[row].end(), out.begin()); });
            data->contacts = R::BuildArrayRows<CartesianWallContact>(contacts.size(), [&](size_t row)
                                                                     { return contacts[row].size(); }, [&](size_t row, auto out)
                                                                     { std::copy(contacts[row].begin(), contacts[row].end(), out.begin()); });
            data->insideRead = std::make_unique<typename R::Array<index>::ReadLease>(data->inside.Read());
            data->contactRead = std::make_unique<typename R::Array<CartesianWallContact>::ReadLease>(data->contacts.Read());

            return Wall(std::move(data));
        }
    };

    struct CartesianWallBatch::Member : Setup::MeshMember
    {
        std::variant<Work<2>, Work<3>> work;
        explicit Member(Slot::value_type &job)
            : MeshMember(std::visit([](const auto &r)
                                    { return MPIInfo(r.space.Mesh().Topology().Context()->Communicator()); }, job)),
              work(std::visit([](auto &r) -> decltype(work)
                              { return Work<std::decay_t<decltype(r)>::dimension>(r); }, job)) {}
        std::string Describe() const
        {
            return std::visit([](const auto &w)
                              { return w.Describe(); }, work);
        }
    };

    std::vector<CartesianWallBatch::Result> CartesianWallBatch::Build(const std::shared_ptr<R::CommunicationContext> &control, std::vector<Slot> slots)
    {
        DNDS_check_throw_info(control, "missing Cartesian wall control");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Member> group(mpi, control, slots);
        const auto widths = group.Maxima([](const Member &member)
                                         { return std::visit([](const auto &w)
                                                             { return int(w.totals.size()); }, member.work); });
        std::vector<size_t> offsets;
        std::vector<WallContactBatch::Slot> contacts;
        std::vector<BoundaryQueryBatch::Slot> queries;
        std::vector<uint64_t> totals;
        MPI::LocalStage(mpi, [&]
                        {
            offsets.push_back(0);
            for(auto n:widths) offsets.push_back(CheckedSize::Add(offsets.back(),size_t(n)));
            DNDS_check_throw_info(offsets.back()<=size_t(INT_MAX),"wall summary too large");
            totals.resize(offsets.back());
            contacts.resize(slots.size());
            queries.resize(slots.size());
            for(Member &m:group.members)
                std::visit([&](auto &w){w.PrepareContacts(contacts[m.slot]);},m.work); });
        WallContactBatch::Run(control, contacts);
        MPI::LocalStage(mpi, [&]
                        {
            for(Member &m:group.members)
                std::visit([&](auto &w){w.PrepareQueries(queries[m.slot]);},m.work); });
        BoundaryQueryBatch::Run(control, queries);
        MPI::LocalStage(mpi, [&]
                        {
            for(Member &m:group.members)
                std::visit([&](auto &w){w.Classify(); std::copy(w.totals.begin(),w.totals.end(),totals.begin()+offsets[m.slot]);},m.work); });
        if (!totals.empty())
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{totals.data(), totals.size()}, mpi.comm);
        std::vector<Result> result;
        MPI::LocalStage(mpi, [&]
                        {
            result.resize(slots.size());
            for(Member &m:group.members)
                std::visit([&](auto &w){result[m.slot].emplace(w.Publish(totals,offsets[m.slot]));},m.work); });
        return result;
    }

    template <int dim>
    PreparedCartesianWall<dim> PreparedCartesianWall<dim>::Prepare(CartesianCellSpace<dim> space, PreparedBoundaryQueries boundary,
                                                                   std::vector<WallBodyZones> zones, std::vector<tPoint> fluidProbes, CartesianWallSettings settings)
    {
        std::vector<CartesianWallBatch::Slot> slots;
        slots.emplace_back(std::in_place, CartesianWallBatch::Input<dim>{space, boundary, std::move(zones), std::move(fluidProbes), settings});
        auto result = CartesianWallBatch::Build(space.Mesh().Topology().Context(), std::move(slots));
        return std::get<PreparedCartesianWall>(std::move(*result.front()));
    }
    template <int dim>
    std::vector<SolidBodyCertificate> PreparedCartesianWall<dim>::Certificates() const
    {
        DNDS_check_throw_info(_data, "Cartesian wall preparation was moved");
        _data->Validate();
        std::vector<SolidBodyCertificate> result;
        for (size_t slot = 0; slot < _data->zones.size(); ++slot)
        {
            const auto &body = _data->boundary.Source().Bodies()[slot];
            const auto &labels = _data->zones[slot];
            const auto retained = _data;
            SolidBodyCertificate certificate;
            certificate.id = body.id;
            certificate.zone = labels.defaultZone;
            certificate.version = _data->settings.generation;
            certificate.preparedGeometry = _data->space.Mesh().Publication();
            certificate.support = RootQueryGeometry<dim>::Expand({body.lower, body.upper}, body.maximumRepresentationError);
            certificate.definition = "prepared-closed-boundary.v1:" + std::to_string(body.id) + ":" + std::to_string(body.primitives);
            certificate.classify = [retained, id = body.id](const auto &box)
            { return retained->Classify(id, box); };
            certificate.validate = [retained]
            { retained->Validate(); };
            certificate.faceZoneDefinition = "nearest-selected-body-surface.v1:" + std::to_string(labels.defaultZone);
            for (const auto &patch : labels.patches)
                certificate.faceZoneDefinition += ";" + std::to_string(patch.first) + ":" + std::to_string(patch.second);
            certificate.faceZone = [retained, id = body.id](index requestedBody, const auto &box, const auto &point)
            {
                DNDS_check_throw_info(requestedBody == id, "Cartesian wall face resolver body mismatch");
                const auto found = retained->faces.find(Key(id, box, point));
                DNDS_check_throw_info(found != retained->faces.end(), "Cartesian wall face has no prepared nearest support");
                return found->second;
            };
            result.push_back(std::move(certificate));
        }
        return result;
    }
    template <int dim>
    void PreparedCartesianWall<dim>::ValidateFor(const CartesianCellSpace<dim> &space, const BoundaryGeometry &source) const
    {
        DNDS_check_throw_info(_data, "Cartesian wall preparation was moved");
        _data->Validate();
        _data->boundary.ValidateFor(source);
        DNDS_check_throw_info(_data->space.Cells().SameOrder(space.Cells()) &&
                                  _data->space.Mesh().Publication() == space.Mesh().Publication(),
                              "Cartesian wall preparation belongs to another mesh publication");
    }
    template <int dim>
    const CartesianWallCounters &PreparedCartesianWall<dim>::Counters() const
    {
        DNDS_check_throw_info(_data, "Cartesian wall preparation was moved");
        return _data->counters;
    }
    template <int dim>
    const std::vector<CartesianWallBodySummary> &PreparedCartesianWall<dim>::BodySummaries() const
    {
        DNDS_check_throw_info(_data, "Cartesian wall preparation was moved");
        return _data->summaries;
    }
    template <int dim>
    const R::Array<index> &PreparedCartesianWall<dim>::InsideBodies() const
    {
        DNDS_check_throw_info(_data, "Cartesian wall preparation was moved");
        return _data->inside;
    }
    template <int dim>
    const R::Array<CartesianWallContact> &PreparedCartesianWall<dim>::Contacts() const
    {
        DNDS_check_throw_info(_data, "Cartesian wall preparation was moved");
        return _data->contacts;
    }
    template class PreparedCartesianWall<2>;
    template class PreparedCartesianWall<3>;
}
