#include "PreparedCartesianWall.hpp"
#include "BoundaryTreeContacts.hpp"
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
        void Accumulate(BoundaryQueryCounters &to, const BoundaryQueryCounters &from)
        {
            for (auto member : {&BoundaryQueryCounters::localQueries, &BoundaryQueryCounters::rounds,
                                &BoundaryQueryCounters::candidateRankRequests, &BoundaryQueryCounters::servedRequests,
                                &BoundaryQueryCounters::localCandidates, &BoundaryQueryCounters::exactPrimitiveTests,
                                &BoundaryQueryCounters::winnerReferences, &BoundaryQueryCounters::uniqueWinnerFetches,
                                &BoundaryQueryCounters::pointSentBytes, &BoundaryQueryCounters::pointReceivedBytes,
                                &BoundaryQueryCounters::winnerSentBytes, &BoundaryQueryCounters::winnerReceivedBytes})
                to.*member += from.*member;
            for (auto member : {&BoundaryQueryCounters::peakPendingRequests, &BoundaryQueryCounters::peakReceivedRequests,
                                &BoundaryQueryCounters::peakPointBytes, &BoundaryQueryCounters::peakWinnerFetchRows,
                                &BoundaryQueryCounters::peakServedWinnerRows})
                to.*member = std::max(to.*member, from.*member);
            to.controls += from.controls;
            to.headers += from.headers;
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

    template <int dim>
    PreparedCartesianWall<dim> PreparedCartesianWall<dim>::Prepare(
        CartesianCellSpace<dim> space, PreparedBoundaryQueries boundary, std::vector<WallBodyZones> zones,
        std::vector<tPoint> fluidProbes, CartesianWallSettings settings)
    {
        const auto &mesh = space.Mesh();
        const auto &tree = mesh.Topology();
        const auto context = tree.Context();
        const MPIInfo mpi(context->Communicator());
        const auto &source = boundary.Source();
        context->LocalStage([&]
                            {
            space.ValidateFor(mesh);
            source.ValidateDistributedFor(*context);
            DNDS_check_throw_info(source.PhysicalDimension() == dim && mesh.GetDevice() == R::Device::Host(),
                                  "Cartesian wall requires matching host geometry dimension");
            DNDS_check_throw_info(settings.maximumFacetsPerRound > 0 && settings.maximumFacetsPerRound <= size_t(INT64_MAX),
                                  "invalid Cartesian wall facet budget");
            std::sort(zones.begin(), zones.end(), [](const auto &a, const auto &b) { return a.body < b.body; });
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
                        (patch == 0 || labels.patches[patch - 1].first != labels.patches[patch].first), "invalid Cartesian wall patch-zone map");
                    const auto id = labels.patches[patch].first;
                    DNDS_check_throw_info(id < index(source.Labels().size()) &&
                        (source.Labels()[size_t(id)].kind == BoundaryLabelKind::Section ||
                         source.Labels()[size_t(id)].kind == BoundaryLabelKind::BoundaryCondition), "wall patch mapping must identify a BC or section");
                }
            }
            for (const auto &probe : fluidProbes)
            {
                Q::QueryBox{probe, probe}.Validate();
                if constexpr (dim == 2)
                    DNDS_check_throw_info(probe[2] == 0, "2D Cartesian wall probe must stay in XY");
            } });
        AgreeRoot(context, mesh.Root());
        Setup::AgreeControl(context, std::array<uint64_t, 6>{dim, tree.Generation(), settings.generation,
                                                             settings.maximumFacetsPerRound, zones.size(), fluidProbes.size()});
        for (const auto &labels : zones)
        {
            Setup::AgreeControl(context, std::array<uint64_t, 3>{uint64_t(labels.body), uint64_t(labels.defaultZone), labels.patches.size()});
            for (const auto &patch : labels.patches)
                Setup::AgreeControl(context, std::array<uint64_t, 2>{uint64_t(patch.first), uint64_t(patch.second)});
        }
        for (const auto &probe : fluidProbes)
            Setup::AgreeControl(context, SolidDetail::BoxControl({probe, probe}));
        const RootQueryGeometry<dim> geometry(mesh.Root(), tree.Topology().Height());
        const size_t owned = size_t(tree.OwnedCount());
        std::shared_ptr<Data> data;
        std::vector<Q::QueryBox> boxes;
        std::vector<std::vector<CartesianWallContact>> contacts;
        std::vector<std::vector<index>> inside;
        std::vector<std::optional<Q::PreparedSimplex>> facets;
        context->LocalStage([&]
                            {
            data = std::make_shared<Data>(space, boundary, zones, settings);
            DNDS_check_throw_info(fluidProbes.size() <= size_t(INT64_MAX) - owned, "Cartesian wall query extent overflow");
            contacts.resize(owned + fluidProbes.size());
            inside.resize(contacts.size());
            boxes.reserve(contacts.size());
            for (index row = 0; row < tree.OwnedCount(); ++row)
                boxes.push_back(geometry.CellBounds(tree.OwnedNode(row)));
            for (const auto &probe : fluidProbes)
                boxes.push_back({probe, probe});
            facets.resize(size_t(source.Size()));
            for (index row = 0; row < source.Size(); ++row)
                if (source.Primitive(row).bodyId >= 0)
                {
                    const auto face = source.Geometry(row);
                    facets[size_t(row)].emplace(Q::PreparedSimplex::Prepare(Q::P1GeometryView(face.Type(), face.Coordinates().data(), face.Coordinates().cols())));
                    DNDS_check_throw_info(facets[size_t(row)]->ValidateGeometry() == Q::QueryStatus::Inside,
                                          "invalid represented wall simplex");
                } });
        auto mark = [&](size_t row, index body, bool nominal, real padding)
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
        };
        const auto routed = WallDetail::VisitBoundaryTreeContacts(tree, mesh.Root(), source, facets, false, settings.maximumFacetsPerRound, owned, true, [](index, real error) -> std::optional<real>
                                                                  { return error; }, [&](index leaf, const auto &, index body, bool nominal, real padding)
                                                                  { mark(size_t(leaf), body, nominal, padding); });
        context->LocalStage([&]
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
            data->counters.facets = routed.facets; });
        const auto meshRead = mesh.AcquireRead();
        const auto view = meshRead.HostView();
        for (const auto &body : source.Bodies())
        {
            std::vector<std::vector<index>> components;
            std::vector<BoundaryPointQuery> queries;
            std::array<uint64_t, 2> totals{};
            context->LocalStage([&]
                                {
                std::vector<uint8_t> visited(owned, 0);
                for (size_t row = 0; row < owned; ++row)
                {
                    ++data->counters.bodyLeafScans;
                    visited[row] = std::any_of(contacts[row].begin(), contacts[row].end(), [&](const auto &contact) { return contact.body == body.id; });
                    totals[1] += visited[row];
                }
                for (size_t seed = 0; seed < owned; ++seed)
                    if (!visited[seed])
                    {
                        visited[seed] = 1;
                        std::vector<index> component{index(seed)};
                        for (size_t head = 0; head < component.size(); ++head)
                            for (const auto face : view.CellFaces(component[head]))
                            {
                                // The supplied wall is a material-space body.
                                // Periodic numerical adjacency does not certify
                                // its classification across translated images.
                                if (view.IsPeriodicFace(face)) continue;
                                const index other = view.OtherCell(component[head], face);
                                if (other >= 0 && size_t(other) < owned && !visited[size_t(other)])
                                {
                                    visited[size_t(other)] = 1;
                                    component.push_back(other);
                                }
                            }
                        queries.push_back({body.id, geometry.ExactSample(tree.OwnedNode(index(seed)), 1u << dim), 0});
                        components.push_back(std::move(component));
                    }
                data->counters.localComponents += components.size();
                for (const auto &probe : fluidProbes)
                    queries.push_back({body.id, Q::GeometryPoint::FromCoordinates(probe), 0}); });
            BoundaryQueryCounters measured;
            const auto relations = boundary.ClassifyPoints(queries, &measured);
            context->LocalStage([&]
                                {
                Accumulate(data->counters.parity, measured);
                for (size_t component = 0; component < components.size(); ++component)
                {
                    DNDS_check_throw_info(relations[component] != BoundaryPointRelation::Boundary,
                                          "contact-free wall component has a boundary representative");
                    if (relations[component] == BoundaryPointRelation::Inside)
                    {
                        totals[0] += components[component].size();
                        for (const auto row : components[component])
                            inside[size_t(row)].push_back(body.id);
                    }
                }
                for (size_t probe = 0; probe < fluidProbes.size(); ++probe)
                {
                    const auto relation = relations[components.size() + probe];
                    if (relation == BoundaryPointRelation::Inside)
                        inside[owned + probe].push_back(body.id);
                    else if (relation == BoundaryPointRelation::Boundary)
                        mark(owned + probe, body.id, true, 0);
                } });
            if (body.maximumRepresentationError > 0)
            {
                std::vector<BoundaryNearestQuery> probeQueries;
                context->LocalStage([&]
                                    {
                    for (const auto &probe : fluidProbes)
                        probeQueries.push_back({body.id, Q::GeometryPoint::FromCoordinates(probe), body.maximumRepresentationError}); });
                const auto near = boundary.NearestWithin(probeQueries, &measured);
                context->LocalStage([&]
                                    {
                    Accumulate(data->counters.nearest, measured);
                    for (size_t probe = 0; probe < near.size(); ++probe)
                        if (near[probe])
                            mark(owned + probe, body.id, near[probe]->closest.WithinDistance(0), body.maximumRepresentationError); });
            }
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(totals, mpi.comm);
            context->LocalStage([&]
                                { data->summaries.push_back({body.id, totals[0], totals[1]}); });
        }
        std::vector<BoundaryNearestQuery> faceQueries;
        std::vector<PreparedFaceKey> faceKeys;
        context->LocalStage([&]
                            {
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
                                (center.lower.array() > support.upper.array()).any()) continue;
                            support.lower = support.lower.cwiseMin(center.lower);
                            support.upper = support.upper.cwiseMax(center.upper);
                            append(body.id, key, support.DiameterUpper());
                        }
                    }
            data->counters.preparedFaces = faceQueries.size(); });
        BoundaryQueryCounters measured;
        const auto faceWitnesses = boundary.NearestWithin(faceQueries, &measured);
        context->LocalStage([&]
                            {
            Accumulate(data->counters.nearest, measured);
            for (size_t row = 0; row < faceWitnesses.size(); ++row)
            {
                DNDS_check_throw_info(faceWitnesses[row], "wall contact certificate failed its bounded nearest face query");
                const auto &witness = *faceWitnesses[row];
                const auto labels = std::lower_bound(zones.begin(), zones.end(), witness.primitive.bodyId,
                    [](const auto &entry, index body) { return entry.body < body; });
                DNDS_check_throw_info(labels != zones.end() && labels->body == witness.primitive.bodyId, "wall face body zone is unavailable");
                const index patch = witness.primitive.boundaryLabel >= 0 ? witness.primitive.boundaryLabel : witness.primitive.sectionLabel;
                const auto mapped = std::lower_bound(labels->patches.begin(), labels->patches.end(), std::make_pair(patch, int32_t(0)));
                const int32_t zone = mapped != labels->patches.end() && mapped->first == patch ? mapped->second : labels->defaultZone;
                data->faces.emplace(faceKeys[row], zone);
            }
            for (size_t row = 0; row < boxes.size(); ++row)
            {
                std::sort(inside[row].begin(), inside[row].end());
                std::sort(contacts[row].begin(), contacts[row].end(), [](const auto &a, const auto &b) { return a.body < b.body; });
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
            data->inside = R::BuildArrayRows<index>(inside.size(), [&](size_t row) { return inside[row].size(); },
                [&](size_t row, auto out) { std::copy(inside[row].begin(), inside[row].end(), out.begin()); });
            data->contacts = R::BuildArrayRows<CartesianWallContact>(contacts.size(), [&](size_t row) { return contacts[row].size(); },
                [&](size_t row, auto out) { std::copy(contacts[row].begin(), contacts[row].end(), out.begin()); });
            data->insideRead = std::make_unique<typename R::Array<index>::ReadLease>(data->inside.Read());
            data->contactRead = std::make_unique<typename R::Array<CartesianWallContact>::ReadLease>(data->contacts.Read()); });
        return PreparedCartesianWall(std::move(data));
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
