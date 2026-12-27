#include "BoundaryCGNS.hpp"
#include "BoundaryIngress.hpp"
#include "Geom/IO/CGNSCoordinates.hpp"
#include "Geom/Boundary/BoundaryGeometryData.hpp"
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include "Geom/Spatial/BoundingBoxTree.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <cgnslib.h>
#include <pcgnslib.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cfenv>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>

namespace DNDS::Geom
{
    namespace
    {
        using Json = nlohmann::json;
        using Point = std::array<real, 3>;
        namespace Q = ElementsGeometry;
        struct PrimitiveRow
        {
            std::array<index, 7> record{};
            std::array<real, 9> coordinates{};
            // Keep the ordered native source cone, including the fourth
            // Quad4 vertex, independently of its derived validation fan.
            std::array<index, 4> sourceNodes{};
            std::array<Point, 4> sourcePoints{};
            real error = 0;
        };
        struct CGNSFile
        {
            int value = -1;
            ~CGNSFile()
            {
                if (value >= 0)
                    cg_close(value);
            }
        };
        void CheckCGNS(int code)
        {
            DNDS_check_throw_info(code == CG_OK, std::string("bare-boundary CGNS: ") + cg_get_error());
        }
        index CheckedIndex(cgsize_t value)
        {
            DNDS_check_throw_info(value >= 0 && uint64_t(value) <= uint64_t(std::numeric_limits<index>::max()),
                                  "bare-boundary CGNS extent exceeds native index");
            return index(value);
        }
        std::string Escape(const std::string &name)
        {
            std::string result;
            for (char c : name)
                result += c == '%' ? "%25" : c == '/' ? "%2F"
                                                      : std::string(1, c);
            return result;
        }
        index AddLabel(std::vector<BoundaryLabel> &labels, BoundaryLabelKind kind, index parent,
                       const std::string &name, int base, int zone = 0, int section = 0, int bc = 0, int bcType = 0)
        {
            const char *part = kind == BoundaryLabelKind::Base ? "/Base/" : kind == BoundaryLabelKind::Zone  ? "/Zone/"
                                                                        : kind == BoundaryLabelKind::Section ? "/Section/"
                                                                                                             : "/BC/";
            const std::string path = (parent < 0 ? std::string{} : labels[size_t(parent)].path) + part + Escape(name);
            const index id = index(labels.size());
            labels.push_back({id, parent, kind, name, path, base, zone, section, bc, bcType});
            return id;
        }
        Point GetPoint(const PrimitiveRow &row, int vertex)
        {
            return {row.coordinates[size_t(vertex) * 3], row.coordinates[size_t(vertex) * 3 + 1], row.coordinates[size_t(vertex) * 3 + 2]};
        }
        tPoint EigenPoint(const Point &point) { return {point[0], point[1], point[2]}; }

        void AppendElement(std::vector<PrimitiveRow> &rows, index sourceElement, index sectionLabel,
                           index boundaryLabel, Elem::ElemType type, const std::vector<Point> &points)
        {
            const int pieces = type == Elem::Quad4 ? 4 : 1;
            DNDS_check_throw_info(rows.size() <= size_t(std::numeric_limits<index>::max() - pieces), "boundary primitive count overflow");
            Point center{};
            real error = 0;
            if (type == Elem::Quad4)
            {
                tSmallCoords coordinates(3, 4);
                for (int node = 0; node < 4; ++node)
                    coordinates.col(node) = EigenPoint(points[size_t(node)]);
                const auto midpoint = Detail::QuadCenter(coordinates);
                for (int axis = 0; axis < 3; ++axis)
                    center[axis] = midpoint.first[axis];
                error = midpoint.second;
            }
            for (int piece = 0; piece < pieces; ++piece)
            {
                PrimitiveRow row;
                row.record = {-1, sourceElement, sectionLabel, boundaryLabel, -1, index(type), piece};
                row.error = error;
                const int nodes = type == Elem::Line2 ? 2 : 3;
                for (int node = 0; node < nodes; ++node)
                {
                    const auto &point = type != Elem::Quad4 ? points[size_t(node)] : node == 2 ? center
                                                                                               : points[size_t((piece + node) % 4)];
                    std::copy(point.begin(), point.end(), row.coordinates.begin() + node * 3);
                }
                const auto measure = Q::SurfaceSimplexMeasure(Q::P1GeometryView(
                    nodes == 2 ? Elem::Line2 : Elem::Tri3, row.coordinates.data(), nodes));
                DNDS_check_throw_info(std::isfinite(measure.upper) && measure.upper > 0, "degenerate or unrepresentable bare-boundary primitive");
                rows.push_back(row);
            }
        }

        void ReadZone(int file, int base, int zone, int dimension, index baseLabel,
                      std::vector<BoundaryLabel> &labels, std::vector<PrimitiveRow> &rows, index &sourceCount)
        {
            ZoneType_t zoneType;
            CheckCGNS(cg_zone_type(file, base, zone, &zoneType));
            DNDS_check_throw_info(zoneType == Unstructured, "bare-boundary CGNS requires unstructured zones");
            char zoneName[33];
            cgsize_t sizes[3];
            CheckCGNS(cg_zone_read(file, base, zone, zoneName, sizes));
            const index nodes = CheckedIndex(sizes[0]), cells = CheckedIndex(sizes[1]);
            DNDS_check_throw_info(nodes > 0 && cells > 0, "bare-boundary CGNS zone must contain vertices and boundary cells");
            DNDS_check_throw_info(cells <= std::numeric_limits<index>::max() - sourceCount, "boundary source count overflow");
            sourceCount += cells;
            const index zoneLabel = AddLabel(labels, BoundaryLabelKind::Zone, baseLabel, zoneName, base, zone);
            int connections = 0, oneToOne = 0;
            CheckCGNS(cg_nconns(file, base, zone, &connections));
            CheckCGNS(cg_n1to1(file, base, zone, &oneToOne));
            DNDS_check_throw_info(connections == 0 && oneToOne == 0, "bare-boundary connectivity/periodic nodes are unsupported; supply explicit coincident seams");
            auto coordinates = ReadCGNSCartesianCoordinates(file, base, zone, nodes, dimension, dimension == 2 ? CGNSZPolicy::ZeroZ : CGNSZPolicy::PreserveZ, true);
            std::vector<index> boundaryLabels(size_t(cells), -1);
            int boundaries = 0;
            CheckCGNS(cg_nbocos(file, base, zone, &boundaries));
            for (int bc = 1; bc <= boundaries; ++bc)
            {
                char name[33];
                BCType_t type;
                PointSetType_t setType;
                cgsize_t count, normalSize;
                int normalIndex[3], dataSets;
                DataType_t normalType;
                CheckCGNS(cg_boco_info(file, base, zone, bc, name, &type, &setType, &count, normalIndex, &normalSize, &normalType, &dataSets));
                GridLocation_t location;
                CheckCGNS(cg_boco_gridlocation_read(file, base, zone, bc, &location));
                DNDS_check_throw_info(location == CellCenter && (setType == PointList || setType == PointRange),
                                      "bare-boundary BC requires CellCenter PointList/PointRange; Vertex/FaceCenter/EdgeCenter and deprecated Element sets are unsupported");
                DNDS_check_throw_info(count > 0 && (setType == PointRange ? count == 2 : count <= cells), "invalid bare-boundary BC point set");
                const index label = AddLabel(labels, BoundaryLabelKind::BoundaryCondition, zoneLabel, name, base, zone, 0, bc, int(type));
                std::vector<cgsize_t> points(size_t(CheckedIndex(count)), 0);
                CheckCGNS(cg_boco_read(file, base, zone, bc, points.data(), nullptr));
                auto assign = [&](cgsize_t point)
                {
                    DNDS_check_throw_info(point >= 1 && point <= cells, "bare-boundary BC index outside zone boundary cells");
                    auto &destination = boundaryLabels[size_t(point - 1)];
                    DNDS_check_throw_info(destination == -1, "overlapping or duplicate bare-boundary BC point sets");
                    destination = label;
                };
                if (setType == PointRange)
                {
                    DNDS_check_throw_info(points[0] >= 1 && points[0] <= points[1] && points[1] <= cells, "invalid bare-boundary BC range");
                    for (cgsize_t point = points[0];; ++point)
                    {
                        assign(point);
                        if (point == points[1])
                            break;
                    }
                }
                else
                    for (auto point : points)
                        assign(point);
            }
            std::vector<bool> seen(size_t(cells), false);
            int sections = 0;
            CheckCGNS(cg_nsections(file, base, zone, &sections));
            for (int section = 1; section <= sections; ++section)
            {
                char name[33];
                ElementType_t type;
                cgsize_t first, last;
                int boundaryCount, parentFlag;
                CheckCGNS(cg_section_read(file, base, zone, section, name, &type, &first, &last, &boundaryCount, &parentFlag));
                const bool accepted = dimension == 2 ? type == BAR_2 : type == TRI_3 || type == QUAD_4;
                DNDS_check_throw_info(accepted, "bare-boundary CGNS supports only P1 BAR_2 (2D) or TRI_3/QUAD_4 (3D); P2, MIXED and other sections are unsupported");
                DNDS_check_throw_info(first >= 1 && last >= first && last <= cells && parentFlag == 0,
                                      "invalid bare-boundary section range or unsupported parent data");
                const int nodeCount = type == BAR_2 ? 2 : type == TRI_3 ? 3
                                                                        : 4;
                const index count = CheckedIndex(last - first + 1);
                DNDS_check_throw_info(count <= std::numeric_limits<index>::max() / nodeCount, "bare-boundary connectivity extent overflow");
                cgsize_t dataSize;
                CheckCGNS(cg_ElementDataSize(file, base, zone, section, &dataSize));
                DNDS_check_throw_info(CheckedIndex(dataSize) == count * nodeCount, "unexpected bare-boundary connectivity width");
                std::vector<cgsize_t> connectivity(size_t(CheckedIndex(dataSize)), 0);
                CheckCGNS(cg_elements_read(file, base, zone, section, connectivity.data(), nullptr));
                const index label = AddLabel(labels, BoundaryLabelKind::Section, zoneLabel, name, base, zone, section);
                for (index cell = 0; cell < count; ++cell)
                {
                    const index sourceElement = CheckedIndex(first) + cell;
                    DNDS_check_throw_info(!seen[size_t(sourceElement - 1)], "overlapping bare-boundary section ranges");
                    seen[size_t(sourceElement - 1)] = true;
                    std::vector<Point> points;
                    for (int node = 0; node < nodeCount; ++node)
                    {
                        const cgsize_t id = connectivity[size_t(cell) * nodeCount + node];
                        DNDS_check_throw_info(id >= 1 && id <= nodes, "bare-boundary connectivity node outside zone");
                        points.push_back(coordinates[size_t(id - 1)]);
                    }
                    const auto start = rows.size();
                    AppendElement(rows, sourceElement, label, boundaryLabels[size_t(sourceElement - 1)],
                                  type == BAR_2 ? Elem::Line2 : type == TRI_3 ? Elem::Tri3
                                                                              : Elem::Quad4,
                                  points);
                    for (size_t piece = start; piece < rows.size(); ++piece)
                        for (int node = 0; node < nodeCount; ++node)
                        {
                            rows[piece].sourceNodes[node] = CheckedIndex(connectivity[size_t(cell) * nodeCount + node]);
                            rows[piece].sourcePoints[node] = points[node];
                        }
                }
            }
            DNDS_check_throw_info(std::all_of(seen.begin(), seen.end(), [](bool value)
                                              { return value; }),
                                  "bare-boundary sections do not cover all zone cells");
        }

        void Canonicalize(std::vector<BoundaryLabel> &labels, std::vector<PrimitiveRow> &rows)
        {
            std::sort(labels.begin(), labels.end(), [](const auto &a, const auto &b)
                      { return a.path < b.path; });
            std::vector<index> map(labels.size());
            for (size_t i = 0; i < labels.size(); ++i)
            {
                DNDS_check_throw_info(i == 0 || labels[i - 1].path != labels[i].path, "duplicate bare-boundary source label path");
                map[size_t(labels[i].id)] = index(i);
            }
            for (size_t i = 0; i < labels.size(); ++i)
            {
                labels[i].id = index(i);
                if (labels[i].parent >= 0)
                    labels[i].parent = map[size_t(labels[i].parent)];
            }
            for (auto &row : rows)
            {
                row.record[2] = map[size_t(row.record[2])];
                if (row.record[3] >= 0)
                    row.record[3] = map[size_t(row.record[3])];
            }
            std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b)
                      { return std::tie(a.record[2], a.record[1], a.record[6]) < std::tie(b.record[2], b.record[1], b.record[6]); });
            for (size_t i = 0; i < rows.size(); ++i)
                rows[i].record[0] = index(i);
        }
        index Resolve(const BoundarySelector &selector, const std::vector<BoundaryLabel> &labels)
        {
            DNDS_check_throw_info((selector.id >= 0) != !selector.nameOrPath.empty(), "boundary selector must specify exactly one ID or name/path");
            if (selector.id >= 0)
            {
                DNDS_check_throw_info(size_t(selector.id) < labels.size(), "boundary selector ID does not exist");
                return selector.id;
            }
            index found = -1;
            for (const auto &label : labels)
                if (label.path == selector.nameOrPath || label.name == selector.nameOrPath)
                {
                    DNDS_check_throw_info(found < 0, "ambiguous boundary selector: " + selector.nameOrPath);
                    found = label.id;
                }
            DNDS_check_throw_info(found >= 0, "missing boundary selector: " + selector.nameOrPath);
            return found;
        }
        bool Descends(index label, index ancestor, const std::vector<BoundaryLabel> &labels)
        {
            while (label >= 0)
            {
                if (label == ancestor)
                    return true;
                label = labels[size_t(label)].parent;
            }
            return false;
        }

        /// The reader already owns the selected connectivity. Use the same
        /// exact vertex equivalence at section seams and Quad4 fan centers.
        /// No receiving rank needs the global surface or a supporting-plane scan.
        bool CheckEmbedding(const std::vector<const PrimitiveRow *> &faces,
                            const std::vector<std::array<index, 3>> &nodes,
                            int dim, int orientation, size_t nVertices, bool checkSelfIntersections,
                            const std::vector<uint8_t> &seam)
        {
            using Hit = Q::BoundarySegmentContact;
            std::vector<std::optional<Q::PreparedBoundarySimplex>> facets(faces.size());
            std::vector<std::vector<size_t>> stars(nVertices);
            std::vector<std::optional<Q::GeometryPoint>> points(nVertices);
            auto view = [&](size_t face)
            {
                return Q::P1GeometryView(dim == 2 ? Elem::Line2 : Elem::Tri3, faces[face]->coordinates.data(), dim);
            };
            auto facet = [&](size_t face) -> const Q::PreparedBoundarySimplex &
            {
                auto &prepared = facets[face];
                if (!prepared)
                    prepared.emplace(Q::PreparedBoundarySimplex::Prepare(view(face)));
                return *prepared;
            };
            auto point = [&](size_t face, int corner) -> const Q::GeometryPoint &
            {
                auto &prepared = points[nodes[face][corner]];
                if (!prepared)
                    prepared.emplace(Q::GeometryPoint::FromCoordinates(view(face).Coordinates().col(corner)));
                return *prepared;
            };
            for (size_t f = 0; f < faces.size(); ++f)
                for (int i = 0; i < dim; ++i)
                    stars[nodes[f][i]].push_back(f);

            if (checkSelfIntersections)
            {
                std::vector<SpatialBox> boxes;
                boxes.reserve(faces.size());
                for (size_t f = 0; f < faces.size(); ++f)
                {
                    const auto bounds = view(f).Bounds();
                    boxes.push_back({bounds.lower, bounds.upper});
                }
                const BoundingBoxTree candidates(boxes);
                for (size_t f = 0; f < faces.size(); ++f)
                {
                    const auto contains = [&](index v)
                    { return std::find(nodes[f].begin(), nodes[f].begin() + dim, v) != nodes[f].begin() + dim; };
                    candidates.QueryBox(boxes[f], [&](index g)
                                        {
                        if (size_t(g) == f) return;
                        // Both edge directions are visited, including T contacts.
                        for (int e = 0; e < (dim == 2 ? 1 : 3); ++e)
                        {
                            const int next = (e + 1) % dim;
                            const bool sharesA = contains(nodes[g][e]), sharesB = contains(nodes[g][next]);
                            if (dim == 3 && sharesA && sharesB) continue;
                            const auto hit = facet(f).Segment(point(g, e), point(g, next));
                            DNDS_check_throw_info(hit == Hit::None || (sharesA && hit == Hit::Start) || (sharesB && hit == Hit::End),
                                                  "selected boundary has intersecting or overlapping facets " +
                                                  std::to_string(faces[f]->record[0]) + " and " + std::to_string(faces[g]->record[0]));
                        } });
                }
            }
            bool convex = orientation != 0;
            for (size_t v = 0; v < stars.size(); ++v)
            {
                // A manifold shell has exactly one directed cycle in each
                // vertex link. Edge degree two alone admits pinched vertices.
                std::map<index, index> link;
                for (const auto f : stars[v])
                {
                    const auto &ids = nodes[f];
                    const auto i = std::find(ids.begin(), ids.begin() + dim, index(v)) - ids.begin();
                    if (dim == 3)
                        DNDS_check_throw_info(link.emplace(ids[(i + 1) % 3], ids[(i + 2) % 3]).second, "branched wall vertex link");
                    if (convex)
                        for (const auto g : stars[v])
                            for (int j = 0; j < dim; ++j)
                                if (orientation * facet(f).OrientedSide(point(g, j)) > 0)
                                    convex = false;
                }
                if (dim == 3)
                {
                    std::set<index> targets;
                    for (const auto &entry : link)
                        DNDS_check_throw_info(targets.insert(entry.second).second, "branched wall vertex link");
                    index start = link.begin()->first;
                    unsigned starts = 0;
                    for (const auto &entry : link)
                        if (!targets.count(entry.first))
                        {
                            start = entry.first;
                            ++starts;
                        }
                    DNDS_check_throw_info(starts == 0 || (starts == 1 && !seam.empty() && seam[v]),
                                          "open wall vertex link away from symmetry seam");
                    auto next = start;
                    while (!link.empty())
                    {
                        const auto edge = link.find(next);
                        if (edge == link.end())
                            break;
                        next = edge->second;
                        link.erase(edge);
                        if (next == start)
                            break;
                    }
                    DNDS_check_throw_info(link.empty() && (starts ? next != start : next == start),
                                          "disconnected wall vertex link");
                }
            }
            return convex;
        }

        BoundaryBody CheckBody(const BoundaryWallSelection &selection, std::vector<index> selected,
                               const std::vector<PrimitiveRow> &rows, int dimension, bool checkSelfIntersections,
                               const std::optional<BoundarySymmetry> &symmetry)
        {
            BoundaryBody result;
            result.id = selection.bodyId;
            result.name = selection.name;
            result.selectedLabels = std::move(selected);
            std::vector<const PrimitiveRow *> faces;
            for (const auto &row : rows)
                if (row.record[4] == selection.bodyId)
                    faces.push_back(&row);
            DNDS_check_throw_info(!faces.empty(), "selected wall body contains no primitives");
            result.primitives = index(faces.size());
            result.lower = result.upper = EigenPoint(GetPoint(*faces[0], 0));
            std::map<Point, index> vertices;
            std::vector<uint8_t> seam;
            std::vector<std::array<index, 3>> faceVertices;
            for (const auto *face : faces)
            {
                std::array<index, 3> ids{};
                for (int node = 0; node < dimension; ++node)
                {
                    const auto point = GetPoint(*face, node);
                    const auto [vertex, added] = vertices.emplace(point, index(vertices.size()));
                    ids[size_t(node)] = vertex->second;
                    if (added)
                        seam.push_back(symmetry && std::abs(symmetry->Distance(EigenPoint(point))) <= symmetry->tolerance);
                    result.lower = result.lower.cwiseMin(EigenPoint(point));
                    result.upper = result.upper.cwiseMax(EigenPoint(point));
                    if (symmetry)
                    {
                        const auto logical = symmetry->Snap(EigenPoint(point));
                        result.lower = result.lower.cwiseMin(logical);
                        result.upper = result.upper.cwiseMax(logical);
                    }
                }
                faceVertices.push_back(ids);
                result.maximumRepresentationError = std::max(result.maximumRepresentationError, face->error);
            }
            if (symmetry)
            {
                const real scale = std::max({real(1), symmetry->point.cwiseAbs().maxCoeff(),
                                             result.lower.cwiseAbs().maxCoeff(), result.upper.cwiseAbs().maxCoeff()});
                const real rounding = 128 * std::numeric_limits<real>::epsilon() * scale;
                result.maximumRepresentationError = Q::NonnegativeSumUpper(result.maximumRepresentationError,
                                                                           Q::NonnegativeSumUpper(symmetry->tolerance, rounding));
            }
            if (symmetry)
            {
                std::map<Point, index> logicalVertices;
                for (const auto &[point, vertex] : vertices)
                {
                    const auto p = symmetry->Snap(EigenPoint(point));
                    DNDS_check_throw_info(p.allFinite(), "nonfinite logically snapped seam vertex");
                    const Point key{p.x(), p.y(), p.z()};
                    const auto [it, inserted] = logicalVertices.emplace(key, vertex);
                    DNDS_check_throw_info(inserted || it->second == vertex,
                                          "distinct wall vertices coincide after logical seam snapping; repair connectivity");
                }
            }
            std::vector<index> parent(faces.size());
            std::iota(parent.begin(), parent.end(), index(0));
            auto root = [&](index face)
            {
                while (parent[size_t(face)] != face)
                {
                    parent[size_t(face)] = parent[size_t(parent[size_t(face)])];
                    face = parent[size_t(face)];
                }
                return face;
            };
            auto join = [&](index a, index b)
            { parent[size_t(root(a))] = root(b); };
            if (dimension == 2)
            {
                std::vector<index> incoming(vertices.size(), -1), outgoing(vertices.size(), -1);
                for (size_t face = 0; face < faces.size(); ++face)
                {
                    const auto ids = faceVertices[face];
                    DNDS_check_throw_info(outgoing[size_t(ids[0])] < 0 && incoming[size_t(ids[1])] < 0,
                                          "wall line body has duplicate/inconsistently oriented incidence");
                    outgoing[size_t(ids[0])] = index(face);
                    incoming[size_t(ids[1])] = index(face);
                }
                for (size_t vertex = 0; vertex < vertices.size(); ++vertex)
                {
                    if (incoming[vertex] >= 0 && outgoing[vertex] >= 0)
                        join(incoming[vertex], outgoing[vertex]);
                    else
                        DNDS_check_throw_info(symmetry && seam[vertex] && (incoming[vertex] >= 0 || outgoing[vertex] >= 0),
                                              "selected wall line body is open away from symmetry seam");
                }
            }
            else
            {
                std::map<std::pair<index, index>, std::vector<std::pair<index, int>>> edges;
                for (size_t face = 0; face < faces.size(); ++face)
                    for (int edge = 0; edge < 3; ++edge)
                    {
                        const index a = faceVertices[face][edge], b = faceVertices[face][(edge + 1) % 3];
                        edges[{std::min(a, b), std::max(a, b)}].push_back({index(face), a < b ? 1 : -1});
                    }
                for (const auto &entry : edges)
                {
                    const auto &uses = entry.second;
                    if (uses.size() == 2 && uses[0].second == -uses[1].second)
                        join(uses[0].first, uses[1].first);
                    else
                        DNDS_check_throw_info(symmetry && uses.size() == 1 && seam[size_t(entry.first.first)] && seam[size_t(entry.first.second)],
                                              "selected wall shell is open away from seam, nonmanifold or inconsistently oriented");
                }
            }
            std::map<index, Q::OrientedBoundaryMeasure> measure;
            for (size_t face = 0; face < faces.size(); ++face)
            {
                const index component = root(index(face));
                auto entry = measure.try_emplace(component, dimension, symmetry ? symmetry->point : result.lower);
                auto logical = faces[face]->coordinates;
                if (symmetry)
                    for (int node = 0; node < dimension; ++node)
                    {
                        const tPoint p = symmetry->Snap(tPointConstMap(logical.data() + 3 * node));
                        std::copy_n(p.data(), 3, logical.data() + 3 * node);
                    }
                entry.first->second.Add(Q::P1GeometryView(dimension == 2 ? Elem::Line2 : Elem::Tri3, logical.data(), dimension));
            }
            int firstSign = 0;
            bool matchingSign = true;
            real absoluteMeasure = 0;
            for (const auto &component : measure)
            {
                const int sign = component.second.Sign();
                DNDS_check_throw_info(sign != 0,
                                      "wall component has zero exact signed measure; no inside/complement decision was made");
                if (!firstSign)
                    firstSign = sign;
                matchingSign = matchingSign && sign == firstSign;
                absoluteMeasure = Q::NonnegativeSumUpper(absoluteMeasure, component.second.AbsoluteMeasure().upper);
            }
            result.components = index(measure.size());
            result.orientation = matchingSign ? firstSign : 0;
            const bool convex = CheckEmbedding(faces, faceVertices, dimension, result.orientation, vertices.size(),
                                               checkSelfIntersections, symmetry ? seam : std::vector<uint8_t>{});
            if (symmetry)
            {
                // Validate the predicate shell as well as the original source.
                // Neither replacement is published as physical geometry.
                std::vector<PrimitiveRow> logical;
                std::vector<const PrimitiveRow *> logicalFaces;
                logical.reserve(faces.size());
                logicalFaces.reserve(faces.size());
                for (const auto *face : faces)
                {
                    logical.push_back(*face);
                    for (int node = 0; node < dimension; ++node)
                    {
                        const tPoint p = symmetry->Snap(tPointConstMap(logical.back().coordinates.data() + 3 * node));
                        std::copy_n(p.data(), 3, logical.back().coordinates.data() + 3 * node);
                    }
                    logicalFaces.push_back(&logical.back());
                }
                CheckEmbedding(logicalFaces, faceVertices, dimension, result.orientation, vertices.size(), checkSelfIntersections, seam);
            }
            result.convex = convex && result.components == 1 && !symmetry;
            result.componentMeasure = real(absoluteMeasure);
            DNDS_check_throw_info(std::isfinite(result.componentMeasure), "wall body measure overflow");
            return result;
        }

        std::vector<BoundaryBody> SelectBodies(const std::vector<BoundaryWallSelection> &selections,
                                               const std::vector<BoundaryLabel> &labels, std::vector<PrimitiveRow> &rows, int dimension,
                                               bool checkSelfIntersections, std::optional<BoundarySymmetry> &symmetry)
        {
            std::set<index> bodyIds;
            std::vector<BoundaryBody> bodies;
            std::vector<index> assigned(rows.size(), -1);
            for (const auto &selection : selections)
            {
                DNDS_check_throw_info(selection.bodyId >= 0 && bodyIds.insert(selection.bodyId).second && !selection.name.empty() && !selection.patches.empty(),
                                      "wall body requires a unique nonnegative ID, name and explicit patch selection");
                std::vector<index> selected;
                for (const auto &selector : selection.patches)
                    selected.push_back(Resolve(selector, labels));
                std::sort(selected.begin(), selected.end());
                selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
                for (size_t rowIndex = 0; rowIndex < rows.size(); ++rowIndex)
                {
                    auto &row = rows[rowIndex];
                    for (index label : selected)
                        if (Descends(row.record[2], label, labels) || Descends(row.record[3], label, labels))
                        {
                            DNDS_check_throw_info(assigned[rowIndex] < 0 || assigned[rowIndex] == selection.bodyId,
                                                  "one boundary primitive selected for multiple wall bodies");
                            assigned[rowIndex] = selection.bodyId;
                            row.record[4] = selection.bodyId;
                        }
                }
                if (symmetry)
                    for (auto &row : rows)
                        if (row.record[4] == selection.bodyId)
                        {
                            DNDS_check_throw_info(row.record[5] != index(Elem::Quad4),
                                                  "logical symmetry requires original BAR2 or TRI3 facets; triangulate QUAD4 before import");
                            const int width = row.record[5] == index(Elem::Quad4) ? 4 : dimension;
                            real lo = std::numeric_limits<real>::infinity(), hi = -lo, seamOffset = 0;
                            for (int node = 0; node < width; ++node)
                            {
                                const real d = symmetry->Distance(EigenPoint(row.sourcePoints[size_t(node)]));
                                lo = std::min(lo, d);
                                hi = std::max(hi, d);
                                if (std::abs(d) <= symmetry->tolerance)
                                    seamOffset = std::max(seamOffset, std::abs(d));
                            }
                            DNDS_check_throw_info(!(lo < -symmetry->tolerance && hi > symmetry->tolerance),
                                                  "wall facet crosses symmetry plane: body " + std::to_string(selection.bodyId) +
                                                      ", primitive " + std::to_string(row.record[0]) + ", signed range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
                            DNDS_check_throw_info(lo < -symmetry->tolerance || hi > symmetry->tolerance,
                                                  "ambiguous all-seam wall facet " + std::to_string(row.record[0]));
                            if (hi <= symmetry->tolerance)
                                row.record[4] = -1;
                            else
                                symmetry->maximumSeamOffset = std::max(symmetry->maximumSeamOffset, seamOffset);
                        }
                bodies.push_back(CheckBody(selection, std::move(selected), rows, dimension, checkSelfIntersections, symmetry));
            }
            std::sort(bodies.begin(), bodies.end(), [](const auto &a, const auto &b)
                      { return a.id < b.id; });
            return bodies;
        }

        Json EncodeMetadata(const Detail::BoundaryGeometryData &geometry)
        {
            Json value{{"dimension", geometry.dimension}, {"primitives", geometry.globalPrimitives}, {"sourceElements", geometry.globalSourceElements}, {"labels", Json::array()}, {"bodies", Json::array()}};
            for (const auto &label : geometry.labels)
                value["labels"].push_back({label.id, label.parent, int(label.kind), label.name, label.path, label.base, label.zone,
                                           label.section, label.boundaryCondition, label.cgnsBoundaryType});
            for (const auto &body : geometry.bodies)
                value["bodies"].push_back({body.id, body.name, body.selectedLabels, body.primitives, body.components, {body.lower.x(), body.lower.y(), body.lower.z()}, {body.upper.x(), body.upper.y(), body.upper.z()}, body.componentMeasure, body.maximumRepresentationError, body.orientation, body.convex});
            value["role"] = "bare-wall";
            value["version"] = 1;
            value["selfIntersectionChecked"] = geometry.selfIntersectionChecked;
            if (geometry.symmetry)
            {
                const auto &s = *geometry.symmetry;
                value["symmetry"] = {{"side", s.side}, {"point", {s.point.x(), s.point.y(), s.point.z()}}, {"inward", {s.inward.x(), s.inward.y(), s.inward.z()}}, {"tolerance", s.tolerance}, {"maximumSeamOffset", s.maximumSeamOffset}};
            }
            return value;
        }
        void DecodeMetadata(const Json &value, Detail::BoundaryGeometryData &data)
        {
            data.dimension = value.at("dimension").get<int>();
            data.globalPrimitives = value.at("primitives").get<index>();
            data.globalSourceElements = value.at("sourceElements").get<index>();
            data.selfIntersectionChecked = value.value("selfIntersectionChecked", false);
            if (value.contains("symmetry"))
            {
                const auto &entry = value.at("symmetry");
                BoundarySymmetry s;
                s.side = entry.at("side").get<int>();
                for (int axis = 0; axis < 3; ++axis)
                {
                    s.point[axis] = entry.at("point").at(axis).get<real>();
                    s.inward[axis] = entry.at("inward").at(axis).get<real>();
                }
                s.tolerance = entry.at("tolerance").get<real>();
                s.maximumSeamOffset = entry.at("maximumSeamOffset").get<real>();
                s.selfIntersectionChecked = data.selfIntersectionChecked;
                data.symmetry = s;
            }
            DNDS_check_throw_info(value.at("labels").is_array() && value.at("bodies").is_array(), "invalid wall metadata catalogs");
            for (const auto &entry : value.at("labels"))
            {
                DNDS_check_throw_info(entry.is_array() && entry.size() == 10 && entry[2].is_number_integer() &&
                                          entry[2].get<index>() >= 0 && entry[2].get<index>() <= int(BoundaryLabelKind::BoundaryCondition),
                                      "malformed bare-wall label");
                data.labels.push_back({entry[0].get<index>(), entry[1].get<index>(), BoundaryLabelKind(entry[2].get<int>()),
                                       entry[3].get<std::string>(), entry[4].get<std::string>(), entry[5].get<int>(), entry[6].get<int>(),
                                       entry[7].get<int>(), entry[8].get<int>(), entry[9].get<int>()});
            }
            for (const auto &entry : value.at("bodies"))
            {
                DNDS_check_throw_info(entry.is_array() && entry.size() == 11 && entry[2].is_array() &&
                                          entry[5].is_array() && entry[5].size() == 3 && entry[6].is_array() && entry[6].size() == 3,
                                      "malformed bare-wall body");
                BoundaryBody body;
                body.id = entry[0].get<index>();
                body.name = entry[1].get<std::string>();
                body.selectedLabels = entry[2].get<std::vector<index>>();
                body.primitives = entry[3].get<index>();
                body.components = entry[4].get<index>();
                for (int axis = 0; axis < 3; ++axis)
                {
                    body.lower[axis] = entry[5][axis].get<real>();
                    body.upper[axis] = entry[6][axis].get<real>();
                }
                body.componentMeasure = entry[7].get<real>();
                body.maximumRepresentationError = entry[8].get<real>();
                body.orientation = entry[9].get<int>();
                body.convex = entry[10].get<bool>();
                DNDS_check_throw_info(body.id >= 0 && body.orientation >= -1 && body.orientation <= 1 &&
                                          (!body.convex || (body.components == 1 && body.orientation != 0)) &&
                                          body.componentMeasure > 0 && std::isfinite(body.componentMeasure),
                                      "invalid archived wall body orientation or measure");
                data.bodies.push_back(std::move(body));
            }
        }
    }

    static Detail::NativeWallInput ReadSource(const std::string &path, int physicalDimension, const std::vector<BoundaryWallSelection> &walls,
                                              const std::shared_ptr<Detail::BoundaryGeometryData> &data, bool checkSelfIntersections,
                                              std::optional<BoundarySymmetry> symmetry = {})
    {
        DNDS_check_throw_info(physicalDimension == 2 || physicalDimension == 3, "bare-boundary PhysicalDimension must be 2 or 3");
        DNDS_check_throw_info(std::fegetround() == FE_TONEAREST, "boundary ingress requires round-to-nearest arithmetic");
        CGNSFile file;
        CheckCGNS(cgp_mpi_comm(MPI_COMM_SELF));
        CheckCGNS(cg_open(path.c_str(), CG_MODE_READ, &file.value));
        data->dimension = physicalDimension;
        data->selfIntersectionChecked = checkSelfIntersections;
        data->symmetry = std::move(symmetry);
        std::vector<PrimitiveRow> rows;
        int bases;
        CheckCGNS(cg_nbases(file.value, &bases));
        DNDS_check_throw_info(bases > 0, "bare-boundary CGNS has no bases");
        for (int base = 1; base <= bases; ++base)
        {
            char name[33];
            int cellDimension, dimension;
            CheckCGNS(cg_base_read(file.value, base, name, &cellDimension, &dimension));
            DNDS_check_throw_info(dimension == physicalDimension && cellDimension == dimension - 1,
                                  "bare-boundary CGNS requires CellDimension = PhysicalDimension - 1; volume input is not a bare boundary");
            const index label = AddLabel(data->labels, BoundaryLabelKind::Base, -1, name, base);
            int zones;
            CheckCGNS(cg_nzones(file.value, base, &zones));
            DNDS_check_throw_info(zones > 0, "bare-boundary CGNS base has no zones");
            for (int zone = 1; zone <= zones; ++zone)
                ReadZone(file.value, base, zone, dimension, label, data->labels, rows, data->globalSourceElements);
        }
        Canonicalize(data->labels, rows);
        data->bodies = SelectBodies(walls, data->labels, rows, physicalDimension, checkSelfIntersections, data->symmetry);
        if (data->symmetry)
            data->symmetry->selfIntersectionChecked = checkSelfIntersections;
        data->globalPrimitives = index(rows.size());
        Detail::NativeWallInput input;
        std::map<std::pair<index, Point>, index> bodyNodes;
        std::map<std::pair<index, index>, index> zoneNodes;
        for (const auto &row : rows)
        {
            const auto &r = row.record;
            if (r[6] != 0)
                continue;
            auto &cell = input.cells.emplace_back();
            cell.type = Elem::ElemType(r[5]);
            cell.labels = {-1, r[0], r[1], r[2], r[3], r[4]};
            const int width = cell.type == Elem::Quad4 ? 4 : physicalDimension;
            for (int j = 0; j < width; ++j)
            {
                const auto &point = row.sourcePoints[j];
                const index next = index(input.points.size());
                // Validation identifies exact seams within the selected body.
                // Unselected cells instead preserve their zone's node IDs.
                cell.nodes[j] = r[4] >= 0 ? bodyNodes.emplace(std::make_pair(r[4], point), next).first->second
                                          : zoneNodes.emplace(std::make_pair(data->labels[r[2]].parent, row.sourceNodes[j]), next).first->second;
                if (cell.nodes[j] == next)
                    input.points.push_back(point);
            }
        }
        DNDS_check_throw_info(index(input.cells.size()) == data->globalSourceElements, "incomplete source-cell mapping");
        return input;
    }

    Detail::NativeWallInput Detail::ReadWallSource(const std::string &path, const BoundaryCGNSOptions &options,
                                                   const std::shared_ptr<BoundaryGeometryData> &data)
    {
        return ReadSource(path, options.physicalDimension, options.walls, data, options.checkSelfIntersections, options.symmetry);
    }

    std::string Detail::WallMetadata(const BoundaryGeometryData &data)
    {
        return EncodeMetadata(data).dump();
    }

    BoundaryGeometry ReadBoundaryCGNSSerial(const std::string &path, int physicalDimension,
                                            const std::vector<BoundaryWallSelection> &walls, bool checkSelfIntersections)
    {
        auto data = std::make_shared<Detail::BoundaryGeometryData>();
        auto input = ReadSource(path, physicalDimension, walls, data, checkSelfIntersections);
        return Detail::BoundaryGeometryBuilder::Build(std::move(data), std::move(input), MPIInfo(MPI_COMM_SELF));
    }

    std::string Detail::EncodeWallMetadata(const BoundaryGeometry &geometry)
    {
        DNDS_check_throw_info(geometry.SupportsClassification(), "nearest-only patch union is not a wall archive");
        BoundaryGeometryData data;
        data.dimension = geometry.PhysicalDimension();
        data.globalPrimitives = geometry.GlobalPrimitiveCount();
        data.globalSourceElements = geometry.GlobalSourceElementCount();
        data.labels = geometry.Labels();
        data.bodies = geometry.Bodies();
        data.symmetry = geometry.Symmetry();
        data.selfIntersectionChecked = geometry.SelfIntersectionChecked();
        return EncodeMetadata(data).dump();
    }

    void Detail::DecodeWallMetadata(const std::string &text, BoundaryGeometryData &data, const BoundaryCGNSOptions &options)
    {
        const auto value = Json::parse(text);
        DNDS_check_throw_info(value.at("role") == "bare-wall" && value.at("version") == 1, "unsupported wall role/version");
        DecodeMetadata(value, data);
        DNDS_check_throw_info(!options.checkSelfIntersections || data.selfIntersectionChecked,
                              "wall archive lacks requested self-intersection validation; re-import CGNS");
        DNDS_check_throw_info(bool(data.symmetry) == bool(options.symmetry), "wall archive symmetry selection changed; re-import CGNS");
        if (data.symmetry)
        {
            const auto &a = *data.symmetry, &b = *options.symmetry;
            DNDS_check_throw_info(a.side == b.side && (a.point.array() == b.point.array()).all() &&
                                      (a.inward.array() == b.inward.array()).all() && a.tolerance == b.tolerance &&
                                      std::isfinite(a.maximumSeamOffset) && a.maximumSeamOffset >= 0 && a.maximumSeamOffset <= a.tolerance,
                                  "wall archive symmetry plane or tolerance changed; re-import CGNS");
        }
        DNDS_check_throw_info(data.dimension == options.physicalDimension && data.globalSourceElements > 0 &&
                                  data.globalPrimitives >= data.globalSourceElements && !data.labels.empty(),
                              "invalid wall metadata or dimension");
        std::set<index> selected;
        for (size_t i = 0; i < data.labels.size(); ++i)
        {
            const auto &label = data.labels[i];
            DNDS_check_throw_info(label.id == index(i) && !label.path.empty() && !label.name.empty() &&
                                      (i == 0 || data.labels[i - 1].path < label.path) && ((label.parent == -1) == (label.kind == BoundaryLabelKind::Base)) &&
                                      (label.parent == -1 ||
                                       (label.parent >= 0 && size_t(label.parent) < data.labels.size() && data.labels[label.parent].kind < label.kind)),
                                  "invalid wall label hierarchy");
        }
        for (const auto &wall : options.walls)
        {
            std::vector<index> ids;
            for (const auto &selector : wall.patches)
                ids.push_back(Resolve(selector, data.labels));
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            const auto it = std::find_if(data.bodies.begin(), data.bodies.end(), [&](const auto &body)
                                         { return body.id == wall.bodyId; });
            DNDS_check_throw_info(selected.insert(wall.bodyId).second && it != data.bodies.end() && wall.name == it->name &&
                                      ids == it->selectedLabels && !ids.empty() && it->components > 0 && it->primitives >= it->components &&
                                      it->primitives <= data.globalPrimitives && it->componentMeasure > 0 && std::isfinite(it->componentMeasure) &&
                                      it->orientation >= -1 && it->orientation <= 1 && (it->components > 1 || it->orientation != 0) &&
                                      (!it->convex || it->components == 1) && it->lower.allFinite() &&
                                      it->upper.allFinite() && (it->lower.array() <= it->upper.array()).all() && it->maximumRepresentationError >= 0 &&
                                      std::isfinite(it->maximumRepresentationError),
                                  "wall selection or catalog mismatch, regenerate wall archive");
        }
        DNDS_check_throw_info(selected.size() == data.bodies.size(), "wall body selection changed, regenerate wall archive");
    }

    std::string Detail::WallDescription(MPIInfo mpi, const std::string &path, const BoundaryCGNSOptions &options)
    {
        DNDS_check_throw_info(options.readerRank >= 0 && options.readerRank < mpi.size &&
                                  (options.physicalDimension == 2 || options.physicalDimension == 3) &&
                                  (options.distribution == BoundaryDistribution::Metis || options.distribution == BoundaryDistribution::Even || options.distribution == BoundaryDistribution::ReaderOwned),
                              "invalid boundary ingress options");
        Json value{{"path", path}, {"dimension", options.physicalDimension}, {"reader", options.readerRank}, {"checkSelfIntersections", options.checkSelfIntersections}, {"repartition", options.repartition}, {"distribution", int(options.distribution)}, {"walls", Json::array()}};
        if (options.symmetry)
        {
            const auto &s = *options.symmetry;
            DNDS_check_throw_info(s.side >= 0 && s.side < 2 * options.physicalDimension && s.point.allFinite() && s.inward.allFinite() &&
                                      std::isfinite(s.tolerance) && s.tolerance >= 0 && std::abs(s.inward.norm() - 1) < 1e-12,
                                  "invalid boundary symmetry plane");
            value["symmetry"] = {s.side, s.point.x(), s.point.y(), s.point.z(), s.inward.x(), s.inward.y(), s.inward.z(), s.tolerance};
        }
        for (const auto &wall : options.walls)
        {
            Json selected = Json::array();
            for (const auto &selector : wall.patches)
                selected.push_back({selector.id, selector.nameOrPath});
            value["walls"].push_back({wall.bodyId, wall.name, selected});
        }
        return value.dump();
    }

}
