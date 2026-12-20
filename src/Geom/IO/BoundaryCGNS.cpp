#include "BoundaryCGNS.hpp"
#include "Geom/Boundary/BoundaryGeometryData.hpp"
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <cgnslib.h>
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
                const Q::P1GeometryView face(type, coordinates.data(), 4);
                // Reuse the exact represented bilinear map and its universal
                // fan deviation bound. The separate projected-regularity status
                // is not an inside/outside claim about this boundary surface.
                const auto certificate = Q::CertifyBilinearFace(face, 0);
                const auto midpoint = face.FacePoint(tPoint::Zero()).Approximate();
                for (int axis = 0; axis < 3; ++axis)
                    center[axis] = midpoint.value[axis];
                error = Q::NonnegativeSumUpper(certificate.parameterDeviation.upper, midpoint.errorUpper);
                DNDS_check_throw_info(std::isfinite(error), "Quad4 representation error overflow");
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
            std::vector<Point> coordinates(size_t(nodes), Point{});
            int coordinateCount = 0;
            CheckCGNS(cg_ncoords(file, base, zone, &coordinateCount));
            DNDS_check_throw_info(coordinateCount == dimension, "bare-boundary CGNS requires Cartesian coordinate arrays matching PhysicalDimension");
            std::set<std::string> coordinateNames;
            for (int coordinate = 1; coordinate <= coordinateCount; ++coordinate)
            {
                DataType_t dataType;
                char name[33];
                CheckCGNS(cg_coord_info(file, base, zone, coordinate, &dataType, name));
                coordinateNames.insert(name);
            }
            const char *names[]{"CoordinateX", "CoordinateY", "CoordinateZ"};
            for (int axis = 0; axis < dimension; ++axis)
            {
                DNDS_check_throw_info(coordinateNames.count(names[axis]), "bare-boundary CGNS requires CoordinateX/Y/Z");
                std::vector<real> values(size_t(nodes), 0);
                const cgsize_t first = 1, last = sizes[0];
                CheckCGNS(cg_coord_read(file, base, zone, names[axis], RealDouble, &first, &last, values.data()));
                for (index node = 0; node < nodes; ++node)
                {
                    DNDS_check_throw_info(std::isfinite(values[size_t(node)]), "nonfinite bare-boundary coordinate");
                    coordinates[size_t(node)][axis] = values[size_t(node)];
                }
            }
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
                    AppendElement(rows, sourceElement, label, boundaryLabels[size_t(sourceElement - 1)],
                                  type == BAR_2 ? Elem::Line2 : type == TRI_3 ? Elem::Tri3
                                                                              : Elem::Quad4,
                                  points);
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

        BoundaryBody CheckBody(const BoundaryWallSelection &selection, std::vector<index> selected,
                               const std::vector<PrimitiveRow> &rows, int dimension)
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
            std::vector<std::array<index, 3>> faceVertices;
            for (const auto *face : faces)
            {
                std::array<index, 3> ids{};
                for (int node = 0; node < dimension; ++node)
                {
                    const auto point = GetPoint(*face, node);
                    ids[size_t(node)] = vertices.emplace(point, index(vertices.size())).first->second;
                    result.lower = result.lower.cwiseMin(EigenPoint(point));
                    result.upper = result.upper.cwiseMax(EigenPoint(point));
                }
                faceVertices.push_back(ids);
                result.maximumRepresentationError = std::max(result.maximumRepresentationError, face->error);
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
                    DNDS_check_throw_info(incoming[vertex] >= 0 && outgoing[vertex] >= 0, "selected wall line body is open");
                    join(incoming[vertex], outgoing[vertex]);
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
                    DNDS_check_throw_info(uses.size() == 2 && uses[0].second == -uses[1].second,
                                          "selected wall shell is open, nonmanifold or inconsistently oriented");
                    join(uses[0].first, uses[1].first);
                }
            }
            std::map<index, Q::OrientedBoundaryMeasure> measure;
            for (size_t face = 0; face < faces.size(); ++face)
            {
                const index component = root(index(face));
                auto entry = measure.try_emplace(component, dimension, result.lower);
                entry.first->second.Add(Q::P1GeometryView(dimension == 2 ? Elem::Line2 : Elem::Tri3,
                                                          faces[face]->coordinates.data(), dimension));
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
            result.componentMeasure = real(absoluteMeasure);
            DNDS_check_throw_info(std::isfinite(result.componentMeasure), "wall body measure overflow");
            return result;
        }

        std::vector<BoundaryBody> SelectBodies(const std::vector<BoundaryWallSelection> &selections,
                                               const std::vector<BoundaryLabel> &labels, std::vector<PrimitiveRow> &rows, int dimension)
        {
            std::set<index> bodyIds;
            std::vector<BoundaryBody> bodies;
            for (const auto &selection : selections)
            {
                DNDS_check_throw_info(selection.bodyId >= 0 && bodyIds.insert(selection.bodyId).second && !selection.name.empty() && !selection.patches.empty(),
                                      "wall body requires a unique nonnegative ID, name and explicit patch selection");
                std::vector<index> selected;
                for (const auto &selector : selection.patches)
                    selected.push_back(Resolve(selector, labels));
                std::sort(selected.begin(), selected.end());
                selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
                for (auto &row : rows)
                    for (index label : selected)
                        if (Descends(row.record[2], label, labels) || Descends(row.record[3], label, labels))
                        {
                            DNDS_check_throw_info(row.record[4] < 0 || row.record[4] == selection.bodyId,
                                                  "one boundary primitive selected for multiple wall bodies");
                            row.record[4] = selection.bodyId;
                        }
                bodies.push_back(CheckBody(selection, std::move(selected), rows, dimension));
            }
            std::sort(bodies.begin(), bodies.end(), [](const auto &a, const auto &b)
                      { return a.id < b.id; });
            return bodies;
        }

        Json EncodeMetadata(const BoundaryGeometry &geometry)
        {
            Json value{{"dimension", geometry.PhysicalDimension()}, {"primitives", geometry.GlobalPrimitiveCount()}, {"sourceElements", geometry.GlobalSourceElementCount()}, {"labels", Json::array()}, {"bodies", Json::array()}};
            for (const auto &label : geometry.Labels())
                value["labels"].push_back({label.id, label.parent, int(label.kind), label.name, label.path, label.base, label.zone,
                                           label.section, label.boundaryCondition, label.cgnsBoundaryType});
            for (const auto &body : geometry.Bodies())
                value["bodies"].push_back({body.id, body.name, body.selectedLabels, body.primitives, body.components, {body.lower.x(), body.lower.y(), body.lower.z()}, {body.upper.x(), body.upper.y(), body.upper.z()}, body.componentMeasure, body.maximumRepresentationError, body.orientation});
            return value;
        }
        void DecodeMetadata(const Json &value, Detail::BoundaryGeometryData &data)
        {
            data.dimension = value.at("dimension").get<int>();
            data.globalPrimitives = value.at("primitives").get<index>();
            data.globalSourceElements = value.at("sourceElements").get<index>();
            for (const auto &entry : value.at("labels"))
                data.labels.push_back({entry[0].get<index>(), entry[1].get<index>(), BoundaryLabelKind(entry[2].get<int>()),
                                       entry[3].get<std::string>(), entry[4].get<std::string>(), entry[5].get<int>(), entry[6].get<int>(),
                                       entry[7].get<int>(), entry[8].get<int>(), entry[9].get<int>()});
            for (const auto &entry : value.at("bodies"))
            {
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
                data.bodies.push_back(std::move(body));
            }
        }
    }

    BoundaryGeometry ReadBoundaryCGNSSerial(const std::string &path, int physicalDimension, const std::vector<BoundaryWallSelection> &walls)
    {
        DNDS_check_throw_info(physicalDimension == 2 || physicalDimension == 3, "bare-boundary PhysicalDimension must be 2 or 3");
        DNDS_check_throw_info(std::fegetround() == FE_TONEAREST, "boundary ingress requires round-to-nearest arithmetic");
        CGNSFile file;
        CheckCGNS(cg_open(path.c_str(), CG_MODE_READ, &file.value));
        auto data = std::make_shared<Detail::BoundaryGeometryData>();
        data->dimension = physicalDimension;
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
        data->bodies = SelectBodies(walls, data->labels, rows, physicalDimension);
        data->globalPrimitives = index(rows.size());
        data->records = Runtime::BuildArrayRows<index>(rows.size(), [](size_t)
                                                       { return 7; }, [&](size_t row, auto output)
                                                       { std::copy(rows[row].record.begin(), rows[row].record.end(), output.begin()); }, 7);
        const size_t width = size_t(3 * physicalDimension);
        data->coordinates = Runtime::BuildArrayRows<real>(rows.size(), [&](size_t)
                                                          { return width; }, [&](size_t row, auto output)
                                                          { std::copy_n(rows[row].coordinates.begin(), width, output.begin()); }, width);
        data->errors = Runtime::BuildArrayRows<real>(rows.size(), [](size_t)
                                                     { return 1; }, [&](size_t row, auto output)
                                                     { output[0] = rows[row].error; }, 1);
        return Detail::BoundaryGeometryBuilder::Publish(std::move(data));
    }

    BoundaryGeometry ReadBoundaryCGNS(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                      std::shared_ptr<Runtime::CommunicationContext> communication)
    {
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        auto context = std::make_shared<Runtime::CommunicationContext>(mpi.comm, checks);
        std::string control;
        context->LocalStage([&]
                            {
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(MPI_Comm_compare(mpi.comm, communication ? communication->Communicator() : context->Communicator(), &relation) == MPI_SUCCESS &&
                                      (relation == MPI_IDENT || relation == MPI_CONGRUENT), "boundary ingress context has different ranks/order");
            DNDS_check_throw_info(options.readerRank >= 0 && options.readerRank < mpi.size &&
                                      (options.physicalDimension == 2 || options.physicalDimension == 3) &&
                                      (options.distribution == BoundaryDistribution::Even || options.distribution == BoundaryDistribution::ReaderOwned),
                                  "invalid boundary ingress options");
            Json value{{"path", path}, {"dimension", options.physicalDimension}, {"reader", options.readerRank},
                       {"distribution", int(options.distribution)}, {"walls", Json::array()}};
            for (const auto &wall : options.walls)
            {
                Json selected = Json::array();
                for (const auto &selector : wall.patches)
                    selected.push_back({selector.id, selector.nameOrPath});
                value["walls"].push_back({wall.bodyId, wall.name, selected});
            }
            control = value.dump(); });
        Setup::AgreeControl(context, control);
        std::optional<BoundaryGeometry> serial;
        std::string metadata;
        context->LocalStage([&]
                            {
            if (mpi.rank == options.readerRank)
            {
                serial.emplace(ReadBoundaryCGNSSerial(path, options.physicalDimension, options.walls));
                metadata = EncodeMetadata(*serial).dump();
            } });
        uint64_t length = metadata.size();
        DNDS_check_throw_info(MPI::Bcast(&length, 1, MPI_UINT64_T, options.readerRank, context->Communicator()) == MPI_SUCCESS,
                              "boundary metadata length broadcast failed");
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(length <= uint64_t(INT_MAX), "boundary label metadata exceeds one MPI control message");
            metadata.resize(size_t(length)); });
        DNDS_check_throw_info(MPI::Bcast(metadata.data(), int(length), MPI_CHAR, options.readerRank, context->Communicator()) == MPI_SUCCESS,
                              "boundary metadata broadcast failed");
        std::shared_ptr<Detail::BoundaryGeometryData> data;
        Runtime::Array<index> records;
        Runtime::Array<real> coordinates, errors;
        std::vector<std::vector<index>> destinations;
        context->LocalStage([&]
                            {
            data = std::make_shared<Detail::BoundaryGeometryData>();
            DecodeMetadata(Json::parse(metadata), *data);
            data->distribution = context;
            records = serial ? serial->Records() : Runtime::Array<index>(Runtime::RowLayout::Dense(0, 7));
            coordinates = serial ? serial->Coordinates() : Runtime::Array<real>(Runtime::RowLayout::Dense(0, size_t(3 * options.physicalDimension)));
            errors = serial ? serial->RepresentationErrors() : Runtime::Array<real>(Runtime::RowLayout::Dense(0, 1));
            destinations.resize(size_t(mpi.size));
            if (serial)
            {
                index begin = 0;
                for (int peer = 0; peer < mpi.size; ++peer)
                {
                    const index count = options.distribution == BoundaryDistribution::ReaderOwned ?
                                            (peer == options.readerRank ? serial->Size() : 0) :
                                            serial->Size() / mpi.size + (peer < serial->Size() % mpi.size);
                    auto &rows = destinations[size_t(peer)];
                    rows.resize(size_t(count));
                    std::iota(rows.begin(), rows.end(), begin);
                    begin += count;
                }
                DNDS_check_throw_info(begin == serial->Size(), "boundary partition does not cover primitive rows");
            } });
        const auto route = Runtime::SparseBatchExchange::Build(context, records.RowCount(), std::move(destinations));
        data->records = route.Exchange(records);
        data->coordinates = route.Exchange(coordinates);
        data->errors = route.Exchange(errors);
        std::optional<BoundaryGeometry> result;
        context->LocalStage([&]
                            { result.emplace(Detail::BoundaryGeometryBuilder::Publish(std::move(data))); });
        return std::move(*result);
    }
}
