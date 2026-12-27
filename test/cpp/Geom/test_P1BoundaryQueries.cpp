#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include "Geom/Boundary/NearestCandidates.hpp"
#include "Geom/Spatial/BoundingBoxTree.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <optional>
#include <set>

namespace G = DNDS::Geom;
namespace E = DNDS::Geom::Elem;
namespace Q = DNDS::Geom::ElementsGeometry;
using Rational = boost::multiprecision::cpp_rational;

namespace
{
    G::tSmallCoords Coordinates(const std::vector<G::tPoint> &points)
    {
        G::tSmallCoords result(3, points.size());
        for (size_t node = 0; node < points.size(); ++node)
            result.col(DNDS::index(node)) = points[node];
        return result;
    }
    Q::PreparedBoundarySimplex Simplex(const std::vector<G::tPoint> &points)
    {
        const auto coordinates = Coordinates(points);
        return Q::PreparedBoundarySimplex::Prepare(Q::P1GeometryView(points.size() == 2 ? E::Line2 : E::Tri3,
                                                                     coordinates.data(), DNDS::index(points.size())));
    }
    std::vector<Q::PreparedBoundarySimplex> Polygon(const std::vector<G::tPoint> &vertices, bool reverse)
    {
        std::vector<Q::PreparedBoundarySimplex> result;
        for (size_t i = 0; i < vertices.size(); ++i)
        {
            std::vector<G::tPoint> points{vertices[i], vertices[(i + 1) % vertices.size()]};
            if (reverse)
                std::reverse(points.begin(), points.end());
            result.push_back(Simplex(points));
        }
        return result;
    }
    std::vector<Q::PreparedBoundarySimplex> Cube(double lower, double upper, bool reverse, bool alternateDiagonal = false)
    {
        std::vector<Q::PreparedBoundarySimplex> result;
        for (int axis = 0; axis < 3; ++axis)
            for (int side = 0; side < 2; ++side)
            {
                std::array<G::tPoint, 4> vertices;
                for (unsigned corner = 0; corner < 4; ++corner)
                {
                    vertices[corner] = G::tPoint::Constant(lower);
                    vertices[corner][axis] = side ? upper : lower;
                    vertices[corner][(axis + 1) % 3] = corner == 1 || corner == 2 ? upper : lower;
                    vertices[corner][(axis + 2) % 3] = corner >= 2 ? upper : lower;
                }
                const std::array<std::array<int, 3>, 2> triangles = alternateDiagonal
                                                                        ? std::array<std::array<int, 3>, 2>{{{0, 1, 3}, {1, 2, 3}}}
                                                                        : std::array<std::array<int, 3>, 2>{{{0, 1, 2}, {0, 2, 3}}};
                for (const auto &triangle : triangles)
                {
                    std::vector<G::tPoint> points{vertices[triangle[0]], vertices[triangle[1]], vertices[triangle[2]]};
                    if (reverse != bool(side))
                        std::reverse(points.begin(), points.end());
                    result.push_back(Simplex(points));
                }
            }
        return result;
    }
    std::vector<Q::PreparedBoundarySimplex> Tetrahedron(bool reverse)
    {
        const std::array<G::tPoint, 4> vertices{{{0, 0, 0}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2}}};
        std::vector<Q::PreparedBoundarySimplex> result;
        for (const std::array<int, 3> triangle : {std::array<int, 3>{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}})
        {
            std::vector<G::tPoint> points{vertices[triangle[0]], vertices[triangle[1]], vertices[triangle[2]]};
            if (reverse)
                std::reverse(points.begin(), points.end());
            result.push_back(Simplex(points));
        }
        return result;
    }
    void CheckParity(const std::vector<Q::PreparedBoundarySimplex> &surface, const G::tPoint &point,
                     int dimension, bool expectedInside, bool expectedBoundary)
    {
        for (unsigned axis = 0; axis < unsigned(dimension); ++axis)
        {
            INFO("point=", point.transpose(), ", axis=", axis);
            bool boundary = false, odd = false;
            for (const auto &primitive : surface)
            {
                const auto contribution = primitive.RayParity(point, dimension, axis);
                boundary = boundary || contribution.originOnSurface;
                odd = odd != contribution.crosses;
                if (contribution.originOnSurface)
                    CHECK_FALSE(contribution.crosses);
            }
            CHECK(boundary == expectedBoundary);
            if (!boundary)
                CHECK(odd == expectedInside);
        }
    }
    void CheckNearest(const Q::PreparedBoundarySimplex &simplex, const Q::GeometryPoint &query,
                      const std::string &point, const std::string &squared, int feature)
    {
        const auto witness = simplex.ClosestPoint(query);
        CHECK(witness.Point().CanonicalEncoding() == point);
        CHECK(witness.FeatureDimension() == feature);
        const Rational exact(squared);
        const auto squareBounds = witness.SquaredDistance(), distanceBounds = witness.Distance();
        CHECK(Rational(squareBounds.lower) <= exact);
        CHECK(Rational(squareBounds.upper) >= exact);
        CHECK(Rational(distanceBounds.lower) * Rational(distanceBounds.lower) <= exact);
        CHECK(Rational(distanceBounds.upper) * Rational(distanceBounds.upper) >= exact);
        double lowerSum = 0, upperSum = 0;
        const auto weights = witness.BarycentricWeights();
        for (int node = 0; node < 3; ++node)
        {
            CHECK(weights[size_t(node)].lower >= 0);
            CHECK(weights[size_t(node)].upper <= 1);
            lowerSum += weights[size_t(node)].lower;
            upperSum += weights[size_t(node)].upper;
            if (node >= witness.Nodes())
                CHECK(weights[size_t(node)].upper == 0);
        }
        CHECK(lowerSum <= 1 + 1e-15);
        CHECK(upperSum >= 1 - 1e-15);
    }
}

TEST_CASE("Boundary parity rays use deterministic ownership on closed polygons")
{
    const std::vector<G::tPoint> square{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0}};
    for (bool reverse : {false, true})
    {
        const auto surface = Polygon(square, reverse);
        for (int i = -2; i <= 6; ++i)
            for (int j = -2; j <= 6; ++j)
            {
                const double x = .5 * i, y = .5 * j;
                const bool bounded = x >= 0 && x <= 2 && y >= 0 && y <= 2;
                const bool boundary = bounded && (x == 0 || x == 2 || y == 0 || y == 2);
                CheckParity(surface, {x, y, 0}, 2, bounded && !boundary, boundary);
            }
        const auto concave = Polygon({{0, 0, 0}, {3, 0, 0}, {3, 1, 0}, {1, 1, 0}, {1, 3, 0}, {0, 3, 0}}, reverse);
        for (const auto &point : std::vector<G::tPoint>{{.5, .5, 0}, {2, .5, 0}, {.5, 2, 0}})
            CheckParity(concave, point, 2, true, false);
        for (const auto &point : std::vector<G::tPoint>{{2, 2, 0}, {-1, 1, 0}, {1, 4, 0}, {-1, 0, 0}, {3, 4, 0}})
            CheckParity(concave, point, 2, false, false);
        CheckParity(concave, {1, 1, 0}, 2, false, true);
        auto nested = Polygon({{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}}, reverse);
        const auto inner = Polygon({{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}, !reverse);
        nested.insert(nested.end(), inner.begin(), inner.end());
        CheckParity(nested, {0, 0, 0}, 2, false, false);
        CheckParity(nested, {1.5, 0, 0}, 2, true, false);
        auto disconnected = surface;
        const auto second = Polygon({{4, 0, 0}, {6, 0, 0}, {6, 2, 0}, {4, 2, 0}}, !reverse);
        disconnected.insert(disconnected.end(), second.begin(), second.end());
        CheckParity(disconnected, {5, 1, 0}, 2, true, false);
        CheckParity(disconnected, {3, 1, 0}, 2, false, false);
    }
}

TEST_CASE("Boundary parity rays preserve polyhedron sign at shared edges vertices and tangencies")
{
    for (bool reverse : {false, true})
        for (bool alternate : {false, true})
        {
            const auto cube = Cube(0, 2, reverse, alternate);
            const auto tetrahedron = Tetrahedron(reverse);
            for (int i = -1; i <= 5; ++i)
                for (int j = -1; j <= 5; ++j)
                    for (int k = -1; k <= 5; ++k)
                    {
                        const G::tPoint point(.5 * i, .5 * j, .5 * k);
                        const bool box = (point.array() >= 0).all() && (point.array() <= 2).all();
                        const bool boxBoundary = box && ((point.array() == 0).any() || (point.array() == 2).any());
                        CheckParity(cube, point, 3, box && !boxBoundary, boxBoundary);
                        const bool tetra = (point.array() >= 0).all() && point.sum() <= 2;
                        const bool tetraBoundary = tetra && ((point.array() == 0).any() || point.sum() == 2);
                        CheckParity(tetrahedron, point, 3, tetra && !tetraBoundary, tetraBoundary);
                    }
            auto nested = Cube(-2, 2, reverse, alternate);
            const auto inner = Cube(-1, 1, reverse, !alternate);
            nested.insert(nested.end(), inner.begin(), inner.end());
            CheckParity(nested, {0, 0, 0}, 3, false, false);
            CheckParity(nested, {1.5, 0, 0}, 3, true, false);
            CheckParity(nested, {-3, 1, 1}, 3, false, false);
            auto disconnected = cube;
            const auto second = Cube(4, 6, !reverse, alternate);
            disconnected.insert(disconnected.end(), second.begin(), second.end());
            CheckParity(disconnected, {5, 5, 5}, 3, true, false);
            CheckParity(disconnected, {3, 3, 3}, 3, false, false);
        }
    // Exact non-binary query coordinates remain exact through ray dispatch.
    const auto simplex = Simplex({{2, 0, 0}, {0, 2, 0}, {0, 0, 2}});
    const auto rationalPoint = Q::GeometryPoint::FromCanonicalEncoding("1/3\n1/5\n1/7\n");
    for (unsigned axis = 0; axis < 3; ++axis)
    {
        const auto result = simplex.RayParity(rationalPoint, 3, axis);
        CHECK_FALSE(result.originOnSurface);
        CHECK(result.crosses);
    }
    CheckParity(Cube(1e12, 1e12 + 2, false), G::tPoint::Constant(1e12 + 1), 3, true, false);
    CheckParity(Cube(0, 1e-200, false), G::tPoint::Constant(5e-201), 3, true, false);
}

TEST_CASE("Closed finite segments distinguish terminal wall contacts, blockers and coplanar overlap")
{
    using Hit = Q::BoundarySegmentContact;
    const auto point = [](double x, double y, double z = 0.)
    { return Q::GeometryPoint::FromCoordinates({x, y, z}); };
    const auto edge = Simplex({{0, 0, 0}, {1, 0, 0}});
    CHECK(edge.OrientedSide(point(0, -1)) == 1);
    CHECK(edge.Segment(point(.5, 1), point(.5, 0)) == Hit::End);
    CHECK(edge.Segment(point(.5, 0), point(.5, -1)) == Hit::Start);
    CHECK(edge.Segment(point(1, 1), point(1, -1)) == Hit::Interior);
    CHECK(edge.Segment(point(-1, 0), point(.5, 0)) == Hit::Overlap);
    CHECK(edge.Segment(point(-1, 0), point(0, 0)) == Hit::End);
    const auto tri = Simplex({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
    CHECK(tri.OrientedSide(point(-1, 0, 2)) == 1);
    CHECK(tri.Segment(point(.25, .25, 1), point(.25, .25, -1)) == Hit::Interior);
    CHECK(tri.Segment(point(.25, .25, 1), point(.25, .25, .01)) == Hit::None);
    CHECK(tri.Segment(point(.25, .75), point(1, 1)) == Hit::Start);
    CHECK(tri.Segment(point(1, 0), point(0, 1)) == Hit::Overlap);
    CHECK(tri.Segment(point(-1, 1), point(1, -1)) == Hit::Interior);
    CHECK(tri.Segment(point(1, 1, 1), point(1, 1, -1)) == Hit::None);
}

TEST_CASE("Nearest pruning retains all exact ties and closed radius contacts")
{
    auto shell = Cube(-1, 1, false);
    shell.push_back(Simplex({{2, 0, 0}, {2, 0, 1}}));
    for (double y : {0., .1, std::nextafter(1., 0.), 1., std::nextafter(1., 2.), 3.})
        for (double x : {-1.5, -1., -.1, 0., .2, 1., 1.5})
        {
            const auto query = Q::GeometryPoint::FromCoordinates({x, y, y});
            for (double radius : {0., std::nextafter(1., 0.), 1., 4.})
            {
                G::NearestCandidates candidates(query, radius);
                std::set<size_t> expected, actual;
                std::optional<Q::BoundaryClosestWitness> best;
                for (size_t i = 0; i < shell.size(); ++i)
                {
                    const auto &facet = shell[i];
                    const auto hit = facet.ClosestPoint(query);
                    CHECK(facet.SquaredDistanceLower(query.Bounds().Expanded(.01)) <= hit.SquaredDistance().upper);
                    candidates.Add(DNDS::index(i), facet);
                    if (!hit.WithinDistance(radius))
                        continue;
                    if (!best || hit.CompareDistance(*best) < 0)
                    {
                        best = hit;
                        expected.clear();
                    }
                    if (!hit.CompareDistance(*best))
                        expected.insert(i);
                }
                uint64_t tests = 0;
                for (const auto &entry : candidates.Closest([&](DNDS::index i) -> const auto &
                                                            { return shell[i]; }, tests))
                    actual.insert(entry.first);
                CHECK(actual == expected);
                if (x == 0. && y == 0. && radius == 4.)
                {
                    CHECK(actual.size() == 12);
                    CHECK(tests == 12);
                }
            }
        }
}

TEST_CASE("Exact nearest witnesses clamp to line and triangle features")
{
    const auto point = [](const G::tPoint &value)
    { return Q::GeometryPoint::FromCoordinates(value); };
    auto coordinates = Coordinates({{0, 0, 0}, {2, 0, 0}});
    const auto line = Q::PreparedBoundarySimplex::Prepare(Q::P1GeometryView(E::Line2, coordinates.data(), 2));
    coordinates.setZero(); // Prepared exact geometry owns the original values.
    CheckNearest(line, point({1, 2, 3}), "1\n0\n0\n", "13", 1);
    CheckNearest(line, point({-1, 1, 0}), "0\n0\n0\n", "2", 0);
    CheckNearest(line, point({3, 0, 0}), "2\n0\n0\n", "1", 0);
    CheckNearest(Simplex({{0, 0, 1}, {0, 0, 3}}), point({0, 1, 2}), "0\n0\n2\n", "1", 1);
    CheckNearest(Simplex({{0, 0, 0}, {3, 1, 0}}), point({1, 1, 0}), "6/5\n2/5\n0\n", "2/5", 1);
    const auto triangle = Simplex({{0, 0, 0}, {2, 0, 0}, {0, 2, 0}});
    CheckNearest(triangle, point({.5, .5, 3}), "1/2\n1/2\n0\n", "9", 2);
    CheckNearest(triangle, point({2, 2, 1}), "1\n1\n0\n", "3", 1);
    CheckNearest(triangle, point({-1, -1, 2}), "0\n0\n0\n", "6", 0);
    CheckNearest(triangle, Q::GeometryPoint::FromCanonicalEncoding("1/3\n1/5\n1/7\n"), "1/3\n1/5\n0\n", "1/49", 2);
    const auto tilted = Simplex({{0, 0, 0}, {2, 0, 2}, {0, 2, 2}});
    CheckNearest(tilted, point({1, 1, 0}), "1/3\n1/3\n2/3\n", "4/3", 2);
    CheckNearest(tilted, point({3, 3, 0}), "1\n1\n2\n", "12", 1);
    const auto first = triangle.ClosestPoint(G::tPoint(.5, .5, 3));
    const auto reverse = Simplex({{0, 2, 0}, {2, 0, 0}, {0, 0, 0}}).ClosestPoint(G::tPoint(.5, .5, 3));
    CHECK(first.CompareDistance(reverse) == 0);
    CHECK(first.Point().CanonicalEncoding() == reverse.Point().CanonicalEncoding());

    // The two squared intervals overlap at 1, but exact ordering is strict.
    const auto origin = G::tPoint::Zero().eval();
    const auto near = Simplex({{1, 0, 0}, {1, 1, 0}}).ClosestPoint(origin);
    const double tiny = std::ldexp(1., -600);
    const auto far = Simplex({{1, 0, tiny}, {1, 1, tiny}}).ClosestPoint(origin);
    CHECK(near.SquaredDistance().upper >= far.SquaredDistance().lower);
    CHECK(near.CompareDistance(far) == -1);
    CHECK(far.CompareDistance(near) == 1);
    CHECK(far.CompareDistance(far) == 0);
    CHECK(near.WithinDistance(1));
    CHECK_FALSE(far.WithinDistance(1));
    CHECK(line.ClosestPoint(G::tPoint(1, 0, 0)).WithinDistance(0));
    CHECK_FALSE(near.WithinDistance(0));
    CHECK_THROWS(near.WithinDistance(-1));
    CHECK_THROWS(near.WithinDistance(std::numeric_limits<double>::quiet_NaN()));
    CHECK_THROWS(near.WithinDistance(std::numeric_limits<double>::infinity()));
}

TEST_CASE("Boundary primitives reject unsupported and degenerate geometry without losing prepared values")
{
    CHECK(Q::BoundaryCapabilities(E::Line2).closestPoint);
    CHECK(Q::BoundaryCapabilities(E::Line2).parityDimension == 2);
    CHECK(Q::BoundaryCapabilities(E::Tri3).parityDimension == 3);
    CHECK_FALSE(Q::BoundaryCapabilities(E::Quad4).closestPoint);
    CHECK_FALSE(Q::BoundaryCapabilities(E::Line3).closestPoint);
    CHECK_THROWS(Q::BoundaryCapabilities(E::UnknownElem));
    CHECK_THROWS(Simplex({{0, 0, 0}, {0, 0, 0}}));
    CHECK_THROWS(Simplex({{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}));
    auto quad = Coordinates({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}});
    CHECK_THROWS(Q::PreparedBoundarySimplex::Prepare(Q::P1GeometryView(E::Quad4, quad.data(), 4)));
    CHECK_THROWS(Q::PreparedBoundarySimplex::Prepare(Q::P1GeometryView(E::Line3, quad.data(), 3)));
    const auto line = Simplex({{0, 0, 0}, {1, 0, 0}});
    CHECK_THROWS(line.RayParity(G::tPoint(0, 1, 0), 3));
    CHECK_THROWS(line.RayParity(G::tPoint(0, 1, 0), 2, 2));
    CHECK_THROWS(line.RayParity(G::tPoint(0, 1, 0), 2, 0, 0));
    CHECK_THROWS(line.RayParity(G::tPoint(0, 1, 1), 2));
    CHECK_THROWS(Simplex({{0, 0, 1}, {1, 0, 1}}).RayParity(G::tPoint(0, 1, 0), 2));
    CHECK_THROWS(line.ClosestPoint(G::tPoint::Constant(std::numeric_limits<double>::quiet_NaN())));
    CHECK_THROWS(line.RayParity(G::tPoint::Constant(std::numeric_limits<double>::infinity()), 2));
    auto mutableLine = Coordinates({{0, 0, 0}, {1, 0, 0}});
    const Q::P1GeometryView borrowed(E::Line2, mutableLine.data(), 2);
    mutableLine(0, 0) = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(Q::PreparedBoundarySimplex::Prepare(borrowed));
}

TEST_CASE("Boundary parity supports both signed ray directions")
{
    const auto wall = Simplex({{0, -1, 0}, {0, 1, 0}});
    CHECK(wall.RayParity(G::tPoint(-1, 0, 0), 2, 0, 1).crosses);
    CHECK_FALSE(wall.RayParity(G::tPoint(-1, 0, 0), 2, 0, -1).crosses);
    CHECK(wall.RayParity(G::tPoint(1, 0, 0), 2, 0, -1).crosses);
    CHECK_FALSE(wall.RayParity(G::tPoint(1, 0, 0), 2, 0, 1).crosses);
    CHECK(wall.RayParity(G::tPoint(0, 0, 0), 2, 0, -1).originOnSurface);
    const auto triangle = Simplex({{0, -1, -1}, {0, 1, -1}, {0, 0, 1}});
    CHECK(triangle.RayParity(G::tPoint(1, 0, 0), 3, 0, -1).crosses);
    CHECK_FALSE(triangle.RayParity(G::tPoint(1, 0, 0), 3, 0, 1).crosses);
}

TEST_CASE("Contact-box diameters enclose exact lengths including underflow")
{
    CHECK(Q::QueryBox{{0, 0, 0}, {3, 4, 0}}.DiameterUpper() == 5);
    CHECK(Q::QueryBox{{1, 2, 3}, {1, 2, 3}}.DiameterUpper() == 0);
    const double tiny = std::ldexp(1., -600);
    const double radius = Q::QueryBox{{0, 0, 0}, {tiny, tiny, tiny}}.DiameterUpper();
    CHECK(std::isfinite(radius));
    CHECK(Rational(radius) * Rational(radius) >= 3 * Rational(tiny) * Rational(tiny));
    CHECK_THROWS(Q::QueryBox{{1, 0, 0}, {0, 0, 0}}.DiameterUpper());
    CHECK_THROWS(Q::QueryBox{G::tPoint::Constant(std::numeric_limits<double>::quiet_NaN()), G::tPoint::Zero()}.DiameterUpper());
}

TEST_CASE("Inclusive candidate box queries agree across native and CGAL indices")
{
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double next = std::nextafter(1., 2.);
    const std::vector<G::SpatialBox> boxes{
        {{0, 0, 0}, {1, 1, 1}}, {{1, 0, 0}, {2, 1, 1}}, {{1, 1, 1}, {1, 1, 1}}, {{0, 0, 0}, {0, 1, 1}}, {{next, 0, 0}, {2, 1, 1}}, {{0, 0, 0}, {tiny, tiny, tiny}}};
    const std::vector<G::SpatialBox> queries{
        {{1, 0, 0}, {1, 1, 1}}, {{1, 1, 1}, {1, 1, 1}}, {{0, 0, 0}, {0, 0, 0}}, {{tiny, tiny, tiny}, {tiny, tiny, tiny}}, {{-2, -2, -2}, {-1, -1, -1}}, {{next, 0, 0}, {next, 1, 1}}};
    for (const auto backend : {G::BoundingBoxBackend::Native, G::BoundingBoxBackend::CGAL})
    {
        G::BoundingBoxTree tree(boxes, backend);
        for (const auto &query : queries)
        {
            std::set<DNDS::index> expected, actual;
            for (size_t i = 0; i < boxes.size(); ++i)
            {
                bool hit = true;
                for (int axis = 0; axis < 3; ++axis)
                    hit = hit && boxes[i].lower[axis] <= query.upper[axis] && query.lower[axis] <= boxes[i].upper[axis];
                if (hit)
                    expected.insert(DNDS::index(i));
            }
            tree.QueryBox(query, [&](DNDS::index row)
                          { CHECK(actual.insert(row).second); });
            CHECK(actual == expected);
        }
        CHECK_THROWS(tree.QueryBox({{1, 0, 0}, {0, 1, 1}}, [](DNDS::index) {}));
        CHECK_THROWS(tree.QueryBox({{0, 0, 0}, {std::numeric_limits<double>::infinity(), 1, 1}}, [](DNDS::index) {}));
        CHECK_THROWS(tree.QueryBox(queries.front(), [](DNDS::index)
                                   { throw std::runtime_error("visitor failure"); }));
        G::BoundingBoxTree empty({}, backend);
        empty.QueryBox(queries.front(), [](DNDS::index)
                       { FAIL("empty tree visited a primitive"); });
        std::set<DNDS::index> retained;
        tree.QueryBox(queries.front(), [&](DNDS::index row)
                      {
            retained.insert(row);
            tree = G::BoundingBoxTree({}, backend); });
        CHECK((retained == std::set<DNDS::index>{0, 1, 2}));
    }
}
