#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include "Geom/Elements/Geometry/QuadFaceApproximation.hpp"
#include "Geom/Elements/Geometry/MappedP1Geometry.hpp"
#include "Geom/Elements/Geometry/P1VolumeCoverage.hpp"
#include <numeric>
#include <set>
#include <boost/multiprecision/cpp_int.hpp>

namespace G = DNDS::Geom;
namespace E = DNDS::Geom::Elem;
namespace Q = DNDS::Geom::ElementsGeometry;

static G::tSmallCoords Coordinates(std::initializer_list<G::tPoint> points)
{
    G::tSmallCoords result(3, points.size());
    DNDS::index column = 0;
    for (const auto &point : points)
        result.col(column++) = point;
    return result;
}

TEST_CASE("Filtered simplex contact agrees with volume clipping on closed spatial boxes")
{
    const auto nodes = Coordinates({{0, 0, 1}, {1, 0, 0}, {0, 1, 0}, {1, 1, 1}});
    for (const auto type : {E::Tri3, E::Tet4})
    {
        const auto simplex = Q::PreparedSimplex::Prepare(Q::P1GeometryView(type, nodes.data(), type == E::Tri3 ? 3 : 4));
        REQUIRE(simplex.ValidateGeometry() == Q::QueryStatus::Inside);
        for (double x : {-.5, -.25, 0., .25, .5, .75, 1.})
            for (double y : {-.25, 0., .25, .75})
                for (double z : {-.25, 0., .25, .5, .75, std::nextafter(.75, 1.), 1.})
                    for (double side : {0., .25})
                    {
                        const Q::QueryBox box{{x, y, z}, {x + side, y + side, z + side}};
                        CHECK(simplex.HasBoxContact(box) == simplex.ClipCellBox(box).HasContact());
                    }
    }
}

TEST_CASE("Scaled translated prism caps have an exact inverse and unchanged regularity budget")
{
    for (double scale : {.75, 1., 1.25})
    {
        auto nodes = E::GetStandardCoord(E::Prism6);
        for (int i = 3; i < 6; ++i)
        {
            nodes(0, i) = scale * nodes(0, i) + .25;
            nodes(1, i) = scale * nodes(1, i) - .125;
        }
        const Q::P1GeometryView cell(E::Prism6, nodes.data(), 6);
        const auto prism = Q::MappedP1Geometry::Prepare(cell);
        const double k = 5 * std::abs(scale - 1) / (3 * (scale + 1));
        CHECK(prism.Certificate().relativeJacobianDeviation.Contains(k));
        if (scale != 1)
            CHECK(Q::MappedP1Geometry::Prepare(cell, k * .99).Certificate().status == Q::QueryStatus::Uncertain);
        for (double u : {0., .125, .75})
            for (double z : {-1., -.5, 0., .5, 1.})
            {
                const G::tPoint site{u, .25, z};
                const auto point = prism.ReferencePoint(site);
                const auto found = prism.PointCell(point, 0, 0);
                CHECK(found.status == ((u == 0 || u == .75 || std::abs(z) == 1) ? Q::QueryStatus::Boundary : Q::QueryStatus::Inside));
                CHECK(found.inverseIterations == 0);
                for (int d = 0; d < 3; ++d)
                    CHECK(found.referenceBounds[d].Contains(site[d]));
            }
        const auto outside = Q::GeometryPoint::FromCoordinates({.9, .8, .125});
        CHECK(prism.PointCell(outside, 0, 0).status == Q::QueryStatus::Outside);
    }
}

TEST_CASE("Exact boundary measures preserve translated and tiny represented geometry")
{
    auto edge = Coordinates({{0, 0, 3}, {0, 0, 5}});
    auto triangle = Coordinates({{0, 0, 3}, {2, 0, 3}, {0, 2, 3}});
    CHECK(Q::SurfaceSimplexMeasure(Q::P1GeometryView(E::Line2, edge.data(), 2)).lower == 2);
    CHECK(Q::SurfaceSimplexMeasure(Q::P1GeometryView(E::Tri3, triangle.data(), 3)).upper == 2);
    for (double offset : {0., 1e12})
    {
        const std::array<G::tPoint, 4> square{{{offset, offset, 0}, {offset + 2, offset, 0}, {offset + 2, offset + 2, 0}, {offset, offset + 2, 0}}};
        for (int orientation : {-1, 1})
        {
            Q::OrientedBoundaryMeasure measure(2);
            for (int i = 0; i < 4; ++i)
            {
                auto line = Coordinates({square[i], square[(i + 1) % 4]});
                if (orientation < 0)
                    line.col(0).swap(line.col(1));
                measure.Add(Q::P1GeometryView(E::Line2, line.data(), 2));
            }
            CHECK(measure.Sign() == orientation);
            CHECK(measure.Measure().lower == 4 * orientation);
            CHECK(measure.Measure().upper == 4 * orientation);
            CHECK(measure.AbsoluteMeasure().upper == 4);
        }
    }
    triangle *= 1e-110;
    const auto tiny = Q::SurfaceSimplexMeasure(Q::P1GeometryView(E::Tri3, triangle.data(), 3));
    CHECK(tiny.lower >= 0);
    CHECK(tiny.upper > 0);
    using Rational = boost::multiprecision::cpp_rational;
    const Rational edgeLength(triangle(0, 1));
    const Rational exactArea = edgeLength * edgeLength / 2;
    CHECK(Rational(tiny.lower) <= exactArea);
    CHECK(Rational(tiny.upper) >= exactArea);
    Q::OrientedBoundaryMeasure volume(3);
    volume.Add(Q::P1GeometryView(E::Tri3, triangle.data(), 3));
    CHECK(volume.Sign() == 1);
    CHECK(volume.Measure().lower == 0);
    CHECK(volume.Measure().upper == std::numeric_limits<double>::denorm_min());
    triangle.col(0).swap(triangle.col(1));
    volume.Add(Q::P1GeometryView(E::Tri3, triangle.data(), 3));
    CHECK(volume.Sign() == 0);
    CHECK(volume.AbsoluteMeasure().upper == 0);
    CHECK_THROWS(Q::OrientedBoundaryMeasure(1));
    CHECK_THROWS(Q::OrientedBoundaryMeasure(2, {0, 0, 1}));
    CHECK_THROWS(Q::OrientedBoundaryMeasure(2).Add(Q::P1GeometryView(E::Tri3, triangle.data(), 3)));
}

TEST_CASE("Bilinear face fans have certified error and orientation-independent shared geometry")
{
    // Independent analytic graph F(u,v)=(u,v,u*v). The center fan has
    // error 1/4 at (1/2,1/2); its refinement error is exactly 1/(4*n*n).
    auto coordinates = Coordinates({{-1, -1, 1}, {1, -1, -1}, {1, 1, 1}, {-1, 1, -1}});
    const Q::P1GeometryView face(E::Quad4, coordinates.data(), 4);
    for (unsigned level = 0; level <= 3; ++level)
    {
        const auto certificate = Q::CertifyBilinearFace(face, level);
        CHECK(certificate.status == Q::QueryStatus::Inside);
        CHECK(certificate.parameterDeviation.lower == std::ldexp(.25, -2 * int(level)));
        CHECK(certificate.parameterDeviation.upper == certificate.parameterDeviation.lower);
        CHECK(certificate.minimumProjectedJacobian.lower == 1);
        CHECK(certificate.minimumProjectedJacobian.upper == 1);
    }
    const auto prepared = Q::QuadFaceApproximation::Prepare(face, {.02, 8, 4096});
    CHECK(prepared.Certificate().status == Q::QueryStatus::Inside);
    CHECK(prepared.Level() == 2);
    CHECK(prepared.Triangles().size() == 64);
    CHECK(prepared.Vertices().size() == 41);
    for (size_t node = 0; node < prepared.Vertices().size(); ++node)
    {
        const auto ref = prepared.ReferenceVertices()[node];
        const auto point = prepared.Vertices()[node].Approximate();
        CHECK(point.errorUpper == 0);
        CHECK(point.value == G::tPoint(ref[0], ref[1], ref[0] * ref[1]));
    }
    auto triangles = [](const Q::QuadFaceApproximation &surface)
    {
        std::set<std::array<std::string, 3>> keys;
        for (const auto &triangle : surface.Triangles())
        {
            std::array<std::string, 3> key;
            for (size_t vertex = 0; vertex < 3; ++vertex)
                key[vertex] = surface.Vertices().at(triangle[vertex]).CanonicalEncoding();
            std::sort(key.begin(), key.end());
            CHECK(keys.insert(key).second);
        }
        return keys;
    };
    const auto expected = triangles(prepared);
    for (int reverse : {-1, 1})
        for (int shift = 0; shift < 4; ++shift)
        {
            G::tSmallCoords reordered(3, 4);
            for (int node = 0; node < 4; ++node)
                reordered.col(node) = coordinates.col((shift + reverse * node + 4) % 4);
            const auto other = Q::QuadFaceApproximation::Prepare(Q::P1GeometryView(E::Quad4, reordered.data(), 4), {.02, 8, 4096});
            CHECK(other.Certificate().status == Q::QueryStatus::Inside);
            CHECK(other.Certificate().parameterDeviation.upper == .015625);
            CHECK(triangles(other) == expected);
        }
    Q::RigidCayleyPath path;
    path.dimension = 3;
    path.q1[2] = 1;
    const auto rotated = Q::QuadFaceApproximation::Prepare(Q::PosedGeometryView(face, Q::RigidPose::At(path, 1)), {.02, 8, 4096});
    for (size_t node = 0; node < rotated.Vertices().size(); ++node)
    {
        const auto ref = rotated.ReferenceVertices()[node];
        const auto point = rotated.Vertices()[node].Approximate();
        CHECK(point.errorUpper == 0);
        CHECK(point.value == G::tPoint(-ref[1], ref[0], ref[0] * ref[1]));
    }
    coordinates.setZero();
    CHECK(triangles(prepared) == expected);
    CHECK(prepared.OriginalBounds().lower == G::tPoint(-1, -1, -1));
    CHECK(prepared.OriginalBounds().upper == G::tPoint(1, 1, 1));
}

TEST_CASE("Bilinear face caps and unresolved geometry never claim an accepted approximation")
{
    const auto graph = Coordinates({{-1, -1, 1}, {1, -1, -1}, {1, 1, 1}, {-1, 1, -1}});
    const Q::P1GeometryView face(E::Quad4, graph.data(), 4);
    for (const auto settings : {Q::QuadFaceApproximationSettings{.001, 2, 4096}, {.001, 8, 64}, {0, 8, 64}})
    {
        const auto capped = Q::QuadFaceApproximation::Prepare(face, settings);
        CHECK(capped.Certificate().status == Q::QueryStatus::Uncertain);
        CHECK(capped.Triangles().empty());
        CHECK(capped.Vertices().empty());
    }
    const auto planar = E::GetStandardCoord(E::Quad4);
    const auto flat = Q::QuadFaceApproximation::Prepare(Q::P1GeometryView(E::Quad4, planar.data(), 4), {0, 0, 4});
    CHECK(flat.Certificate().status == Q::QueryStatus::Inside);
    CHECK(flat.Certificate().parameterDeviation.upper == 0);
    CHECK(flat.Triangles().size() == 4);
    const auto folded = Coordinates({{-1, -1, 0}, {1, 1, 0}, {1, -1, 0}, {-1, 1, 0}});
    CHECK(Q::CertifyBilinearFace(Q::P1GeometryView(E::Quad4, folded.data(), 4), 0).status == Q::QueryStatus::Degenerate);
    const auto concave = Coordinates({{0, 0, 0}, {1, 0, 0}, {.25, .25, 0}, {0, 1, 0}});
    CHECK(Q::CertifyBilinearFace(Q::P1GeometryView(E::Quad4, concave.data(), 4), 0).status == Q::QueryStatus::Uncertain);
    const auto triangle = E::GetStandardCoord(E::Tri3);
    CHECK(Q::QuadFaceApproximation::Prepare(Q::P1GeometryView(E::Tri3, triangle.data(), 3), {1, 0, 4}).Certificate().status == Q::QueryStatus::Unsupported);
    CHECK_THROWS(Q::QuadFaceApproximation::Prepare(face, {-1, 0, 4}));
    CHECK_THROWS(Q::QuadFaceApproximation::Prepare(face, {std::numeric_limits<double>::infinity(), 0, 4}));
    CHECK_THROWS(Q::QuadFaceApproximation::Prepare(face, {std::numeric_limits<double>::quiet_NaN(), 0, 4}));
    CHECK_THROWS(Q::QuadFaceApproximation::Prepare(face, {1, 31, 4}));
    CHECK_THROWS(Q::QuadFaceApproximation::Prepare(face, {1, 0, 3}));
}

TEST_CASE("Planar cover index cancels only paired selected edges and preserves exact union decisions")
{
    const auto left = Coordinates({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}});
    // Reversed winding across the shared face.
    const auto right = Coordinates({{1, 0, 0}, {1, 1, 0}, {2, 1, 0}, {2, 0, 0}});
    auto make = [](const auto &xy)
    { return Q::PreparedSimplex::Prepare(Q::P1GeometryView(E::Quad4, xy.data(), 4)); };
    const auto a = make(left), b = make(right);
    Q::PlanarCoverIndex index({a, b, a, std::nullopt});
    const Q::QueryBox patch{{.5, .25, 0}, {1.75, .75, 0}};
    CHECK(index.Classify({0, 1}, patch) == Q::QueryStatus::Covered);
    CHECK(Q::CertifySimplexUnionBox(std::vector<Q::PreparedSimplex>{a, b}, patch, 2, 1).status == Q::QueryStatus::Covered);
    CHECK(index.Classify({0}, patch) == Q::QueryStatus::Uncertain);
    CHECK(index.Classify({0, 1, 2}, patch) == Q::QueryStatus::Uncertain);
    CHECK(index.Classify({0, 0}, patch) == Q::QueryStatus::Uncertain);
    CHECK(index.Classify({0, 3}, patch) == Q::QueryStatus::Uncertain);
    CHECK(index.Classify({0, 1}, {{2.1, .25, 0}, {2.5, .75, 0}}) == Q::QueryStatus::Outside);
    CHECK(index.Classify({0, 1}, {{.5, .25, 0}, {1.5, .75, 0}}) == Q::QueryStatus::Uncertain); // probe on internal edge
    auto shifted = right;
    shifted(0, 0) = shifted(0, 1) = std::nextafter(1., 2.);
    const auto slit = make(shifted);
    Q::PlanarCoverIndex split({a, slit});
    CHECK(split.Classify({0, 1}, patch) == Q::QueryStatus::Uncertain);
    CHECK(Q::CertifySimplexUnionBox(std::vector<Q::PreparedSimplex>{a, slit}, patch, 2).status == Q::QueryStatus::Outside);
}

TEST_CASE("Planar coverage resolves diagonal edge boxes and keeps exact contacts")
{
    const auto diamond = Coordinates({{0, -2, 0}, {2, 0, 0}, {0, 2, 0}, {-2, 0, 0}});
    const auto cell = Q::PreparedSimplex::Prepare(Q::P1GeometryView(E::Quad4, diamond.data(), 4));
    Q::PlanarCoverIndex contour({cell});
    // Each box overlaps the edge AABB [0,2]^2. The segment itself lies on x+y=2.
    CHECK(contour.Classify({0}, {{.25, .25, 0}, {.5, .5, 0}}) == Q::QueryStatus::Covered);
    CHECK(contour.Classify({0}, {{1.25, 1.25, 0}, {1.5, 1.5, 0}}) == Q::QueryStatus::Outside);
    const Q::QueryBox tangent{{.5, .5, 0}, {1, 1, 0}};
    CHECK(contour.Classify({0}, tangent) == Q::QueryStatus::Uncertain);
    const std::vector<Q::PreparedSimplex> patch{cell};
    CHECK(Q::CertifySimplexUnionBox(patch, tangent, 2).status == Q::QueryStatus::Covered);
    auto crossing = tangent;
    crossing.upper[0] = std::nextafter(1., 2.);
    CHECK(contour.Classify({0}, crossing) == Q::QueryStatus::Uncertain);
    const auto result = Q::CertifySimplexUnionBox(patch, crossing, 2);
    CHECK(result.status == Q::QueryStatus::Outside);
    CHECK(result.boxPlaneClips == 0);
}

TEST_CASE("Planar convex Quad4 has exact inclusion and enclosed bilinear inverse weights")
{
    // F(u,v)=(u+u*v/4,v+u*v/4,0) is a strictly convex planar map.
    const auto coordinates = Coordinates({{-.75, -.75, 0}, {.75, -1.25, 0}, {1.25, 1.25, 0}, {-1.25, .75, 0}});
    const Q::P1GeometryView quad(E::Quad4, coordinates.data(), 4);
    CHECK(quad.ValidateGeometry() == Q::QueryStatus::Inside);
    for (double u : {-1., -.75, 0., .25, 1.})
        for (double v : {-1., -.5, 0., .75, 1.})
        {
            const G::tPoint point{u + .25 * u * v, v + .25 * u * v, 0};
            const auto result = quad.PointCell(point);
            CHECK(result.status == ((std::abs(u) == 1 || std::abs(v) == 1) ? Q::QueryStatus::Boundary : Q::QueryStatus::Inside));
            CHECK(result.referenceBounds[0].Contains(u));
            CHECK(result.referenceBounds[1].Contains(v));
            const std::array<double, 4> weights{(1 - u) * (1 - v) / 4, (1 + u) * (1 - v) / 4, (1 + u) * (1 + v) / 4, (1 - u) * (1 + v) / 4};
            REQUIRE(result.count == 4);
            for (int node = 0; node < 4; ++node)
                CHECK(result.weights[node].Contains(weights[node]));
            CHECK(result.inverseIterations <= 128);
        }
    // At (1/2,1/2), u=v=sqrt(6)-2 is irrational. Check the enclosing
    // endpoints by exact squaring in an independent rational backend.
    const auto inverse = quad.PointCell({.5, .5, 0});
    using Exact = boost::multiprecision::cpp_rational;
    // Powers of two leave the inverse unchanged and take the floating
    // bin guide through normal, underflow and overflow regimes.
    for (int exponent : {-500, -160, 160, 500})
    {
        const double scale = std::ldexp(1., exponent);
        const auto scaled = (coordinates * scale).eval();
        const auto located = Q::P1GeometryView(E::Quad4, scaled.data(), 4).PointCell({.5 * scale, .5 * scale, 0});
        REQUIRE(located.status == inverse.status);
        for (int axis = 0; axis < 2; ++axis)
        {
            CHECK(located.reference[axis] == inverse.reference[axis]);
            CHECK(located.referenceBounds[axis].lower == inverse.referenceBounds[axis].lower);
            CHECK(located.referenceBounds[axis].upper == inverse.referenceBounds[axis].upper);
        }
        for (int i = 0; i < 4; ++i)
        {
            CHECK(located.weights[i].lower == inverse.weights[i].lower);
            CHECK(located.weights[i].upper == inverse.weights[i].upper);
        }
    }
    CHECK(inverse.status == Q::QueryStatus::Inside);
    for (int axis = 0; axis < 2; ++axis)
    {
        const Exact low = Exact(inverse.referenceBounds[axis].lower) + 2;
        const Exact high = Exact(inverse.referenceBounds[axis].upper) + 2;
        CHECK(bool(low * low <= 6));
        CHECK(bool(high * high >= 6));
        CHECK(inverse.referenceBounds[axis].upper - inverse.referenceBounds[axis].lower < 1e-14);
    }
    const std::array<double, 4> xValues{-.75, .75, 1.25, -1.25}, errors{0, 0, 0, 0};
    const auto interpolated = Q::InterpolateScalar(inverse, xValues.data(), errors.data(), 4, 0);
    CHECK(interpolated.Contains(.5));
    CHECK(interpolated.upper - interpolated.lower < 1e-13);
    CHECK(quad.PointCell({.5, .5, 1e-300}).status == Q::QueryStatus::Outside);
    CHECK(quad.PointCell({2, 0, 0}).status == Q::QueryStatus::Outside);
    const auto clip = quad.ClipCellBox({{-.25, -.25, 0}, {.25, .25, 0}});
    CHECK(clip.status == Q::QueryStatus::Covered);
    CHECK(clip.measure.lower == .25);
    CHECK(clip.measure.upper == .25);
    const auto cache = Q::PreparedSimplex::Prepare(quad);
    CHECK(Q::CertifySimplexUnionBox(std::vector<Q::PreparedSimplex>{cache}, {{-.25, -.25, 0}, {.25, .25, 0}}, 2).status == Q::QueryStatus::Covered);
    Q::RigidCayleyPath path;
    path.dimension = 3;
    path.q1 = {.125, .25, .375};
    const auto pose = Q::RigidPose::At(path, 1);
    const auto moved = pose.Apply(quad.FacePoint({.25, .5, 0}));
    const Q::PosedGeometryView placed(quad, pose);
    CHECK(placed.PointCell(moved).referenceBounds[0].Contains(.25));
    CHECK(placed.PointCell(moved).referenceBounds[1].Contains(.5));
    CHECK(Q::PreparedSimplex::Prepare(placed).PointCell(moved).Contained());

    const auto warped = Coordinates({{-1, -1, 1}, {1, -1, -1}, {1, 1, 1}, {-1, 1, -1}});
    CHECK(Q::P1GeometryView(E::Quad4, warped.data(), 4).ValidateGeometry() == Q::QueryStatus::Unsupported);
    const auto concave = Coordinates({{0, 0, 0}, {1, 0, 0}, {.25, .25, 0}, {0, 1, 0}});
    CHECK(Q::P1GeometryView(E::Quad4, concave.data(), 4).ValidateGeometry() == Q::QueryStatus::Inverted);
}

TEST_CASE("Clockwise tilted Quad4 recovers asymmetric bilinear parameters including edges")
{
    const auto map = [](double u, double v)
    {
        const double x = 2 - u + u * v / 8, y = v + u * v / 4;
        return G::tPoint{x, y, 2 * x - y};
    };
    const auto nodes = Coordinates({map(-1, -1), map(1, -1), map(1, 1), map(-1, 1)});
    const auto quad = Q::PreparedSimplex::Prepare(Q::P1GeometryView(E::Quad4, nodes.data(), 4));
    for (double u : {-1., -.625, .25, 1.})
        for (double v : {-1., -.375, .75, 1.})
        {
            const auto point = Q::GeometryPoint::FromCoordinates(map(u, v));
            const auto inverse = quad.PointCell(point);
            REQUIRE(inverse.Contained());
            CHECK(quad.ClassifyPoint(point) == inverse.status);
            CHECK(inverse.referenceBounds[0].Contains(u));
            CHECK(inverse.referenceBounds[1].Contains(v));
        }
}

TEST_CASE("Prepared planar point classification agrees with full inversion after rigid motion")
{
    Q::RigidCayleyPath path;
    path.dimension = 2;
    path.q1[2] = .375;
    const auto pose = Q::RigidPose::At(path, 1);
    const auto nodes = Coordinates({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}});
    for (auto type : {E::Tri3, E::Quad4})
    {
        const Q::P1GeometryView cell(type, nodes.data(), type == E::Tri3 ? 3 : 4);
        const auto prepared = Q::PreparedSimplex::Prepare(Q::PosedGeometryView(cell, pose));
        for (const auto &p : {G::tPoint{.75, .25, 0}, G::tPoint{1, .5, 0}, G::tPoint{0, 0, 0},
                              G::tPoint{std::nextafter(1., 2.), .5, 0}, G::tPoint{.75, .25, 1e-300}})
        {
            const auto point = pose.Apply(Q::GeometryPoint::FromCoordinates(p));
            CHECK(prepared.ClassifyPoint(point) == prepared.PointCell(point).status);
        }
    }
}

TEST_CASE("Closed planar contact agrees with clipping for both orientations and degenerate boxes")
{
    Q::RigidCayleyPath path;
    path.dimension = 2;
    path.q1[2] = .5;
    for (double sign : {-1., 1.})
    {
        const auto nodes = Coordinates({{0, 0, 0}, {sign, 0, 0}, {sign, 1, 0}, {0, 1, 0}});
        for (auto type : {E::Tri3, E::Quad4})
            for (double time : {0., 1.})
            {
                const Q::P1GeometryView cell(type, nodes.data(), type == E::Tri3 ? 3 : 4);
                const auto prepared = Q::PreparedSimplex::Prepare(Q::PosedGeometryView(cell, Q::RigidPose::At(path, time)));
                for (double x : {-1., -.5, 0., .5, 1.})
                    for (double y : {-.25, 0., .5, 1.})
                        for (double side : {0., .25})
                        {
                            const Q::QueryBox box{{x, y, 0}, {x + side, y + side, 0}};
                            CHECK(prepared.HasBoxContact(box) == prepared.ClipCellBox(box).HasContact());
                        }
            }
    }
}

TEST_CASE("Box expansion rounds tightly outward and ball admission rejects ambiguous corners")
{
    using Exact = boost::multiprecision::cpp_rational;
    const Q::QueryBox box{{-1., 0., .5}, {-.5, 0., 1.}};
    for (double radius : {0., std::numeric_limits<double>::denorm_min(), std::ldexp(1., -53), .1, .5, 2.})
    {
        const auto padded = box.Expanded(radius);
        for (int axis = 0; axis < 3; ++axis)
        {
            const Exact lo = Exact(box.lower[axis]) - Exact(radius), hi = Exact(box.upper[axis]) + Exact(radius);
            CHECK(bool(Exact(padded.lower[axis]) <= lo));
            CHECK(bool(Exact(std::nextafter(padded.lower[axis], 10.)) > lo));
            CHECK(bool(Exact(padded.upper[axis]) >= hi));
            CHECK(bool(Exact(std::nextafter(padded.upper[axis], -10.)) < hi));
        }
    }
    const Q::QueryBox interior{{-2, 0, 1}, {1, 1, 2}};
    CHECK(interior.CertifiedInsideBall({0, 0, 1}, 3));
    CHECK_FALSE(interior.CertifiedInsideBall({0, 0, 1}, 2.25));
    const Q::QueryBox outside{{0, 0, 0}, {1, 1e-200, 0}};
    CHECK_FALSE(outside.CertifiedInsideBall(G::tPoint::Zero(), 1));
}

TEST_CASE("Original mapped P1 volumes have whole-domain injectivity and exact enclosure certificates")
{
    using Exact = boost::multiprecision::cpp_rational;
    for (auto type : {E::Hex8, E::Prism6, E::Pyramid5})
    {
        auto coordinates = E::GetStandardCoord(type);
        const auto standard = coordinates;
        const auto affine = Q::MappedP1Geometry::Prepare(Q::P1GeometryView(type, coordinates.data(), coordinates.cols()), 0);
        CHECK(affine.Certificate().status == Q::QueryStatus::Inside);
        CHECK(affine.Certificate().relativeJacobianDeviation.lower == 0);
        CHECK(affine.Certificate().relativeJacobianDeviation.upper == 0);
        CHECK(affine.Certificate().jacobianDeterminantLower == 1);
        CHECK(affine.ReferencePoint({0, 0, 0}).Approximate().value == G::tPoint(0, 0, 0));
        for (DNDS::index node = 0; node < coordinates.cols(); ++node)
        {
            const double x = standard(0, node), y = standard(1, node), z = standard(2, node);
            coordinates(2, node) += type == E::Hex8 ? .25 * x * y : type == E::Prism6 ? .25 * x * z
                                                                : z == 1              ? 0
                                                                                      : .125 * x * y / (1 - z);
        }
        const Q::P1GeometryView cell(type, coordinates.data(), coordinates.cols());
        const auto mapped = Q::MappedP1Geometry::Prepare(cell, .9);
        REQUIRE(mapped.Certificate().status == Q::QueryStatus::Inside);
        CHECK(mapped.Certificate().relativeJacobianDeviation.upper < .9);
        CHECK(mapped.Certificate().jacobianDeterminantLower > 0);
        CHECK(mapped.Certificate().inverseLipschitzUpper > 0);
        CHECK(mapped.Certificate().jacobianVertices == unsigned(type == E::Pyramid5 ? 4 : coordinates.cols()));
        CHECK(Q::MappedP1Geometry::Prepare(cell, 0).Certificate().status == Q::QueryStatus::Uncertain);
        Q::P1VolumePreparationSettings strict;
        strict.maximumRelativeJacobianDeviation = 0;
        CHECK(Q::PreparedP1Point::Prepare(cell, strict).ValidateGeometry() == Q::QueryStatus::Uncertain);
        CHECK(Q::ValidateP1Geometry(cell, strict) == Q::QueryStatus::Uncertain);
        // A regularity certificate alone must not quietly enable a volume
        // containment/inner-cover adapter that has not been implemented.
        CHECK(cell.ValidateGeometry() == Q::QueryStatus::Unsupported);
        Q::QueryBox parameters;
        if (type == E::Hex8)
            parameters = {{-.5, -.5, -.5}, {.5, .5, .5}};
        else if (type == E::Prism6)
            parameters = {{0, 0, -.5}, {.5, .5, .5}};
        else
            parameters = {{-.5, -.5, .25}, {.5, .5, .75}};
        const auto enclosure = mapped.ParameterImageBounds(parameters);
        for (int iz = 0; iz <= 4; ++iz)
            for (int iy = 0; iy <= 4; ++iy)
                for (int ix = 0; ix <= 4; ++ix)
                {
                    G::tPoint p;
                    const std::array<int, 3> digit{ix, iy, iz};
                    for (int axis = 0; axis < 3; ++axis)
                        p[axis] = parameters.lower[axis] + (parameters.upper[axis] - parameters.lower[axis]) * digit[axis] / 4;
                    if (type == E::Pyramid5)
                    {
                        p[0] *= 1 - p[2];
                        p[1] *= 1 - p[2];
                    }
                    const auto exact = mapped.ReferencePoint(p);
                    CHECK(exact.InBox(enclosure));
                    if (ix == 2 && iy == 2)
                    {
                        const auto inverse = mapped.PointCell(exact);
                        CHECK(inverse.Contained());
                        for (int axis = 0; axis < 3; ++axis)
                            CHECK(inverse.referenceBounds[axis].Contains(p[axis]));
                        CHECK(inverse.inverseIterations <= 16);
                    }
                    const Exact x = p[0], y = p[1], z = p[2];
                    Exact warp;
                    if (type == E::Hex8)
                        warp = x * y / 4;
                    else if (type == E::Prism6)
                        warp = x * z / 4;
                    else
                        warp = x * y / (8 * (1 - z));
                    const Exact expectedZ = z + warp;
                    const std::string expected = x.str() + "\n" + y.str() + "\n" + expectedZ.str() + "\n";
                    CHECK(exact.CanonicalEncoding() == expected);
                }
        if (type == E::Pyramid5)
        {
            const auto apex = mapped.ReferencePoint({0, 0, 1});
            CHECK(apex.Approximate().value == G::tPoint(0, 0, 1));
            CHECK(apex.Approximate().errorUpper == 0);
            CHECK(mapped.PointCell(apex).status == Q::QueryStatus::Boundary);
            CHECK(mapped.PointCell(apex).weights[4].lower == 1);
            CHECK_THROWS(mapped.ReferencePoint({.001, 0, 1}));
        }
        const auto retained = mapped.ReferencePoint({0, 0, 0}).CanonicalEncoding();
        coordinates.setZero();
        CHECK(mapped.ReferencePoint({0, 0, 0}).CanonicalEncoding() == retained);
        CHECK(mapped.PointCell(Q::GeometryPoint::FromCoordinates({100, 100, 100})).status == Q::QueryStatus::Outside);
        CHECK(Q::MappedP1Geometry::Prepare(Q::P1GeometryView(type, coordinates.data(), coordinates.cols())).Certificate().status == Q::QueryStatus::Degenerate);
        coordinates = standard;
        coordinates.row(0) *= -1;
        CHECK(Q::MappedP1Geometry::Prepare(Q::P1GeometryView(type, coordinates.data(), coordinates.cols())).Certificate().status == Q::QueryStatus::Inverted);
    }
}

TEST_CASE("Mapped inverse certificates enclose irrational roots and refuse unresolved boundaries")
{
    using Exact = boost::multiprecision::cpp_rational;
    auto nodes = E::GetStandardCoord(E::Hex8);
    for (int node = 0; node < 8; ++node)
    {
        const auto warp = nodes(0, node) * nodes(1, node) / 4;
        nodes(0, node) += warp;
        nodes(1, node) += warp;
    }
    const auto geometry = Q::MappedP1Geometry::Prepare(Q::P1GeometryView(E::Hex8, nodes.data(), 8));
    REQUIRE(geometry.Certificate().status == Q::QueryStatus::Inside);
    const auto point = Q::GeometryPoint::FromCoordinates({.5, .5, 0});
    const auto inverse = geometry.PointCell(point);
    REQUIRE(inverse.status == Q::QueryStatus::Inside);
    for (int axis = 0; axis < 2; ++axis)
    {
        const Exact low = Exact(inverse.referenceBounds[axis].lower) + 2;
        const Exact high = Exact(inverse.referenceBounds[axis].upper) + 2;
        CHECK(bool(low * low <= 6));
        CHECK(bool(high * high >= 6));
        CHECK(inverse.referenceBounds[axis].upper - inverse.referenceBounds[axis].lower < 3e-12);
    }
    std::array<double, 8> values{}, errors{};
    for (int node = 0; node < 8; ++node)
        values[node] = nodes(0, node);
    CHECK(Q::InterpolateScalar(inverse, values.data(), errors.data(), 8, 0).Contains(.5));
    CHECK(geometry.PointCell(point, 0).status == Q::QueryStatus::Uncertain);
    CHECK(geometry.PointCell(Q::GeometryPoint::FromCoordinates({.5, .5, 1})).status == Q::QueryStatus::Uncertain);
    CHECK_THROWS(geometry.PointCell(point, 65));
    CHECK_THROWS(geometry.PointCell(point, 16, -1));
}

TEST_CASE("Mapped P1 certificates reject hidden folding and malformed chart contracts")
{
    auto coordinates = E::GetStandardCoord(E::Hex8);
    for (int node = 0; node < 8; ++node)
        coordinates(2, node) *= 1 + 2 * coordinates(0, node);
    const Q::P1GeometryView folded(E::Hex8, coordinates.data(), 8);
    const auto prepared = Q::MappedP1Geometry::Prepare(folded);
    // The center determinant is one, despite the negative Jacobian near x=-1.
    CHECK(prepared.Certificate().referenceJacobianDeterminant.lower == 1);
    CHECK(prepared.Certificate().status == Q::QueryStatus::Uncertain);
    CHECK(prepared.Certificate().relativeJacobianDeviation.lower == 4);
    // All eight corner determinants can also be positive while an interior
    // determinant is negative. F=(x+2yz,y-2xz,z+9xy/16) has determinant
    // 1+4z^2-9y^2/8+9x^2/8-9xyz/2.
    coordinates = E::GetStandardCoord(E::Hex8);
    const auto reference = coordinates;
    for (int node = 0; node < 8; ++node)
    {
        const double x = reference(0, node), y = reference(1, node), z = reference(2, node);
        CHECK(1 + 4 * z * z - 1.125 * y * y + 1.125 * x * x - 4.5 * x * y * z > 0);
        coordinates.col(node) = G::tPoint(x + 2 * y * z, y - 2 * x * z, z + .5625 * x * y);
    }
    CHECK(1 - 1.125 * (31. / 32) * (31. / 32) < 0);
    CHECK(Q::MappedP1Geometry::Prepare(Q::P1GeometryView(E::Hex8, coordinates.data(), 8)).Certificate().status == Q::QueryStatus::Uncertain);
    CHECK_THROWS(Q::MappedP1Geometry::Prepare(folded, 1));
    CHECK_THROWS(Q::MappedP1Geometry::Prepare(folded, -.1));
    CHECK_THROWS(Q::MappedP1Geometry::Prepare(folded, std::numeric_limits<double>::quiet_NaN()));
    CHECK_THROWS(prepared.ParameterImageBounds({{-2, 0, 0}, {0, 1, 1}}));
    CHECK_THROWS(prepared.ReferencePoint({0, 0, 2}));
    const auto prismNodes = E::GetStandardCoord(E::Prism6);
    const auto prism = Q::MappedP1Geometry::Prepare(Q::P1GeometryView(E::Prism6, prismNodes.data(), 6));
    CHECK_THROWS(prism.ReferencePoint({.75, .75, 0}));
    CHECK_THROWS(prism.ParameterImageBounds({{.75, .75, 0}, {1, 1, 1}}));
    const auto tetraNodes = E::GetStandardCoord(E::Tet4);
    const auto tetra = Q::MappedP1Geometry::Prepare(Q::P1GeometryView(E::Tet4, tetraNodes.data(), 4));
    CHECK(tetra.Certificate().status == Q::QueryStatus::Unsupported);
    CHECK_THROWS(tetra.ReferencePoint({0, 0, 0}));
}

static G::tSmallCoords WarpedHex(double center, double halfWidth)
{
    auto coordinates = E::GetStandardCoord(E::Hex8);
    for (int node = 0; node < 8; ++node)
        coordinates(0, node) = center + halfWidth * coordinates(0, node) + coordinates(1, node) * coordinates(2, node) / 8;
    return coordinates;
}

TEST_CASE("Bounded mapped exclusion separates loose AABB candidates without inventing containment")
{
    for (auto type : {E::Hex8, E::Prism6, E::Pyramid5})
    {
        auto nodes = E::GetStandardCoord(type);
        for (int node = 0; node < nodes.cols(); ++node)
        {
            const double x = nodes(0, node), y = nodes(1, node), z = nodes(2, node);
            if (type == E::Hex8)
                nodes(0, node) += y * z / 8;
            if (type == E::Prism6)
                nodes(2, node) += x * z / 4;
            if (type == E::Pyramid5 && z != 1)
                nodes(2, node) += x * y / (8 * (1 - z));
        }
        const auto mapped = Q::MappedP1Geometry::Prepare(Q::P1GeometryView(type, nodes.data(), nodes.cols()));
        REQUIRE(mapped.Certificate().status == Q::QueryStatus::Inside);
        // Independent analytic exclusions: x>1+yz/8; x+y>1;
        // pyramid x=y=3/4 implies z_ref<=1/4, so z_phys<=11/32.
        const G::tPoint outside = type == E::Hex8 ? G::tPoint{1 + 1. / 16, .5, .5} : type == E::Prism6 ? G::tPoint{.75, .5, 0}
                                                                                                       : G::tPoint{.75, .75, .75};
        const auto query = Q::GeometryPoint::FromCoordinates(outside);
        CHECK(query.InBox(mapped.Bounds()));
        const auto exclusion = mapped.ExcludePoint(query);
        CHECK(exclusion.status == Q::QueryStatus::Outside);
        CHECK(exclusion.visitedBoxes <= 256);
        CHECK(exclusion.deepestBox <= 60);
        CHECK(exclusion.peakPendingBoxes <= 61);
        CHECK(mapped.ExcludeBox(query.Bounds().Expanded(1. / 1024)).status == Q::QueryStatus::Outside);
        CHECK(mapped.ExcludePoint(query, {0, 60}).status == Q::QueryStatus::Uncertain);
        CHECK_THROWS(mapped.ExcludePoint(query, {256, 91}));
        for (const auto &reference : std::array<G::tPoint, 3>{{{0, 0, 0}, {.25, .25, .25}, {0, 0, 1}}})
        {
            const auto point = mapped.ReferencePoint(reference);
            CHECK(mapped.ExcludePoint(point).status == Q::QueryStatus::Uncertain);
            CHECK(mapped.ExcludeBox(point.Bounds().Expanded(1. / 1024)).status == Q::QueryStatus::Uncertain);
        }
        Q::P1VolumePreparationSettings settings;
        settings.faces.maximumDeviation = .0625;
        const auto prepared = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(type, nodes.data(), nodes.cols()), settings);
        REQUIRE(prepared.ValidateGeometry() == Q::QueryStatus::Inside);
        const auto located = prepared.PointCell(query);
        CHECK(located.status == Q::QueryStatus::Outside);
        CHECK(located.exclusionBoxes > 0);
        CHECK(prepared.ExcludeBox(query.Bounds().Expanded(1. / 1024)).status == Q::QueryStatus::Outside);
    }
}

TEST_CASE("Original curved shared faces cancel for whole-patch box coverage")
{
    auto left = WarpedHex(-.5, .5), right = WarpedHex(.5, .5);
    Q::P1VolumePreparationSettings coarse;
    coarse.faces.maximumDeviation = 1. / 32;
    auto fine = coarse;
    fine.faces.maximumDeviation = 1. / 2048;
    const auto a = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, left.data(), 8), coarse);
    const auto b = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, right.data(), 8), fine);
    REQUIRE(a.ValidateGeometry() == Q::QueryStatus::Inside);
    REQUIRE(b.ValidateGeometry() == Q::QueryStatus::Inside);
    CHECK(a.BoundaryTriangleCount() == 24);
    CHECK(a.BoundaryVertexCount() == 30);
    CHECK(b.BoundaryTriangleCount() > a.BoundaryTriangleCount());
    CHECK(b.BoundaryTriangleCount() == 528);
    CHECK(b.BoundaryVertexCount() == 310);
    const Q::QueryBox box{{-.25, -.25, -.25}, {.25, .25, .25}};
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({a}, box).status == Q::QueryStatus::Uncertain);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({b}, box).status == Q::QueryStatus::Uncertain);
    const auto covered = Q::PreparedP1Volume::CertifyUnionBox({a, b}, box);
    CHECK(covered.status == Q::QueryStatus::Covered);
    CHECK(covered.cancelledFacePairs == 1);
    CHECK(covered.inputFaces == 12);
    CHECK(covered.residualFaces == 10);
    CHECK(covered.witnessCell >= 0);
    CHECK(covered.pointTests > 0);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({b, a}, box).status == Q::QueryStatus::Covered);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({a, b, a}, box).status == Q::QueryStatus::Uncertain);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({a, b}, box, 1).status == Q::QueryStatus::Uncertain);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({a, b}, box, 2, 0).status == Q::QueryStatus::Uncertain);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({}, box).status == Q::QueryStatus::Outside);
    CHECK_THROWS(Q::PreparedP1Volume::CertifyUnionBox({a, b}, box, 0));
    CHECK_THROWS(Q::PreparedP1Volume::CertifyUnionBox({a, b}, box, 2, 10));
    CHECK_THROWS(Q::PreparedP1Volume::CertifyUnionBox({a, b}, {{0, 0, 0}, {1, 1, 0}}));
    // These cells are restrictions of the global bijection
    // W(x,y,z)=(x+yz/8,y,z) on [-1,1]^3. Its explicit inverse independently
    // contains the entire query box: coordinate extrema occur at corners.
    for (int corner = 0; corner < 8; ++corner)
    {
        const double x = corner & 1 ? .25 : -.25, y = corner & 2 ? .25 : -.25, z = corner & 4 ? .25 : -.25;
        CHECK(std::abs(x - y * z / 8) < 1);
    }
    Q::RigidCayleyPath path;
    path.q1 = {.25, .125, .0625};
    const auto pose = Q::RigidPose::At(path, 1);
    const auto posedA = Q::PreparedP1Volume::Prepare(Q::PosedGeometryView(Q::P1GeometryView(E::Hex8, left.data(), 8), pose), coarse);
    const auto posedB = Q::PreparedP1Volume::Prepare(Q::PosedGeometryView(Q::P1GeometryView(E::Hex8, right.data(), 8), pose), fine);
    const auto rotated = Q::PreparedP1Volume::CertifyUnionBox({posedA, posedB}, {{-.125, -.125, -.125}, {.125, .125, .125}});
    CHECK(rotated.status == Q::QueryStatus::Covered);
    CHECK(rotated.cancelledFacePairs == 1);
    left.setZero();
    right.setZero();
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({a, b}, box).status == Q::QueryStatus::Covered);
}

TEST_CASE("Mapped patch boundary deviation remains a containment obligation")
{
    auto coordinates = WarpedHex(0, 1);
    Q::P1VolumePreparationSettings settings;
    settings.faces.maximumDeviation = 1. / 32;
    const auto coarse = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, coordinates.data(), 8), settings);
    REQUIRE(coarse.ValidateGeometry() == Q::QueryStatus::Inside);
    // At y=z=1/2 the original right face is x=1+1/32, while its
    // four-triangle fan is x=1+1/16. This box has an interior witness yet
    // crosses the original face. The approximate boundary alone would miss it.
    const double x = 1 + 1. / 32 - 1. / 512;
    const Q::QueryBox crossing{{x - 1. / 256, .5 - 1. / 1024, .5 - 1. / 1024},
                               {x + 1. / 256, .5 + 1. / 1024, .5 + 1. / 1024}};
    const auto refused = Q::PreparedP1Volume::CertifyUnionBox({coarse}, crossing);
    CHECK(refused.status == Q::QueryStatus::Uncertain);
    CHECK(refused.testedTriangles > 0);
    CHECK(refused.pointTests == 0);
    CHECK(coarse.PointCell(Q::GeometryPoint::FromCoordinates({x, .5, .5})).Contained());
    CHECK(crossing.upper[0] > 1 + crossing.lower[1] * crossing.lower[2] / 8);
    settings.faces.maximumDeviation = 1. / 2048;
    const auto fine = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, coordinates.data(), 8), settings);
    REQUIRE(fine.ValidateGeometry() == Q::QueryStatus::Inside);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({fine}, crossing).status == Q::QueryStatus::Uncertain);
    const double inside = 1 - 1. / 32 - 1. / 256;
    const Q::QueryBox near{{inside - 1. / 1024, .5 - 1. / 1024, -.5 - 1. / 1024},
                           {inside + 1. / 1024, .5 + 1. / 1024, -.5 + 1. / 1024}};
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({coarse}, near).status == Q::QueryStatus::Uncertain);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({fine}, near).status == Q::QueryStatus::Covered);
    for (int corner = 0; corner < 8; ++corner)
    {
        const double px = corner & 1 ? near.upper[0] : near.lower[0];
        const double py = corner & 2 ? near.upper[1] : near.lower[1];
        const double pz = corner & 4 ? near.upper[2] : near.lower[2];
        CHECK(std::abs(px - py * pz / 8) < 1);
    }
    settings.maximumBoundaryTriangles = 4;
    const auto capped = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, coordinates.data(), 8), settings);
    CHECK(capped.ValidateGeometry() == Q::QueryStatus::Uncertain);
    CHECK(capped.BoundaryTriangleCount() == 0);
    CHECK(capped.BoundaryVertexCount() == 0);
    CHECK(Q::PreparedP1Volume::CertifyUnionBox({capped}, near).status == Q::QueryStatus::Uncertain);
}

TEST_CASE("Mixed original P1 volume patches cancel triangular and quadrilateral faces")
{
    auto hex = E::GetStandardCoord(E::Hex8), pyramid = E::GetStandardCoord(E::Pyramid5);
    for (int node = 0; node < 8; ++node)
        hex(2, node) = (hex(2, node) - 1) / 2;
    const auto a = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, hex.data(), 8));
    const auto b = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Pyramid5, pyramid.data(), 5));
    REQUIRE(a.ValidateGeometry() == Q::QueryStatus::Inside);
    REQUIRE(b.ValidateGeometry() == Q::QueryStatus::Inside);
    auto result = Q::PreparedP1Volume::CertifyUnionBox({a, b}, {{-.25, -.25, -.25}, {.25, .25, .25}});
    CHECK(result.status == Q::QueryStatus::Covered);
    CHECK(result.cancelledFacePairs == 1);
    auto prism = E::GetStandardCoord(E::Prism6), tetra = E::GetStandardCoord(E::Tet4);
    for (int node = 0; node < 6; ++node)
        prism(2, node) = (prism(2, node) - 1) / 2;
    const auto c = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Prism6, prism.data(), 6));
    const auto d = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Tet4, tetra.data(), 4));
    REQUIRE(c.ValidateGeometry() == Q::QueryStatus::Inside);
    REQUIRE(d.ValidateGeometry() == Q::QueryStatus::Inside);
    result = Q::PreparedP1Volume::CertifyUnionBox({c, d}, {{.125, .125, -.125}, {.25, .25, .125}});
    CHECK(result.status == Q::QueryStatus::Covered);
    CHECK(result.cancelledFacePairs == 1);
    const Q::QueryBox core{{.125, .125, .125}, {.25, .25, .25}};
    result = Q::PreparedP1Volume::CertifyUnionBox({d, d}, core);
    CHECK(result.status == Q::QueryStatus::Covered);
    CHECK(result.cancelledFacePairs == 0); // Same orientation never cancels.
    CHECK(result.residualFaces == 4);
    // Absence of a boundary in the box is insufficient without a witness.
    // This box is inside the tetrahedron's AABB but wholly beyond x+y+z=1.
    result = Q::PreparedP1Volume::CertifyUnionBox({d}, {{.75, .75, .75}, {.875, .875, .875}});
    CHECK(result.status == Q::QueryStatus::Uncertain);
    CHECK(result.pointTests == 9);
    tetra.row(0) *= -1;
    CHECK(Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Tet4, tetra.data(), 4)).ValidateGeometry() == Q::QueryStatus::Inverted);
}

TEST_CASE("Planar nonaffine volume faces use exact polygon support without subdivision")
{
    auto nodes = E::GetStandardCoord(E::Hex8);
    for (int node = 0; node < 8; ++node)
        nodes(0, node) += nodes(0, node) * nodes(1, node) / 4;
    G::tSmallCoords top(3, 4);
    for (int node = 0; node < 4; ++node)
        top.col(node) = nodes.col(node + 4);
    const Q::P1GeometryView face(E::Quad4, top.data(), 4);
    REQUIRE(face.ValidateGeometry() == Q::QueryStatus::Inside);
    CHECK(Q::CertifyBilinearFace(face, 0).parameterDeviation.lower > 0);
    // Default maximumDeviation=0 still admits this exact planar image.
    const auto volume = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, nodes.data(), 8));
    REQUIRE(volume.ValidateGeometry() == Q::QueryStatus::Inside);
    CHECK(volume.BoundaryTriangleCount() == 24);
    const auto result = Q::PreparedP1Volume::CertifyUnionBox({volume}, {{-.25, -.25, -.25}, {.25, .25, .25}});
    CHECK(result.status == Q::QueryStatus::Covered);
    CHECK(result.maximumBoundaryDeviation == 0);
}

TEST_CASE("Mapped face identity retains the original corner cycle")
{
    const std::array<G::tPoint, 4> corners{{{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}}};
    auto extrude = [&](std::array<int, 4> cycle)
    {
        const G::tPoint b = (corners[cycle[1]] + corners[cycle[2]] - corners[cycle[0]] - corners[cycle[3]]) / 4;
        const G::tPoint c = (corners[cycle[2]] + corners[cycle[3]] - corners[cycle[0]] - corners[cycle[1]]) / 4;
        const G::tPoint extrusion = 8 * b.cross(c);
        G::tSmallCoords nodes(3, 8);
        for (int node = 0; node < 4; ++node)
        {
            nodes.col(node) = corners[cycle[node]];
            nodes.col(node + 4) = corners[cycle[node]] + extrusion;
        }
        return nodes;
    };
    auto first = extrude({0, 1, 2, 3}), second = extrude({0, 2, 1, 3});
    Q::P1VolumePreparationSettings settings;
    settings.faces.maximumDeviation = .25;
    const auto a = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, first.data(), 8), settings);
    const auto b = Q::PreparedP1Volume::Prepare(Q::P1GeometryView(E::Hex8, second.data(), 8), settings);
    REQUIRE(a.ValidateGeometry() == Q::QueryStatus::Inside);
    REQUIRE(b.ValidateGeometry() == Q::QueryStatus::Inside);
    // Both are regular graph volumes, but their bases use different cycles
    // through the same four noncoplanar points. Sorting nodes would alias them.
    const auto result = Q::PreparedP1Volume::CertifyUnionBox({a, b}, {{-.125, 3.875, -.125}, {.125, 4.125, .125}});
    CHECK(result.status == Q::QueryStatus::Covered);
    CHECK(result.cancelledFacePairs == 0);
    CHECK(result.residualFaces == 12);
}

TEST_CASE("Affine enclosures use the actual inverse and outward rounding")
{
    Q::QueryBox box{{0, 0, 0}, {1, 2, 3}};
    G::tGPoint matrix = G::tGPoint::Identity();
    matrix(0, 0) = 2;
    matrix(0, 1) = .5;
    matrix(1, 0) = -.25;
    const G::tPoint offset{.25, -.5, 2};
    const auto mapped = Q::AffineImageBounds(box, matrix, offset);
    CHECK(mapped.lower == G::tPoint(.25, -.75, 2));
    CHECK(mapped.upper == G::tPoint(3.25, 1.5, 5));
    const auto inverse = Q::AffinePreimageBounds(mapped, matrix, offset);
    const auto cached = Q::AffinePreimageMap(matrix, offset).Bounds(mapped);
    CHECK(cached.lower == inverse.lower);
    CHECK(cached.upper == inverse.upper);
    for (int axis = 0; axis < 3; ++axis)
    {
        CHECK(inverse.lower[axis] <= box.lower[axis]);
        CHECK(inverse.upper[axis] >= box.upper[axis]);
    }
    matrix = G::tGPoint::Zero();
    CHECK_THROWS(Q::AffinePreimageBounds(box, matrix, offset));
    matrix = G::tGPoint::Identity();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const auto shifted = Q::AffineImageBounds({{1, 0, 0}, {1, 0, 0}}, matrix, {tiny, 0, 0});
    CHECK(shifted.lower[0] == 1);
    CHECK(shifted.upper[0] == std::nextafter(1., 2.));
    const auto coordinates = Coordinates({{0, 0, 0}, {3, 0, 0}, {0, 4, 0}});
    const auto diameter = Q::P1GeometryView(E::Tri3, coordinates.data(), 3).Diameter();
    CHECK(diameter.lower == 5);
    CHECK(diameter.upper == 5);
}

TEST_CASE("Rational rigid paths preserve reference geometry and certify an entire motion interval")
{
    Q::RigidCayleyPath path;
    path.dimension = 2;
    path.q1[2] = 1;
    CHECK(path.DisplacementUpper(1) == 2);
    CHECK(path.ReferenceBallContains({1, 0, 0}, 1));
    CHECK_FALSE(path.ReferenceBallContains({1, .125, 0}, 1));
    const auto quarter = path.PointBounds({1, 0, 0}, 1);
    CHECK(quarter.lower == G::tPoint(0, 1, 0));
    CHECK(quarter.upper == quarter.lower);
    const auto back = path.InversePointBounds({0, 1, 0}, 1);
    CHECK(back.lower == G::tPoint(1, 0, 0));
    CHECK(back.upper == back.lower);
    const auto halfway = path.PointBounds({1, 0, 0}, .5);
    CHECK(halfway.lower[0] <= .6);
    CHECK(halfway.upper[0] >= .6);
    CHECK(halfway.lower[1] <= .8);
    CHECK(halfway.upper[1] >= .8);
    const auto coordinates = Coordinates({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
    const Q::P1GeometryView triangle(E::Tri3, coordinates.data(), 3);
    const auto located = path.PointCell(triangle, {-.25, .25, 0}, 1);
    CHECK(located.status == Q::QueryStatus::Inside);
    CHECK(located.reference == G::tPoint(.25, .25, 0));
    CHECK(path.PointCell(triangle, {0, .5, 0}, 1).status == Q::QueryStatus::Boundary);
    CHECK(path.PointCell(triangle, {0, std::nextafter(1., 2.), 0}, 1).status == Q::QueryStatus::Outside);
    CHECK_THROWS(path.PointBounds({1, 0, 0}, -1));
    CHECK_THROWS(path.PointBounds({1, 0, 0}, std::numeric_limits<double>::quiet_NaN()));
    path.q0 = path.q1;
    path.translation = {.125, 0, 0};
    CHECK(path.DisplacementUpper(.5) == .125);
    CHECK(path.PointBounds({1, 0, 0}, .5).lower == G::tPoint(1.0625, 0, 0));
    path.dimension = 3;
    path.q0.setZero();
    path.q1 = {1, 0, 0};
    path.translation.setZero();
    const auto tetraCoords = Coordinates({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}});
    const Q::P1GeometryView tetrahedron(E::Tet4, tetraCoords.data(), 4);
    const auto located3 = path.PointCell(tetrahedron, {.25, -.25, .25}, 1);
    CHECK(located3.status == Q::QueryStatus::Inside);
    CHECK(located3.reference == G::tPoint(.25, .25, .25));
    CHECK_THROWS(path.DisplacementUpper(-1));
    path.dimension = 2;
    CHECK_THROWS(path.Validate());
}

TEST_CASE("Facial points retain exact geometry through poses, affine routing and encoding")
{
    const auto xyz = Coordinates({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
    const Q::P1GeometryView triangle(E::Tri3, xyz.data(), 3);
    const auto center = triangle.NodeAverage();
    CHECK(center.CanonicalEncoding() == "1/3\n1/3\n0\n");
    CHECK(triangle.PointCell(center).status == Q::QueryStatus::Inside);
    const auto approximation = center.Approximate();
    CHECK(approximation.errorUpper > 0);
    CHECK(approximation.errorUpper < 1e-15);
    CHECK(center.InBox(center.Bounds()));
    const auto encoded = center.CanonicalEncoding();
    CHECK(Q::GeometryPoint::FromCanonicalEncoding(encoded).CanonicalEncoding() == encoded);
    CHECK_THROWS(Q::GeometryPoint::FromCanonicalEncoding(encoded, encoded.size() - 1));
    for (const std::string bad : {"0\n0\n", "0\n0\n0\n0\n", "0/0\n0\n0\n", "1/00\n0\n0\n", "1/3\nNaN\n0\n", "2/6\n0\n0\n", "1e-3\n0\n0\n"})
    {
        CAPTURE(bad);
        CHECK_THROWS(Q::GeometryPoint::FromCanonicalEncoding(bad));
    }
    Q::RigidCayleyPath path;
    path.dimension = 3;
    path.q1 = {.125, .25, .375};
    path.translation = {.5, .25, -.125};
    const auto pose = Q::RigidPose::At(path, .75);
    const auto moved = pose.Apply(center);
    CHECK(Q::PosedGeometryView(triangle, pose).PointCell(moved).status == Q::QueryStatus::Inside);
    CHECK(pose.Inverse(moved).CanonicalEncoding() == encoded);
    // The exact mapped edge point remains on the triangle plane; a rounded
    // world point is not silently substituted in the containment predicate.
    const auto edge = triangle.FacePoint({.5, .5, 0});
    CHECK(Q::PosedGeometryView(triangle, pose).PointCell(pose.Apply(edge)).status == Q::QueryStatus::Boundary);
    G::tGPoint matrix = G::tGPoint::Identity();
    matrix(0, 1) = .125;
    matrix(1, 2) = .375;
    const G::tPoint offset{.375, .5, .625};
    CHECK(moved.AffineImage(matrix, offset).AffinePreimage(matrix, offset).CanonicalEncoding() == moved.CanonicalEncoding());
    CHECK(Q::AffinePreimageMap(matrix, offset).Point(moved.AffineImage(matrix, offset)).CanonicalEncoding() == moved.CanonicalEncoding());
    matrix = 64 * G::tGPoint::Identity();
    CHECK(Q::AffinePreimageMap(matrix, offset).Point(moved.AffineImage(matrix, offset)).CanonicalEncoding() == moved.CanonicalEncoding());
    CHECK_THROWS(moved.AffinePreimage(G::tGPoint::Zero(), offset));
    CHECK_THROWS(triangle.FacePoint({.75, .75, 0}));
    const auto quad = Coordinates({{-1, -1, 0}, {1, -1, .25}, {1, 1, .5}, {-1, 1, -.25}});
    const Q::P1GeometryView quadrilateral(E::Quad4, quad.data(), 4);
    CHECK(quadrilateral.FacePoint({0, 0, 0}).CanonicalEncoding() == quadrilateral.NodeAverage().CanonicalEncoding());
    const auto exact = quadrilateral.FacePoint({.5, -.5, 0});
    CHECK(exact.InBox({{.5, -.5, .21875}, {.5, -.5, .21875}}));
}

TEST_CASE("Prepared simplex queries own immutable exact geometry across many boxes")
{
    auto xyz = Coordinates({{0, 0, 0}, {2, 0, 0}, {0, 2, 0}});
    const Q::P1GeometryView original(E::Tri3, xyz.data(), 3);
    Q::RigidCayleyPath path;
    path.dimension = 2;
    path.q1[2] = 1;
    const auto pose = Q::RigidPose::At(path, 1);
    const auto prepared = Q::PreparedSimplex::Prepare(Q::PosedGeometryView(original, pose));
    const auto exact = pose.Apply(original.FacePoint({.25, .25, 0}));
    xyz.setZero(); // The prepared value must not borrow the source coordinates.
    CHECK(prepared.ValidateGeometry() == Q::QueryStatus::Inside);
    CHECK(prepared.Bounds().lower == G::tPoint(-2, 0, 0));
    CHECK(prepared.Bounds().upper == G::tPoint(0, 2, 0));
    CHECK(prepared.PointCell(exact).status == Q::QueryStatus::Inside);
    CHECK(prepared.PointCell(exact).reference == G::tPoint(.25, .25, 0));
    CHECK(prepared.PointCell(G::tPoint(-1, 1, 0)).status == Q::QueryStatus::Boundary);
    CHECK(prepared.PointCell(G::tPoint(-1, std::nextafter(1., 2.), 0)).status == Q::QueryStatus::Outside);
    for (int y = 0; y < 8; ++y)
        for (int x = -8; x < 0; ++x)
        {
            const Q::QueryBox box{{double(x) / 4, double(y) / 4, 0}, {double(x + 1) / 4, double(y + 1) / 4, 0}};
            const bool covered = double(-x + y + 1) / 4 <= 2;
            CHECK((Q::CertifySimplexUnionBox(std::vector<Q::PreparedSimplex>{prepared}, box, 2).status == Q::QueryStatus::Covered) == covered);
            if (covered)
                CHECK(prepared.ClipCellBox(box).measure.lower == .0625);
        }
    CHECK(Q::P1GeometryView(E::Tri3, xyz.data(), 3).ValidateGeometry() == Q::QueryStatus::Degenerate);
    const auto invalid = Q::PreparedSimplex::Prepare(Q::P1GeometryView(E::Tri3, xyz.data(), 3));
    CHECK(invalid.PointCell(G::tPoint::Zero()).status == Q::QueryStatus::Degenerate);
    CHECK(Q::CertifySimplexUnionBox(std::vector<Q::PreparedSimplex>{invalid}, {{0, 0, 0}, {1, 1, 0}}, 2).status == Q::QueryStatus::Degenerate);
    const auto quad = Coordinates({{-1, -1, 1}, {1, -1, -1}, {1, 1, 1}, {-1, 1, -1}});
    const auto unsupported = Q::PreparedSimplex::Prepare(Q::P1GeometryView(E::Quad4, quad.data(), 4));
    CHECK(unsupported.ValidateGeometry() == Q::QueryStatus::Unsupported);
    CHECK(unsupported.ClipCellBox({{0, 0, 0}, {1, 1, 0}}).status == Q::QueryStatus::Unsupported);

    // Arbitrary rational 3D placement retains original barycentric values,
    // including exact face contact; preparation does not snap the point.
    const auto tetra = Coordinates({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}});
    const Q::P1GeometryView cell(E::Tet4, tetra.data(), 4);
    path.dimension = 3;
    path.q1 = {.125, .25, .375};
    path.translation = {.25, -.5, .125};
    const auto moved = Q::RigidPose::At(path, .75);
    const auto cache = Q::PreparedSimplex::Prepare(Q::PosedGeometryView(cell, moved));
    const auto point = moved.Apply(Q::GeometryPoint::FromCoordinates({.25, .25, .25}));
    const auto result = cache.PointCell(point);
    CHECK(result.status == Q::QueryStatus::Inside);
    for (int node = 0; node < 4; ++node)
        CHECK(result.weights[node].lower == .25);
    const auto boundary = moved.Apply(Q::GeometryPoint::FromCoordinates({.25, .25, 0}));
    CHECK(cache.PointCell(boundary).status == Q::QueryStatus::Boundary);
}

TEST_CASE("P1 capabilities extend the Elements registry and refuse higher-order geometry")
{
    for (auto type : {E::Line2, E::Tri3, E::Quad4, E::Tet4, E::Hex8, E::Prism6, E::Pyramid5})
    {
        const auto coordinates = E::GetStandardCoord(type);
        const Q::P1GeometryView shape(type, coordinates.data(), coordinates.cols());
        CHECK(shape.GetCapabilities().firstOrder);
        CHECK(shape.GetCapabilities().nodes == E::Element{type}.GetNumNodes());
        const auto backend = shape.GetCapabilities().preparation;
        const bool mapped = type == E::Hex8 || type == E::Prism6 || type == E::Pyramid5;
        CHECK(backend == (mapped ? Q::P1Backend::Mapped : type == E::Quad4 ? Q::P1Backend::Planar
                                                                           : Q::P1Backend::Direct));
        Q::P1VolumePreparationSettings pointSettings;
        pointSettings.maximumBoundaryTriangles = 0;
        const auto pointOnly = Q::PreparedP1Point::Prepare(shape, pointSettings);
        CHECK(pointOnly.ValidateGeometry() == Q::QueryStatus::Inside);
        const auto center = Q::GeometryPoint::FromCoordinates(coordinates.rowwise().mean());
        CHECK(pointOnly.PointCell(center).Contained());
        CHECK(pointOnly.ClassifyPoint(center).Contained());
        Q::PreparedSimplex::VertexCache cache;
        const auto cover = Q::PrepareP1Cover(Q::PosedGeometryView(shape, Q::RigidPose{}), cache, {});
        CHECK(std::holds_alternative<Q::PreparedP1Volume>(cover) == mapped);
        const auto bounds = shape.Bounds();
        for (DNDS::index node = 0; node < coordinates.cols(); ++node)
            for (int axis = 0; axis < 3; ++axis)
            {
                CHECK(bounds.lower[axis] <= coordinates(axis, node));
                CHECK(bounds.upper[axis] >= coordinates(axis, node));
            }
        CHECK(shape.ReferenceMap({.1, .1, .1}).allFinite());
        CHECK(shape.Jacobian({.1, .1, .1}).allFinite());
        if (type == E::Hex8 || type == E::Prism6 || type == E::Pyramid5)
        {
            CHECK(shape.ValidateGeometry() == Q::QueryStatus::Unsupported);
            CHECK(shape.PointCell({0, 0, 0}).status == Q::QueryStatus::Unsupported);
            CHECK(shape.CellBox(bounds) == Q::QueryStatus::Unsupported);
        }
    }
    for (auto type : {E::Line3, E::Tri6, E::Quad9, E::Tet10, E::Hex27, E::Prism18, E::Pyramid14})
    {
        const auto coordinates = E::GetStandardCoord(type);
        CHECK_FALSE(Q::Capabilities(type).firstOrder);
        CHECK(Q::Capabilities(type).preparation == Q::P1Backend::Unsupported);
        CHECK_THROWS(Q::P1GeometryView(type, coordinates.data(), coordinates.cols()));
    }
    CHECK_THROWS(Q::Capabilities(E::UnknownElem));
    CHECK_THROWS(Q::Capabilities(E::ElemType(100)));
}

TEST_CASE("Cached exact poses compose without rebasing nodes or losing shared boundaries")
{
    Q::RigidCayleyPath path;
    path.dimension = 2;
    path.center = {.5, .5, 0};
    path.q1[2] = 1;
    const auto quarter = Q::RigidPose::At(path, 1);
    Q::RigidPose cumulative;
    for (int step = 0; step < 160; ++step)
    {
        path.q0[2] = double(step) / 160;
        path.q1[2] = double(step + 1) / 160;
        cumulative = cumulative.Then(Q::RigidPose::At(path, 1));
    }
    // Telescoping rational rotations reach the exact quarter-turn, even though
    // most input time coefficients have no exact decimal binary representation.
    CHECK(cumulative.CanonicalEncoding() == quarter.CanonicalEncoding());
    const auto end = cumulative.PointBounds({.75, .5, 0});
    CHECK(end.lower == G::tPoint(.5, .75, 0));
    CHECK(end.lower == end.upper);
    CHECK(cumulative.PreservesXY());
    CHECK(cumulative.PointInBall({.75, .5, 0}, {.5, .75, 0}, 0));
    CHECK_FALSE(cumulative.PointInBall({.75, .5, 0}, {.75, .5, 0}, .125));

    path.q0.setZero();
    path.q1[2] = .5;
    const auto pose = Q::RigidPose::At(path, 1);
    const auto a = Coordinates({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}});
    const auto b = Coordinates({{0, 0, 0}, {1, 1, 0}, {0, 1, 0}});
    const Q::PosedGeometryView first({E::Tri3, a.data(), 3}, pose), second({E::Tri3, b.data(), 3}, pose);
    const G::tPoint boundary{.375, .375, 0};
    CHECK(first.PointCellFrom(pose, boundary).status == Q::QueryStatus::Boundary);
    CHECK(second.PointCellFrom(pose, boundary).status == Q::QueryStatus::Boundary);
    const auto reference = pose.ReferencePointFrom(pose, boundary);
    CHECK(reference.lower == boundary);
    CHECK(reference.upper == boundary);
    CHECK(first.PointCellFrom(pose, {.375, std::nextafter(.375, 0.), 0}).status == Q::QueryStatus::Inside);
    CHECK(second.PointCellFrom(pose, {.375, std::nextafter(.375, 0.), 0}).status == Q::QueryStatus::Outside);
    const Q::QueryBox box{{.375, .375, 0}, {.625, .625, 0}};
    CHECK(Q::CertifySimplexUnionBox({first, second}, box, 2).status == Q::QueryStatus::Covered);
    CHECK(Q::CertifySimplexUnionBox({first, first}, box, 2).status == Q::QueryStatus::Outside);
    const Q::PosedGeometryView rotated({E::Tri3, a.data(), 3}, quarter);
    const auto explicitCoords = Coordinates({{1, 0, 0}, {1, 1, 0}, {0, 1, 0}});
    const auto actual = rotated.ClipCellBox(box);
    const auto expected = Q::P1GeometryView(E::Tri3, explicitCoords.data(), 3).ClipCellBox(box);
    CHECK(actual.status == expected.status);
    CHECK(actual.measure.lower == expected.measure.lower);
    CHECK(actual.measure.upper == expected.measure.upper);
    Q::RigidCayleyPath threeD;
    threeD.q1[0] = 1;
    CHECK_FALSE(Q::RigidPose::At(threeD, 1).PreservesXY());
    CHECK_THROWS(Q::RigidPose::At(path, 2));
}

TEST_CASE("Simplex point classification and interpolation keep exact signs and explicit field error")
{
    const auto coordinates = Coordinates({{0, 0, 0}, {2, 0, 0}, {0, 2, 0}});
    const Q::P1GeometryView triangle(E::Tri3, coordinates.data(), 3);
    const auto location = triangle.PointCell({.5, .5, 0});
    CHECK(location.status == Q::QueryStatus::Inside);
    CHECK(location.weights[0].lower == .5);
    CHECK(location.weights[1].lower == .25);
    CHECK(location.weights[2].lower == .25);
    CHECK((triangle.ReferenceMap(location.reference) - G::tPoint(.5, .5, 0)).norm() < 1e-15);
    CHECK(triangle.PointCell({1, 1, 0}).status == Q::QueryStatus::Boundary);
    CHECK(triangle.PointCell({std::nextafter(1., 2.), 1, 0}).status == Q::QueryStatus::Outside);
    CHECK(triangle.PointCell({std::nextafter(1., 0.), 1, 0}).status == Q::QueryStatus::Inside);
    CHECK(triangle.PointCell({.5, .5, std::numeric_limits<double>::denorm_min()}).status == Q::QueryStatus::Outside);
    const double values[]{2, 8, -6}, noError[]{0, 0, 0}, errors[]{.1, .1, .1};
    DNDS::real nominal = 0, nominalUncertain = 0;
    const auto interpolated = Q::InterpolateScalar(location, values, noError, 3, 0, &nominal);
    CHECK(interpolated.lower == 1.5);
    CHECK(interpolated.upper == 1.5);
    const auto uncertain = Q::InterpolateScalar(location, values, errors, 3, .05, &nominalUncertain);
    CHECK(nominal == 1.5);
    CHECK(nominalUncertain == nominal);
    CHECK(uncertain.Contains(1.35));
    CHECK(uncertain.Contains(1.65));
    CHECK(uncertain.upper - uncertain.lower > .29);
    CHECK_THROWS(Q::InterpolateScalar(location, values, errors, 2, .05));
    CHECK_THROWS(Q::InterpolateScalar(triangle.PointCell({3, 3, 0}), values, errors, 3, 0));
    const double badErrors[]{0, -1, 0};
    CHECK_THROWS(Q::InterpolateScalar(location, values, badErrors, 3, 0));

    const auto tiny = Coordinates({{0, 0, 0}, {1, 0, 0}, {0, std::numeric_limits<double>::denorm_min(), 0}});
    const Q::P1GeometryView thin(E::Tri3, tiny.data(), 3);
    CHECK(thin.ValidateGeometry() == Q::QueryStatus::Inside);
    CHECK(thin.PointCell({.5, 0, 0}).status == Q::QueryStatus::Boundary);
    const auto zero = Coordinates({{0, 0, 0}, {1, 1, 1}, {2, 2, 2}});
    CHECK(Q::P1GeometryView(E::Tri3, zero.data(), 3).ValidateGeometry() == Q::QueryStatus::Degenerate);
}

TEST_CASE("Physical affine-box distance rejects rounded candidates and retains exact thresholds")
{
    const auto identity = G::tGPoint::Identity().eval();
    const Q::QueryBox a{{0, 0, 0}, {.125, .125, .125}};
    const Q::QueryBox axial{{.25, 0, 0}, {.375, .125, .125}};
    for (int dim : {2, 3})
    {
        CHECK(Q::AffineBoxesWithinDistance(a, axial, identity, 1, dim, .125));
        CHECK_FALSE(Q::AffineBoxesWithinDistance(a, axial, identity, 1, dim, std::nextafter(.125, 0.)));
        CHECK(Q::AffineBoxesWithinDistance(a, axial, identity, 2, dim, .25));
        CHECK_FALSE(Q::AffineBoxesWithinDistance(a, axial, identity, 2, dim, std::nextafter(.25, 0.)));
        CHECK_FALSE(Q::AffineBoxesWithinDistance(a, axial, identity, 1, dim, .0625));
        CHECK(Q::AffineBoxesWithinDistance(a, {{.125, 0, 0}, {.25, .125, .125}}, identity, 1, dim, 0));
    }
    // An independent integer oracle includes axial, diagonal and 3D corner
    // distances. Fractional cutoffs deliberately straddle exact thresholds.
    for (int x = 0; x < 5; ++x)
        for (int y = 0; y < 5; ++y)
            for (int z = 0; z < 3; ++z)
                for (int radius = 0; radius < 9; ++radius)
                {
                    const Q::QueryBox b{{x / 8., y / 8., z / 8.}, {(x + 1) / 8., (y + 1) / 8., (z + 1) / 8.}};
                    const int dx = std::max(x - 1, 0), dy = std::max(y - 1, 0), dz = std::max(z - 1, 0);
                    CHECK(Q::AffineBoxesWithinDistance(a, b, identity, 1, 3, radius / 16.) ==
                          (4 * (dx * dx + dy * dy + dz * dz) <= radius * radius));
                }
    // The physical metric matters: the minimizing point need not be the
    // coordinatewise closest point once the affine axes have a cross term.
    G::tGPoint shear = identity;
    shear(0, 1) = 1;
    const Q::QueryBox origin{{0, 0, 0}, {0, 0, 0}}, strip{{1, -1, 0}, {2, 1, 0}};
    CHECK_FALSE(Q::AffineBoxesWithinDistance(origin, strip, shear, 1, 2, .7));
    CHECK(Q::AffineBoxesWithinDistance(origin, strip, shear, 1, 2, .75));
    G::tGPoint rotation = identity;
    rotation(0, 0) = rotation(1, 1) = .6;
    rotation(0, 1) = -.8;
    rotation(1, 0) = .8;
    CHECK_FALSE(Q::AffineBoxesWithinDistance(a, axial, rotation, .1, 2, .0124));
    CHECK(Q::AffineBoxesWithinDistance(a, axial, rotation, .1, 2, .0126));
}

TEST_CASE("Closed simplex-box clipping distinguishes zero-measure contact from absence")
{
    const auto triangleCoordinates = Coordinates({{0, 0, 0}, {2, 0, 0}, {0, 2, 0}});
    const Q::P1GeometryView triangle(E::Tri3, triangleCoordinates.data(), 3);
    const auto covered = triangle.ClipCellBox({{0, 0, 0}, {1, 1, 0}});
    CHECK(covered.status == Q::QueryStatus::Covered);
    CHECK(covered.measure.lower == 1);
    CHECK(covered.measure.upper == 1);
    const auto clipped = triangle.ClipCellBox({{.5, .5, 0}, {1.5, 1.5, 0}});
    CHECK(clipped.status == Q::QueryStatus::Intersects);
    CHECK(clipped.measure.lower == .5);
    CHECK(clipped.measure.upper == .5);
    const auto tangent = triangle.ClipCellBox({{1, 1, 0}, {2, 2, 0}});
    CHECK(tangent.HasContact());
    CHECK(tangent.measure.upper == 0);
    CHECK(triangle.CellBox({{1, 1, .01}, {2, 2, 1}}) == Q::QueryStatus::Outside);

    const auto tetraCoordinates = Coordinates({{0, 0, 0}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2}});
    const Q::P1GeometryView tetra(E::Tet4, tetraCoordinates.data(), 4);
    CHECK(tetra.PointCell({.25, .25, .25}).status == Q::QueryStatus::Inside);
    CHECK(tetra.PointCell({1, 1, 0}).status == Q::QueryStatus::Boundary);
    CHECK(tetra.PointCell({1, 1, std::numeric_limits<double>::denorm_min()}).status == Q::QueryStatus::Outside);
    const auto cubeClip = tetra.ClipCellBox({{0, 0, 0}, {1, 1, 1}});
    CHECK(cubeClip.status == Q::QueryStatus::Intersects);
    CHECK(cubeClip.measure.Contains(5. / 6));
    CHECK(cubeClip.measure.upper - cubeClip.measure.lower < 3e-16);
    const auto cubeCovered = tetra.ClipCellBox({{0, 0, 0}, {.5, .5, .5}});
    CHECK(cubeCovered.status == Q::QueryStatus::Covered);
    CHECK(cubeCovered.measure.lower == .125);
    CHECK(tetra.CellBox({{1, 1, 1}, {2, 2, 2}}) == Q::QueryStatus::Outside);
    const auto tetraTangent = tetra.ClipCellBox({{2, 0, 0}, {3, 1, 1}});
    CHECK(tetraTangent.HasContact());
    CHECK(tetraTangent.measure.upper == 0);
    auto inverted = tetraCoordinates;
    inverted.col(1).swap(inverted.col(2));
    CHECK(Q::P1GeometryView(E::Tet4, inverted.data(), 4).ValidateGeometry() == Q::QueryStatus::Inverted);
    auto flat = tetraCoordinates;
    flat.col(3) = flat.col(0);
    CHECK(Q::P1GeometryView(E::Tet4, flat.data(), 4).ValidateGeometry() == Q::QueryStatus::Degenerate);
}

TEST_CASE("P1 segment and embedded triangle predicates use represented geometry")
{
    const auto coordinates = Coordinates({{0, 0, 1}, {1, 1, 1}});
    const Q::P1GeometryView line(E::Line2, coordinates.data(), 2);
    CHECK(line.PointCell({.5, .5, 1}).status == Q::QueryStatus::Inside);
    CHECK(line.PointCell({1, 1, 1}).status == Q::QueryStatus::Boundary);
    CHECK(line.PointCell({.5, .5, std::nextafter(1., 2.)}).status == Q::QueryStatus::Outside);
    const auto clipped = line.ClipCellBox({{.25, 0, 1}, {.75, 1, 1}});
    CHECK(clipped.measure.Contains(std::sqrt(.5)));
    CHECK(clipped.status == Q::QueryStatus::Intersects);
    const auto triangleCoordinates = Coordinates({{0, 0, 1}, {1, 0, 1}, {0, 1, 1}});
    const Q::P1GeometryView triangle(E::Tri3, triangleCoordinates.data(), 3);
    CHECK(triangle.PointCell({.25, .25, 1}).Contained());
    CHECK_FALSE(triangle.PointCell({.25, .25, std::nextafter(1., 0.)}).Contained());
    CHECK(triangle.ClipCellBox({{0, 0, 1}, {1, 1, 1}}).measure.lower == .5);
    const auto swept = triangle.SweptBounds(.125);
    CHECK(swept.lower == G::tPoint(-.125, -.125, .875));
    CHECK(swept.upper == G::tPoint(1.125, 1.125, 1.125));
    CHECK_THROWS(triangle.SweptBounds(-1));
    const auto tinyPad = triangle.SweptBounds(std::numeric_limits<double>::denorm_min());
    CHECK(tinyPad.upper[0] > 1.);
    CHECK(tinyPad.lower[2] < 1.);
}

TEST_CASE("Exact union coverage refuses overlap-plus-gap and capped subtraction")
{
    const auto a = Coordinates({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}});
    const auto b = Coordinates({{0, 0, 0}, {1, 1, 0}, {0, 1, 0}});
    const Q::P1GeometryView first(E::Tri3, a.data(), 3), second(E::Tri3, b.data(), 3);
    const Q::QueryBox square{{0, 0, 0}, {1, 1, 0}};
    const auto partition = Q::CertifySimplexUnionBox({first, second}, square, 2);
    CHECK(partition.status == Q::QueryStatus::Covered);
    CHECK(partition.partitionCertificate);
    CHECK(partition.planeSeparatedPairs == 1);
    CHECK(partition.overlapTests == 0);
    CHECK(partition.wholeContainedCells == 2);
    CHECK(partition.boxPlaneClips == 0);
    Q::RigidCayleyPath turn;
    turn.dimension = 2;
    turn.center = {.5, .5, 0};
    turn.q1[2] = 1;
    const auto pose = Q::RigidPose::At(turn, 1);
    const auto common = Q::CertifySimplexUnionBox(std::vector<Q::PosedGeometryView>{{first, pose}, {second, pose}}, square, 2);
    CHECK(common.status == Q::QueryStatus::Covered);
    CHECK(common.materialFramePairs == 1);
    const auto separate = Q::CertifySimplexUnionBox(std::vector<Q::PosedGeometryView>{{first, pose}, {second, Q::RigidPose::At(turn, 1)}}, square, 2);
    CHECK(separate.status == Q::QueryStatus::Covered);
    CHECK(separate.materialFramePairs == 0);
    CHECK(Q::CertifySimplexUnionBox(std::vector<Q::PosedGeometryView>{{first, pose}, {first, pose}}, square, 2).status == Q::QueryStatus::Outside);
    CHECK(Q::CertifySimplexUnionBox({first, first, second}, square, 2).status == Q::QueryStatus::Covered);
    // Its summed clipped area equals the box area, but half the box is absent.
    const auto falseSum = Q::CertifySimplexUnionBox({first, first}, square, 2);
    CHECK(falseSum.status == Q::QueryStatus::Outside);
    CHECK_FALSE(falseSum.partitionCertificate);
    CHECK(falseSum.overlapTests > 0);
    auto gap = b;
    gap(0, 1) = std::nextafter(1., 0.);
    CHECK(Q::CertifySimplexUnionBox({first, {E::Tri3, gap.data(), 3}}, square, 2).status == Q::QueryStatus::Outside);
    const auto tiny = Coordinates({{.25, .25, 0}, {.75, .25, 0}, {.5, .75, 0}});
    const Q::P1GeometryView small(E::Tri3, tiny.data(), 3);
    CHECK(Q::CertifySimplexUnionBox({small}, square, 2, 1).status == Q::QueryStatus::Outside);
    CHECK(Q::CertifySimplexUnionBox(std::vector<Q::P1GeometryView>(8, small), square, 2, 1).status == Q::QueryStatus::Uncertain);
    CHECK_THROWS(Q::CertifySimplexUnionBox({first}, {{0, 0, 0}, {0, 1, 0}}, 2));

    std::vector<G::tSmallCoords> tetrahedra;
    std::array<unsigned, 3> order{0, 1, 2};
    do
    {
        G::tSmallCoords coordinates = G::tSmallCoords::Zero(3, 4);
        for (unsigned step = 0; step < 3; ++step)
        {
            coordinates.col(step + 1) = coordinates.col(step);
            coordinates(order[step], step + 1) = 1;
        }
        const double determinant = coordinates.col(1).dot(coordinates.col(2).cross(coordinates.col(3)));
        if (determinant < 0)
            coordinates.col(1).swap(coordinates.col(2));
        tetrahedra.push_back(std::move(coordinates));
    } while (std::next_permutation(order.begin(), order.end()));
    std::vector<Q::P1GeometryView> views;
    for (const auto &coordinates : tetrahedra)
        views.emplace_back(E::Tet4, coordinates.data(), 4);
    const Q::QueryBox cube{{0, 0, 0}, {1, 1, 1}};
    const auto cubePartition = Q::CertifySimplexUnionBox(views, cube, 3);
    CHECK(cubePartition.status == Q::QueryStatus::Covered);
    CHECK(cubePartition.planeSeparatedPairs > 0);
    Q::RigidCayleyPath rotate;
    rotate.center = {.5, .5, .5};
    rotate.q1 = {.125, .25, .375};
    const auto rigid = Q::RigidPose::At(rotate, 1);
    std::vector<Q::PosedGeometryView> moved, separateFrames;
    for (const auto &cell : views)
    {
        moved.emplace_back(cell, rigid);
        separateFrames.emplace_back(cell, Q::RigidPose::At(rotate, 1));
    }
    // This inner cube lies in the radius-1/2 insphere, so any rigid rotation
    // about the cube center contains it. Shared pose and world-frame proofs
    // must both establish that independent geometric fact.
    const Q::QueryBox inner{{.375, .375, .375}, {.625, .625, .625}};
    const auto movedCover = Q::CertifySimplexUnionBox(moved, inner, 3);
    CHECK(movedCover.status == Q::QueryStatus::Covered);
    CHECK(movedCover.materialFramePairs > 0);
    const auto separateCover = Q::CertifySimplexUnionBox(separateFrames, inner, 3);
    CHECK(separateCover.status == Q::QueryStatus::Covered);
    CHECK(separateCover.materialFramePairs == 0);
    CHECK(Q::CertifySimplexUnionBox(views, {{.25, .25, .25}, {.75, .75, .75}}, 3).status == Q::QueryStatus::Covered);
    // The lower corner is on an internal diagonal. The closed exterior
    // misses this query and opposite incidences cancel on the diagonal.
    const auto interior = Q::CertifySimplexUnionBox(views, inner, 3);
    CHECK(interior.status == Q::QueryStatus::Covered);
    CHECK(interior.boxPlaneClips == 0);
    CHECK_FALSE(interior.partitionCertificate);
    for (const auto &view : views)
    {
        const auto cell = Q::PreparedSimplex::Prepare(view);
        for (const auto &point : {inner.lower, inner.upper, cube.lower, cube.upper, G::tPoint{-.5, 0, 0}})
            CHECK(cell.ClassifyPoint(Q::GeometryPoint::FromCoordinates(point)) == cell.PointCell(point).status);
    }
    views.pop_back();
    CHECK(Q::CertifySimplexUnionBox(views, inner, 3).status == Q::QueryStatus::Outside);
    CHECK(Q::CertifySimplexUnionBox(views, cube, 3).status == Q::QueryStatus::Outside);
    CHECK(Q::CertifySimplexUnionBox({first}, cube, 3).status == Q::QueryStatus::Unsupported);
}
