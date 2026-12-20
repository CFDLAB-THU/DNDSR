#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "Geom/SizeField/SizeField.hpp"
#include "Geom/Cartesian/SizeField.hpp"
#include <cmath>
#include <limits>
#include <type_traits>

namespace G = DNDS::Geom;
namespace Q = G::ElementsGeometry;
namespace S = G::Sizing;
namespace C = G::Cartesian;
using Relation = G::RegionBoxRelation;

static_assert(std::is_same_v<C::Box<2>, G::AxisAlignedBox<2>>);
static_assert(std::is_same_v<C::SizeEnvelope, S::SizeEnvelope>);
static_assert(std::is_same_v<C::SizeField<3>, S::SizeField<3>>);

TEST_CASE("Analytic spheres retain whole-box and exact tangent decisions")
{
    const auto disk = G::AnalyticRegion::Sphere(2, G::tPoint::Zero(), 1);
    CHECK(disk.Classify({{-.25, -.25, 0}, {.25, .25, 0}}) == Relation::Inside);
    CHECK(disk.Classify({{1, 0, 0}, {1, 0, 0}}) == Relation::Inside);
    CHECK(disk.Classify({{1, 0, 0}, {2, 0, 0}}) == Relation::Uncertain);
    const double exterior = std::nextafter(1., std::numeric_limits<double>::infinity());
    CHECK(disk.Classify({{exterior, 0, 0}, {exterior, 0, 0}}) == Relation::Outside);
    const auto sphere = G::AnalyticRegion::Sphere(3, {0, 0, 0}, 1);
    CHECK(sphere.Classify({{.8, .8, 0}, {.8, .8, 0}}) == Relation::Outside);
    CHECK(sphere.Classify({{-.25, -.25, -.25}, {.25, .25, .25}}) == Relation::Inside);
    // Exact squared comparisons must not overflow fp64 intermediate r*r.
    const double huge = 1e200;
    const auto hugeSphere = G::AnalyticRegion::Sphere(3, {0, 0, 0}, huge);
    CHECK(hugeSphere.Classify({{huge, 0, 0}, {huge, 0, 0}}) == Relation::Inside);
}

TEST_CASE("Posed boxes and finite cylinders distinguish radial and cap geometry")
{
    G::AnalyticFrame quarterTurn;
    quarterTurn.origin = {2, 3, 0};
    quarterTurn.axes << 0, -1, 0, 1, 0, 0, 0, 0, 1;
    const auto box = G::AnalyticRegion::Box(2, {.5, 1, 0}, quarterTurn);
    CHECK(box.Bounds().lower == G::tPoint(1, 2.5, 0));
    CHECK(box.Bounds().upper == G::tPoint(3, 3.5, 0));
    CHECK(box.Classify({{1.25, 2.75, 0}, {2.75, 3.25, 0}}) == Relation::Inside);
    CHECK(box.Classify({{2, 3.75, 0}, {2, 4, 0}}) == Relation::Outside);

    G::AnalyticFrame axisAlongX;
    axisAlongX.axes << 0, 0, 1, 0, 1, 0, -1, 0, 0;
    const auto cylinder = G::AnalyticRegion::Cylinder(3, .5, 1, axisAlongX);
    CHECK(cylinder.Classify({{-.5, -.125, -.125}, {.5, .125, .125}}) == Relation::Inside);
    CHECK(cylinder.Classify({{1.125, 0, 0}, {1.25, 0, 0}}) == Relation::Outside);
    CHECK(cylinder.Classify({{0, .4, .4}, {0, .4, .4}}) == Relation::Outside);
    CHECK(cylinder.Classify({{0, .5, 0}, {0, .5, 0}}) == Relation::Inside);
    const auto rectangle = G::AnalyticRegion::Cylinder(2, .5, 1);
    CHECK(rectangle.Classify({{.49, .9, 0}, {.49, .9, 0}}) == Relation::Inside);
    CHECK(rectangle.Classify({{.6, 0, 0}, {.6, 0, 0}}) == Relation::Outside);
}

TEST_CASE("Minimum size fields preserve straddling bounds and primitive independence")
{
    const auto circle = G::AnalyticRegion::Sphere(2, {0, 0, 0}, 1);
    const auto cap = S::RegionSize<2>(circle, .125, 1., 11);
    const auto coarse = S::ConstantSize<2>(.5, 12);
    const auto first = S::MinimumSizeField<2>({cap, coarse}, 17);
    const auto reversed = S::MinimumSizeField<2>({coarse, cap}, 17);
    const G::AxisAlignedBox<2> crossing{{.75, 0}, {1.25, 0}};
    const auto bounds = first(crossing);
    CHECK(bounds.lower == .125);
    CHECK(bounds.upper == .5);
    CHECK(bounds.version == 17);
    CHECK(reversed(crossing).lower == bounds.lower);
    CHECK(reversed(crossing).upper == bounds.upper);
    CHECK(first({{0, 0}, {0, 0}}).upper == .125);
    CHECK(first({{2, 2}, {3, 3}}).lower == .5);
    const auto reverseCap = S::RegionSize<2>(circle, 1., .25);
    CHECK(reverseCap(crossing).lower == .25);
    CHECK(reverseCap(crossing).upper == 1.);

    // A cell-center sample misses this fine feature, but a box query cannot.
    const auto small = S::RegionSize<2>(G::AnalyticRegion::Sphere(2, {.9, .9, 0}, .01), .025, 1.);
    CHECK(small({{.5, .5}, {.5, .5}}).lower == 1.);
    CHECK(small({{0, 0}, {1, 1}}).lower == .025);
    // Compatibility keeps the original closed/degenerate box-cap behavior.
    const auto pointCap = C::BoxSize<2>({{.5, .5}, {.5, .5}}, .125, 1.);
    CHECK(pointCap({{.5, .5}, {.5, .5}}).upper == .125);
    CHECK(pointCap({{0, 0}, {1, 1}}).lower == .125);
}

TEST_CASE("Whole-cell sizing accepts conservative boxes from a rotated Cartesian root")
{
    C::CartesianRoot<2> root;
    root.origin = {-1, -2};
    root.side = 4;
    const double angle = .37;
    root.axes = {{{std::cos(angle), -std::sin(angle)}, {std::sin(angle), std::cos(angle)}}};
    const C::RootQueryGeometry<2> geometry(root, 8);
    G::AnalyticFrame frame;
    const auto center = root.World({.5, .5});
    frame.origin = {center[0], center[1], 0};
    frame.axes << root.axes[0][0], root.axes[0][1], 0,
        root.axes[1][0], root.axes[1][1], 0, 0, 0, 1;
    const auto region = G::AnalyticRegion::Box(2, {3, 3, 0}, frame);
    const auto field = S::RegionSize<2>(region, .25, 1.);
    for (uint32_t y = 0; y < 4; ++y)
        for (uint32_t x = 0; x < 4; ++x)
        {
            const G::DyadicTree::DyadicNodeKey<2> key{{x * 64, y * 64}, 2};
            const auto bounds = geometry.CellBounds(key);
            CHECK(region.Classify(bounds) == Relation::Inside);
            const auto size = field({{bounds.lower[0], bounds.lower[1]}, {bounds.upper[0], bounds.upper[1]}});
            CHECK(size.lower == .25);
            CHECK(size.upper == .25);
        }
}

TEST_CASE("Three-dimensional region minima reuse box sphere and capped-cylinder geometry")
{
    const auto box = S::RegionSize<3>(G::AnalyticRegion::Box(3, {1, 1, 1}), .5, 1.);
    const auto sphere = S::RegionSize<3>(G::AnalyticRegion::Sphere(3, {0, 0, 0}, .75), .25, 1.);
    const auto cylinder = S::RegionSize<3>(G::AnalyticRegion::Cylinder(3, .25, .5), .125, 1.);
    const auto field = S::MinimumSizeField<3>({S::ConstantSize<3>(1.), box, sphere, cylinder}, 9);
    CHECK(field({{0, 0, 0}, {0, 0, 0}}).upper == .125);
    CHECK(field({{.375, .375, 0}, {.375, .375, 0}}).upper == .25);
    CHECK(field({{.875, .875, 0}, {.875, .875, 0}}).upper == .5);
    CHECK(field({{2, 2, 2}, {3, 3, 3}}).lower == 1.);
    const auto crossing = field({{.125, 0, 0}, {.875, 0, 0}});
    CHECK(crossing.lower == .125);
    CHECK(crossing.upper == .5);
    CHECK(crossing.version == 9);
}

TEST_CASE("Analytic sizing rejects invalid dimensions sizes frames and callback envelopes")
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (double bad : {0., -1., nan, inf})
    {
        CHECK_THROWS(S::ConstantSize<2>(bad));
        CHECK_THROWS(S::BoxSize<2>({{0, 0}, {1, 1}}, bad, 1.));
        CHECK_THROWS(G::AnalyticRegion::Sphere(3, {0, 0, 0}, bad));
        CHECK_THROWS(G::AnalyticRegion::Cylinder(3, 1., bad));
    }
    CHECK_THROWS(G::AnalyticRegion::Box(2, {1, 1, 1}));
    CHECK_THROWS(G::AnalyticRegion::Sphere(2, {0, 0, 1}, 1.));
    CHECK_THROWS(G::AnalyticRegion::Sphere(1, {0, 0, 0}, 1.));
    G::AnalyticFrame invalid;
    invalid.axes(0, 0) = 2;
    CHECK_THROWS(G::AnalyticRegion::Box(3, {1, 1, 1}, invalid));
    CHECK_THROWS(S::RegionSize<2>(G::AnalyticRegion::Sphere(3, {0, 0, 0}, 1.), .125, 1.));
    CHECK_THROWS(S::MinimumSizeField<2>({}, 1));
    CHECK_THROWS(S::MinimumSizeField<2>({S::SizeField<2>{}}, 1));
    const S::SizeField<2> bad = [nan](const G::AxisAlignedBox<2> &)
    { return S::SizeEnvelope{.25, nan, 1}; };
    const auto minimum = S::MinimumSizeField<2>({S::ConstantSize<2>(1.), bad}, 2);
    CHECK_THROWS(minimum({{0, 0}, {1, 1}}));
    CHECK_THROWS(S::ConstantSize<2>(1.)({{0, nan}, {1, 1}}));
    CHECK_THROWS(S::ConstantSize<3>(1.)({{1, 0, 0}, {0, 1, 1}}));
}
