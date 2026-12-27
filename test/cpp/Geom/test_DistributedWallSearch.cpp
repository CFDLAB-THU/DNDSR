#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Geometry/WallSearch.hpp"
#include "Geom/Geometry/WallPointBatch.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <algorithm>
#include <cmath>

namespace G = DNDS::Geom;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;
using P = G::tPoint;

namespace
{
    // Count real gathers before the first matching Waitall. Repeated wall
    // selections must be eliminated before posting the BVH or CGAL directory.
    thread_local int outstandingCounts = 0, firstGroup = 0;
    thread_local bool tracing = false;
}

extern "C" int MPI_Iallgather(const void *send, int count, MPI_Datatype type, void *receive, int width,
                              MPI_Datatype receiveType, MPI_Comm comm, MPI_Request *request)
{
    if (tracing && send == MPI_IN_PLACE && width == 1 && receiveType == MPI_INT)
        ++outstandingCounts;
    return PMPI_Iallgather(send, count, type, receive, width, receiveType, comm, request);
}

extern "C" int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[])
{
    if (tracing && outstandingCounts && !firstGroup)
        firstGroup = outstandingCounts;
    return PMPI_Waitall(count, requests, statuses);
}

static P Point(double x, double y, double z = 0) { return P(x, y, z); }
static G::WallPatch Patch(DNDS::index id, P a, P b, P c = P::Zero())
{
    G::WallPatch p;
    p.source = id;
    p.xyz.col(0) = a;
    p.xyz.col(1) = b;
    p.xyz.col(2) = c;
    return p;
}
static P Segment(P p, P a, P b)
{
    P e = b - a;
    double t = std::clamp((p - a).dot(e) / e.squaredNorm(), 0., 1.);
    return a + t * e;
}
// Independent projection and edge minimization oracle, including triangle boundaries.
static P Closest(P p, const G::WallPatch &f, int vertices)
{
    P a = f.xyz.col(0), b = f.xyz.col(1), c = f.xyz.col(2);
    P best = Segment(p, a, b);
    if (vertices == 2)
        return best;
    for (P q : {Segment(p, b, c), Segment(p, c, a)})
        if ((p - q).squaredNorm() < (p - best).squaredNorm())
            best = q;
    P u = b - a, v = c - a, w = p - a;
    double uu = u.dot(u), uv = u.dot(v), vv = v.dot(v);
    double det = uu * vv - uv * uv;
    double s = (w.dot(u) * vv - w.dot(v) * uv) / det;
    double t = (w.dot(v) * uu - w.dot(u) * uv) / det;
    if (s >= 0 && t >= 0 && s + t <= 1)
    {
        P q = a + s * u + t * v;
        if ((p - q).squaredNorm() < (p - best).squaredNorm())
            best = q;
    }
    return best;
}

TEST_CASE("Joint point search keeps repeated facet IDs and query groups separate")
{
    namespace W = G::WallSearchDetail;
    auto control = R::CommunicationContext::Duplicate(mpi.comm);
    MPI_Comm part = MPI_COMM_NULL;
    const int color = mpi.rank % 2;
    MPI_Comm_split(mpi.comm, color, mpi.size - mpi.rank, &part);
    {
        const DNDS::MPIInfo group(part);
        for (const int dim : {2, 3})
        {
            G::WallSelection shared{"competition", dim, {}}, subgroup{"competition", dim, {}};
            auto make = [&](double x)
            { return Patch(71, Point(x, 0), Point(x, 1), dim == 3 ? Point(x, 0, 1) : P::Zero()); };
            if (mpi.rank == mpi.size - 1)
                shared.patches.push_back(make(0));
            if (group.rank == 0)
                subgroup.patches.push_back(make(4 + color));
            std::vector<P> a, b;
            if (mpi.rank == 0)
                a.push_back(Point(4, .25));
            if (group.rank == group.size - 1)
                b = {Point(.25, .25), Point(4 + color, .5)};
            std::vector<std::optional<W::PointSource>> sources(4);
            sources[0].emplace(W::PointSource{mpi, shared, a, 0});
            sources[1 + color].emplace(W::PointSource{group, subgroup, b, 1});
            // The fourth slot is globally absent. A query point can lie on
            // an ineligible surface even when its persistent ID is identical.
            G::WallSearchCounters counters;
            const auto results = W::PointQueryBatch(control, dim, sources, counters);
            REQUIRE(results.size() == 4);
            CHECK(results[3].owned.empty());
            CHECK(results[2 - color].owned.empty());
            REQUIRE(results[0].owned.size() == a.size());
            REQUIRE(results[1 + color].owned.size() == b.size());
            if (!a.empty())
            {
                const auto &hit = results[0].owned.front();
                CHECK(hit.Certified());
                CHECK(hit.source == 71);
                CHECK(hit.distance == 4.);
            }
            if (!b.empty())
            {
                const auto &hits = results[1 + color].owned;
                CHECK(hits[0].Certified());
                CHECK(hits[0].distance == 3.75 + color);
                CHECK(hits[1].Certified());
                CHECK(hits[1].distance == 0.);
            }
        }
    }
    MPI_Comm_free(&part);
}

TEST_CASE("Joint BVH preserves mesh order and certified ties with independent budgets")
{
    namespace W = G::WallSearchDetail;
    const auto control = R::CommunicationContext::Duplicate(mpi.comm);
    MPI_Comm forward = MPI_COMM_NULL, reverse = MPI_COMM_NULL;
    const int color = mpi.rank < 2 ? 0 : MPI_UNDEFINED;
    MPI_Comm_split(mpi.comm, color, mpi.rank, &forward);
    MPI_Comm_split(mpi.comm, color, mpi.size - mpi.rank, &reverse);
    {
        // The same identities represent different walls in two reversed
        // memberships. Only rank 0 queries. Extra ranks have no mesh at all.
        G::WallSelection lower{"a", 2, {}}, upper{"b", 2, {}}, absent{"empty", 2, {}};
        if (mpi.rank == std::min(1, mpi.size - 1))
            for (int id = 23; id > 0; --id)
            {
                lower.patches.push_back(Patch(id, Point(0, 0), Point(1, 0)));
                upper.patches.push_back(Patch(id, Point(0, 2), Point(1, 2)));
            }
        std::vector<P> points;
        if (!mpi.rank)
            points = {Point(.25, .5), Point(.75, 0)};
        G::WallSearchOptions small, wide;
        small.prefixDepth = 0;
        small.requestBytes = 8;
        small.replyBytes = 208;
        wide.prefixDepth = 1;
        wide.replyBytes = 832;
        std::vector<std::optional<W::DistributedSource>> inputs(4);
        if (mpi.rank < 2)
        {
            const DNDS::MPIInfo a(forward), b(reverse);
            inputs[0].emplace(W::DistributedSource{a, lower, points, small, 0, 1});
            inputs[2].emplace(W::DistributedSource{b, upper, points, wide, 1});
            inputs[3].emplace(W::DistributedSource{b, absent, points, wide, 0});
        }
        G::WallSearchCounters joint;
        // Reject an undersized prefix and mismatched member metadata,
        // then retry all groups on the same control context.
        wide.prefixBytes = 8;
        CHECK_THROWS(W::DistributedBatch(control, inputs, joint));
        wide.prefixBytes = 832;
        if (mpi.size > 1)
        {
            small.replyDepth = mpi.rank ? 1 : 2;
            CHECK_THROWS(W::DistributedBatch(control, inputs, joint));
            small.replyDepth = 2;
        }
        const auto result = W::DistributedBatch(control, inputs, joint);
        REQUIRE(result.size() == inputs.size());
        CHECK(result[1].owned.empty());
        CHECK(joint.requestBytes == result[0].counters.requestBytes + result[2].counters.requestBytes);
        CHECK(joint.replyBytes == result[0].counters.replyBytes + result[2].counters.replyBytes);
        CHECK(result[0].counters.peakOwnerBytes <= uint64_t(small.replyBytes));
        CHECK(result[2].counters.peakOwnerBytes <= uint64_t(wide.replyBytes));
        CHECK(joint.peakOwnerBytes <= uint64_t(wide.replyBytes));
        if (mpi.rank < 2)
            for (size_t slot : {0, 2, 3})
            {
                const auto &input = *inputs[slot];
                const auto one = W::Distributed(R::CommunicationContext::Duplicate(input.mpi.comm), input.wall, input.points,
                                                input.options, input.concurrency, input.pointBatchSize);
                REQUIRE(result[slot].owned.size() == points.size());
                REQUIRE(one.owned.size() == points.size());
                for (size_t i = 0; i < points.size(); ++i)
                {
                    const auto &hit = result[slot].owned[i], &expected = one.owned[i];
                    CHECK(hit.source == expected.source);
                    CHECK(hit.piece == expected.piece);
                    CHECK(hit.displacement == expected.displacement);
                    CHECK(hit.distance == expected.distance);
                    CHECK(hit.absoluteError == expected.absoluteError);
                    if (slot == 3)
                        CHECK_FALSE(hit.Available());
                    else
                    {
                        CHECK(hit.Certified());
                        CHECK(hit.source == 1);
                        CHECK(hit.distance == std::abs(points[i][1] - double(slot)));
                    }
                }
            }
        if (!mpi.rank && mpi.size > 1)
        {
            CHECK(result[0].counters.peakRemoteFacets == 2);
            CHECK(result[0].counters.acquiredFacets == 46);
            CHECK(result[2].counters.acquiredFacets == 23);
        }
    }
    if (forward != MPI_COMM_NULL)
        MPI_Comm_free(&forward);
    if (reverse != MPI_COMM_NULL)
        MPI_Comm_free(&reverse);
}

static void Exercise(const std::vector<G::WallPatch> &all, int vertices)
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection source;
    source.name = "oracle";
    source.vertices = vertices;
    // Shift owners, leaving empty owners when there are more ranks than facets.
    for (size_t i = 0; i < all.size(); ++i)
        if (int((i + 1) % mpi.size) == mpi.rank)
            source.patches.push_back(all[i]);
    std::vector<P> points;
    // Some ranks serve only: they must participate in all collective rounds.
    if (mpi.rank == 0)
    {
        points = {Point(.25, .25, .8), Point(.5, .5, .000000001), Point(2, 1, .3), Point(-.2, .4, -.1)};
        for (int i = 0; i < 64; ++i)
            points.push_back(Point(.25, .25, .8));
    }
    for (int execution : {0, 1, 2})
        for (int prefix : {0, 2})
            for (int depth : {1, 2})
            {
                G::WallSearchOptions options;
                options.prefixDepth = prefix;
                options.replyDepth = depth;
                options.requestBytes = 8;
                options.replyBytes = 208;
                auto result = G::WallSearchDetail::Distributed(context, source, points, options, execution);
                REQUIRE(result.owned.size() == points.size());
                CHECK(result.counters.peakOwnerBytes <= uint64_t(options.replyBytes));
                CHECK(result.counters.acquiredFacets <= all.size() - source.patches.size());
                for (size_t i = 0; i < points.size(); ++i)
                {
                    double minimum = 1e100;
                    for (const auto &f : all)
                        minimum = std::min(minimum, (points[i] - Closest(points[i], f, vertices)).norm());
                    const auto &hit = result.owned[i];
                    CHECK(hit.Available());
                    CHECK(hit.distance == doctest::Approx(hit.displacement.norm()).epsilon(1e-12));
                    CHECK(hit.distance == doctest::Approx(minimum).epsilon(1e-10));
                    CHECK(hit.Certified());
                    CHECK(std::abs(hit.distance - minimum) <= hit.absoluteError + 1e-12);
                    if (vertices == 2 && points[i][1] == .5)
                        CHECK(hit.source == 3);
                    auto found = std::find_if(all.begin(), all.end(), [&](const auto &f)
                                              { return f.source == hit.source && f.piece == hit.piece; });
                    REQUIRE(found != all.end());
                    CHECK((hit.displacement - (points[i] - Closest(points[i], *found, vertices))).norm() < 1e-10);
                }
            }
}

TEST_CASE("Distributed wall search agrees with independent segment and triangle projection")
{
    Exercise({Patch(7, Point(0, 0), Point(1, 0)), Patch(3, Point(0, 1), Point(1, 1))}, 2);
    // Warped fan represented by actual triangles, not a planar polygon approximation.
    P a = Point(0, 0, 0), b = Point(1, 0, 0), c = Point(1, 1, .2), d = Point(0, 1, 0), m = Point(.5, .5, .05);
    Exercise({Patch(40, a, b, m), Patch(10, b, c, m), Patch(30, c, d, m), Patch(20, d, a, m)}, 3);
}

TEST_CASE("Empty wall and collective invalid controls permit retry")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection source;
    source.vertices = 2;
    std::vector<P> points{Point(.2, .3)};
    G::WallSearchOptions options;
    options.requestBytes = 0;
    CHECK_THROWS(G::WallSearchDetail::Distributed(context, source, points, options, 0));
    options.requestBytes = 8;
    auto result = G::WallSearchDetail::Distributed(context, source, points, options, 0);
    REQUIRE(result.owned.size() == 1);
    CHECK_FALSE(result.owned[0].Available());
    CHECK(result.owned[0].absoluteError == -1);
}

TEST_CASE("Arbitrary point wall search accepts empty local batches and reuses identical selections")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection wall{"first", 2, {}};
    if (mpi.rank == mpi.size - 1)
        wall.patches.push_back(Patch(42, Point(0, 0), Point(1, 0)));
    auto duplicate = wall;
    duplicate.name = "second";
    std::vector<P> points;
    if (mpi.rank == 0)
        points = {Point(.25, .5), Point(2, 0)};
    G::WallSearchOptions options;
    options.backend = "distributedBVH";
    const auto results = G::SearchWallDistance(context, {wall, duplicate}, points, options);
    const auto batched = G::SearchWallDistance(context, {wall}, points, options, 0, 1);
    REQUIRE(results.size() == 2);
    CHECK(results[1].name == "second");
    CHECK(results[1].counters.rounds == 0);
    REQUIRE(results[0].owned.size() == points.size());
    REQUIRE(results[1].owned.size() == points.size());
    REQUIRE(batched.size() == 1);
    REQUIRE(batched[0].owned.size() == points.size());
    for (size_t i = 0; i < points.size(); ++i)
    {
        CHECK(results[0].owned[i].Certified());
        CHECK(results[0].owned[i].source == 42);
        CHECK(results[0].owned[i].distance == doctest::Approx(i == 0 ? .5 : 1.));
        CHECK(results[1].owned[i].distance == results[0].owned[i].distance);
        CHECK(batched[0].owned[i].distance == results[0].owned[i].distance);
        CHECK(batched[0].owned[i].source == results[0].owned[i].source);
    }
    if (mpi.size > 1 && mpi.rank == 0)
        CHECK(batched[0].counters.refetchedFacets == 1);
}

TEST_CASE("Wall catalog batches distinct selections and preserves roles on retry")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection a{"lower", 2, {}}, b{"upper", 2, {}}, face{"side", 3, {}};
    if (mpi.rank == mpi.size - 1)
    {
        // Same persistent IDs, different represented geometry, with all
        // differences on a single rank.
        a.patches.push_back(Patch(71, Point(0, 0), Point(1, 0)));
        b.patches.push_back(Patch(71, Point(0, 2), Point(1, 2)));
        face.patches.push_back(Patch(71, Point(3, 0), Point(3, 1), Point(3, 0, 1)));
    }
    auto duplicate = b;
    duplicate.name = "also upper";
    std::vector<P> points;
    if (!mpi.rank)
        points.push_back(Point(.5, .25));
    G::WallSearchOptions options;
    options.replyBytes = 208;
    if (mpi.size > 1)
    {
        auto bad = duplicate;
        if (!mpi.rank)
            bad.name = "unknown";
        CHECK_THROWS(G::SearchWallDistance(context, {a, b, bad, face}, points, options));
    }
    for (const auto &backend : {"legacyReplicated", "pointQuery", "distributedBVH"})
    {
        options.backend = backend;
        outstandingCounts = firstGroup = 0;
        tracing = true;
        const auto result = G::SearchWallDistance(context, {a, b, duplicate, face}, points, options,
                                                  0, options.backend == "distributedBVH" ? 1 : 0);
        tracing = false;
        if (options.backend != "pointQuery")
            CHECK(firstGroup == 3);
        REQUIRE(result.size() == 4);
        CHECK(result[2].name == duplicate.name);
        CHECK(result[2].counters.requestedIds == 0);
        CHECK(result[2].counters.replyBytes == 0);
        const std::array<double, 4> distances{.25, 1.75, 1.75, 2.5};
        for (size_t i = 0; i < result.size(); ++i)
        {
            REQUIRE(result[i].owned.size() == points.size());
            if (!points.empty())
            {
                const auto &hit = result[i].owned.front();
                CHECK(hit.source == 71);
                CHECK(hit.distance == distances[i]);
                CHECK(hit.Certified() == (options.backend != "legacyReplicated"));
            }
        }
    }
}

TEST_CASE("Streamed wall batches preserve exact ties across a bounded remote cache")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection wall{"coincident", 2, {}};
    if (mpi.rank == mpi.size - 1)
        for (int i = 23; i > 0; --i)
            wall.patches.push_back(Patch(i, Point(0, 0), Point(1, 0)));
    std::vector<P> points;
    if (mpi.rank == 0)
        points = {Point(.25, .5), Point(.75, 0)};
    G::WallSearchOptions options;
    options.backend = "distributedBVH";
    options.prefixDepth = 0;
    options.replyBytes = 2 * 13 * 8;
    const auto rows = G::SearchWallDistance(context, {wall}, points, options, 0, 1);
    if (mpi.rank == 0)
    {
        const auto &result = rows.front();
        REQUIRE(result.owned.size() == 2);
        CHECK(result.owned[0].source == 1);
        CHECK(result.owned[1].source == 1);
        CHECK(result.owned[0].distance == .5);
        CHECK(result.owned[1].distance == 0);
        if (mpi.size > 1)
        {
            CHECK(result.counters.peakRemoteFacets == 2);
            CHECK(result.counters.acquiredFacets == 46);
            CHECK(result.counters.refetchTrackingEvictions > 0);
        }
    }
}

TEST_CASE("Wall uncertainty covers translated subcell distances and stable tied witnesses")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const double origin = std::ldexp(1., 26);
    const double adjacent = std::nextafter(origin, std::numeric_limits<double>::infinity());
    const auto a = Point(origin, origin), b = Point(origin + 1, origin);
    for (int shift : {0, 1})
    {
        G::WallSelection source{"translated", 2, {}};
        for (int id : {9, 2})
            if ((id + shift) % mpi.size == mpi.rank)
            {
                auto &p = source.patches.emplace_back();
                p.source = id;
                p.xyz.col(0) = a;
                p.xyz.col(1) = b;
            }
        const std::vector<P> samples{Point(origin + .5, adjacent), a};
        const auto out = G::WallSearchDetail::Distributed(context, source, samples, {}, 0);
        REQUIRE(out.owned.size() == 2);
        for (size_t i = 0; i < 2; ++i)
        {
            const auto &hit = out.owned[i];
            CHECK(hit.Certified());
            CHECK(hit.source == 2);
            CHECK(std::abs(hit.distance - (i == 0 ? adjacent - origin : 0.)) <= hit.absoluteError);
        }
    }
    G::NodalWallHit absent;
    absent.AddError(1.);
    CHECK(absent.absoluteError == G::NodalWallHit::unavailable);
    CHECK_FALSE(absent.Certified());
    absent.absoluteError = -2;
    CHECK_THROWS(absent.AddError(0.));
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    DNDS::MPI::Finalize();
    return result;
}
