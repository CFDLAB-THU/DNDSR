#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "BoundaryWallFixture.hpp"
#include "Geom/Cartesian/PreparedWallSizing.hpp"
#include <map>
#include <set>

namespace G = DNDS::Geom;
namespace C = G::Cartesian;
namespace D = G::DyadicTree;
namespace R = DNDS::Runtime;
namespace Q = G::ElementsGeometry;
namespace W = BoundaryWallTest;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

namespace
{
    template <int dim>
    C::Box<dim> BoxValue(const Q::QueryBox &box)
    {
        C::Box<dim> value;
        std::copy_n(box.lower.data(), dim, value.lower.begin());
        std::copy_n(box.upper.data(), dim, value.upper.begin());
        return value;
    }
    template <int dim>
    Q::QueryBox QueryValue(const C::Box<dim> &box)
    {
        Q::QueryBox value;
        std::copy_n(box.lower.begin(), dim, value.lower.data());
        std::copy_n(box.upper.begin(), dim, value.upper.data());
        return value;
    }
    template <int dim>
    W::Box Body(double lower, double upper, I id)
    {
        W::Box value;
        value.lower.setZero();
        value.upper.setZero();
        for (int axis = 0; axis < dim; ++axis)
        {
            value.lower[axis] = lower;
            value.upper[axis] = upper;
        }
        value.body = id;
        return value;
    }
    /// Independent closed rectangular-face intersection. No triangle or tree
    /// predicate supplies the expected contact decision.
    template <int dim>
    bool SurfaceContact(const W::Box &body, const Q::QueryBox &query)
    {
        for (int axis = 0; axis < dim; ++axis)
            for (double plane : {body.lower[axis], body.upper[axis]})
            {
                bool intersects = query.lower[axis] <= plane && plane <= query.upper[axis];
                for (int other = 0; other < dim; ++other)
                    if (other != axis)
                        intersects = intersects && query.lower[other] <= body.upper[other] && body.lower[other] <= query.upper[other];
                if (intersects)
                    return true;
            }
        return false;
    }
    template <int dim>
    C::SizeField<dim> Oracle(std::vector<W::Box> bodies, std::vector<C::WallSizeRule> rules,
                             C::SizeField<dim> base)
    {
        return [bodies = std::move(bodies), rules = std::move(rules), base = std::move(base)](const C::Box<dim> &box)
        {
            auto envelope = base(box);
            for (const auto &rule : rules)
                for (const auto &body : bodies)
                    if (body.body == rule.body && SurfaceContact<dim>(body, C::RootQueryGeometry<dim>::Expand(QueryValue(box), rule.band)))
                        envelope.lower = std::min(envelope.lower, rule.cap);
            return envelope;
        };
    }
    template <int dim>
    std::vector<D::DyadicNodeKey<dim>> Keys(const D::DistributedDyadicTree<dim> &tree, bool parents)
    {
        std::set<D::DyadicNodeKey<dim>> unique;
        for (I row = 0; row < tree.OwnedCount(); ++row)
            if (parents)
            {
                if (const auto parent = tree.Topology().Parent(tree.OwnedNode(row)))
                    unique.insert(*parent);
            }
            else
                unique.insert(tree.OwnedNode(row));
        return {unique.begin(), unique.end()};
    }
    template <int dim>
    void Compare(const D::DistributedDyadicTree<dim> &a, const D::DistributedDyadicTree<dim> &b, unsigned level = 3)
    {
        REQUIRE(a.Topology().Height() == b.Topology().Height());
        const unsigned height = a.Topology().Height();
        const uint32_t step = uint32_t(1) << (height - level);
        const size_t side = size_t(1) << level;
        const size_t samples = size_t(1) << (dim * level);
        std::vector<std::array<uint32_t, dim>> points;
        for (size_t linear = size_t(mpi.rank); linear < samples; linear += size_t(mpi.size))
        {
            size_t rest = linear;
            std::array<uint32_t, dim> point;
            for (int axis = 0; axis < dim; ++axis)
            {
                point[axis] = uint32_t(rest % side) * step + step / 2;
                rest /= side;
            }
            points.push_back(point);
        }
        const auto aa = a.LocateLeaves(points), bb = b.LocateLeaves(points);
        const auto ra = aa.leaves.Read(), rb = bb.leaves.Read();
        for (size_t row = 0; row < points.size(); ++row)
            CHECK(ra.View()(I(row), 0).key == rb.View()(I(row), 0).key);
    }
    template <int dim>
    C::CartesianRoot<dim> Root(bool rotated)
    {
        C::CartesianRoot<dim> root;
        if (rotated)
        {
            root.origin[0] = .6;
            root.origin[1] = -.2;
            root.axes[0][0] = .6;
            root.axes[0][1] = -.8;
            root.axes[1][0] = .8;
            root.axes[1][1] = .6;
        }
        return root;
    }
    template <int dim>
    void CheckEnvelopes(D::SfcOrdering order, bool rotated)
    {
        const auto context = R::CommunicationContext::Duplicate(mpi.comm);
        const auto root = Root<dim>(rotated);
        const unsigned height = D::DyadicTopology<dim>::MaxHeight;
        // Use the logical-height limit supported by each SFC key width. The
        // represented test mesh still contains only level-two leaves.
        const auto tree = D::DistributedDyadicTree<dim>::Uniform(context, height, 2, order);
        std::vector<W::Box> bodies{Body<dim>(.125, .375, 23), Body<dim>(.5625, .8125, 41)};
        W::Fixture fixture(mpi, dim, bodies);
        const auto source = fixture.Read(G::BoundaryDistribution::ReaderOwned);
        const std::vector<C::WallSizeRule> rules{{23, .0625, .03125}, {41, .125, 0}};
        const auto cache = C::PreparedWallSizing<dim>::Prepare(source, context, rules, {1, 7});
        C::Box<dim> analytic;
        analytic.lower.fill(.4375);
        analytic.upper.fill(.5625);
        const auto base = C::MinimumSizeField<dim>({C::ConstantSize<dim>(.5, 9), C::BoxSize<dim>(analytic, .25, .5, 9)}, 9);
        const auto expected = Oracle<dim>(bodies, rules, base);
        const C::RootQueryGeometry<dim> geometry(root, height);
        for (bool parents : {false, true})
        {
            const auto keys = Keys(tree, parents);
            C::WallSizingCounters measured;
            const auto field = cache.Evaluate(tree, root, parents ? C::SizeEvaluationPhase::CandidateParents : C::SizeEvaluationPhase::FinalLeaves,
                                              keys, base, 9, &measured);
            uint64_t capped = 0;
            for (const auto &key : keys)
            {
                const auto box = BoxValue<dim>(geometry.CellBounds(key));
                const auto got = field(box), want = expected(box);
                CHECK(got.lower == want.lower);
                CHECK(got.upper == want.upper);
                CHECK(got.version == 9);
                capped += want.lower < base(box).lower;
            }
            CHECK(measured.requestedKeys == keys.size());
            CHECK(measured.localLeavesScanned == uint64_t(tree.OwnedCount()));
            CHECK(measured.cappedKeys == capped);
            CHECK(measured.peakPendingFacets <= 1);
            CHECK(measured.peakReceivedFacets <= 1);
            CHECK(measured.rankRequestMetadataBytes == uint64_t(mpi.size) * sizeof(uint64_t));
            const auto sent = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(measured.facets.sentBytes, mpi.comm);
            const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(measured.facets.receivedBytes, mpi.comm);
            CHECK(sent == received);
            C::Box<dim> unknown;
            unknown.lower.fill(7);
            unknown.upper.fill(8);
            CHECK_THROWS(field(unknown));
        }
        C::WallSizingCounters empty;
        const auto noQueries = cache.Evaluate(tree, root, C::SizeEvaluationPhase::Leaves, {}, base, 9, &empty);
        CHECK(empty.routedFacets == 0);
        CHECK(empty.servedFacets == 0);
        CHECK(empty.rounds == 0);
        C::Box<dim> absent;
        absent.lower.fill(0);
        absent.upper.fill(1);
        CHECK_THROWS(noQueries(absent));
        CHECK_NOTHROW(cache.ValidateFor(source));
        const auto replacement = fixture.Read(G::BoundaryDistribution::Even);
        CHECK_THROWS(cache.ValidateFor(replacement));
    }
    template <int dim>
    void CheckAdaptation(D::SfcOrdering order, bool rotated)
    {
        const auto context = R::CommunicationContext::Duplicate(mpi.comm);
        const auto root = Root<dim>(rotated);
        const std::vector<W::Box> bodies{Body<dim>(.3125, .6875, 23)};
        W::Fixture fixture(mpi, dim, bodies);
        const auto source = fixture.Read(G::BoundaryDistribution::Even);
        const std::vector<C::WallSizeRule> rules{{23, .125, 0}};
        const auto cache = C::PreparedWallSizing<dim>::Prepare(source, context, rules, {8, 1});
        C::SizeUpdateSettings settings;
        settings.minimumSide = .125;
        settings.maximumLevel = 3;
        settings.balanceRoundLimit = 8;
        settings.balanceMode = D::BalanceMode::Full;
        const auto base = C::ConstantSize<dim>(.5, 1);
        C::SizeUpdateCounters measured;
        std::optional<C::SizeEvaluation<dim>> final;
        auto hook = cache.Preparation();
        const auto initialized = C::InitializeTree<dim>(context, 6, order, root, base, 1, settings, &measured, hook, &final);
        const auto reference = C::InitializeTree<dim>(context, 6, order, root, Oracle<dim>(bodies, rules, base), 1, settings);
        Compare(initialized, reference);
        CHECK(initialized.IsBalanced(settings.balanceMode));
        CHECK(measured.refinementRounds > 0);
        CHECK(measured.preparationBatches >= measured.refinementRounds + 2);
        REQUIRE(final);
        CHECK_NOTHROW(final->ValidateFor(initialized, root, 1));
        const C::RootQueryGeometry<dim> geometry(root, 6);
        for (I row = 0; row < initialized.OwnedCount(); ++row)
            CHECK(std::ldexp(root.side, -int(initialized.OwnedNode(row).level)) <= final->Field()(BoxValue<dim>(geometry.CellBounds(initialized.OwnedNode(row)))).lower);
        auto differentRoot = root;
        differentRoot.origin[0] += .5;
        CHECK_THROWS(final->ValidateFor(initialized, differentRoot, 1));
        CHECK_THROWS(final->ValidateFor(initialized, root, 2));

        // Collapse all authoritative rows onto one rank, then refresh and
        // coarsen/refine through the ordinary loop. Parent ownership can differ
        // from the ownership used to prepare the former final field.
        std::vector<uint64_t> cuts(size_t(mpi.size) + 1, initialized.Topology().RootEnd());
        cuts.front() = 0;
        const auto displaced = initialized.Repartition(cuts);
        if (mpi.size > 1)
            CHECK_THROWS(final->ValidateFor(displaced, root, 1));
        const std::vector<C::WallSizeRule> relaxedRules{{23, .25, 0}};
        const auto relaxed = C::PreparedWallSizing<dim>::Prepare(source, context, relaxedRules, {8, 2});
        const auto relaxedBase = C::ConstantSize<dim>(.5, 2);
        settings.allowCoarsening = true;
        settings.redistributeRefinement = true;
        C::SizeUpdateCounters updatedCounts;
        const auto updated = C::PrepareSizeUpdate<dim>(displaced, root, relaxedBase, 2, settings, {}, &updatedCounts, {}, relaxed.Preparation(), &final);
        const auto rebuilt = C::InitializeTree<dim>(context, 6, order, root, Oracle<dim>(bodies, relaxedRules, relaxedBase), 2, settings);
        Compare(updated, rebuilt);
        CHECK(updatedCounts.coarseningRounds > 0);
        CHECK_NOTHROW(final->ValidateFor(updated, root, 2));
        CHECK(updated.IsBalanced(settings.balanceMode));
    }
}

TEST_CASE("Prepared wall size leaf and parent envelopes match independent surface boxes")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (bool rotated : {false, true})
        {
            CheckEnvelopes<2>(order, rotated);
            CheckEnvelopes<3>(order, rotated);
        }
}

TEST_CASE("Wall-driven initialization and coarsening reuse the existing adaptation loop")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckAdaptation<2>(order, true);
        CheckAdaptation<3>(order, false);
    }
}

TEST_CASE("Candidate parent wall support reaches owners without a contacting child")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const std::vector<W::Box> bodies{Body<2>(.03125, .09375, 23)};
    W::Fixture fixture(mpi, 2, bodies);
    const auto source = fixture.Read(G::BoundaryDistribution::ReaderOwned);
    const auto cache = C::PreparedWallSizing<2>::Prepare(source, context, {{23, .25, 0}}, {1, 1});
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 31, 1, order);
        const auto base = C::ConstantSize<2>(1.);
        const auto parents = Keys(tree, true);
        C::WallSizingCounters counters;
        const auto field = cache.Evaluate(tree, {}, C::SizeEvaluationPhase::CandidateParents, parents, base, 1, &counters);
        const C::RootQueryGeometry<2> geometry({}, 31);
        uint64_t noChildContact = 0;
        for (I row = 0; row < tree.OwnedCount(); ++row)
        {
            noChildContact += !SurfaceContact<2>(bodies[0], geometry.CellBounds(tree.OwnedNode(row)));
            const auto parent = *tree.Topology().Parent(tree.OwnedNode(row));
            CHECK(field(BoxValue<2>(geometry.CellBounds(parent))).lower == .25);
        }
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(noChildContact, mpi.comm) == 3);
        CHECK(counters.peakReceivedFacets <= 1);
        C::SizeUpdateSettings settings;
        settings.minimumSide = .25;
        settings.maximumLevel = 2;
        // Every sibling must veto root coarsening, including ranks whose leaf
        // has no wall hit. The resulting tree agrees with a full surface oracle.
        const auto updated = C::PrepareSizeUpdate<2>(tree, {}, base, 1, settings, {}, nullptr, {}, cache.Preparation());
        const auto reference = C::PrepareSizeUpdate<2>(tree, {}, Oracle<2>(bodies, {{23, .25, 0}}, base), 1, settings);
        Compare(updated, reference, 2);
        for (I row = 0; row < updated.OwnedCount(); ++row)
            CHECK(updated.OwnedNode(row).level > 0);
    }
}

TEST_CASE("Wall size refresh rejects invalid support and publishes only successful updates")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 2, D::SfcOrdering::Morton);
    const auto originalIdentity = tree.PublicationIdentity();
    const auto originalCount = tree.OwnedCount();
    W::Fixture fixture(mpi, 2, {Body<2>(.3125, .6875, 23)});
    const auto source = fixture.Read();
    const auto cache = C::PreparedWallSizing<2>::Prepare(source, context, {{23, .125, 0}}, {1, 1});
    const auto base = C::ConstantSize<2>(.5, 1);
    const auto keys = Keys(tree, false);
    auto invalid = keys;
    if (mpi.rank == 0 && !keys.empty())
        invalid.push_back(keys.front());
    C::WallSizingCounters previous;
    previous.requestedKeys = 123;
    CHECK_THROWS(cache.Evaluate(tree, {}, C::SizeEvaluationPhase::Leaves, invalid, base, 1, &previous));
    CHECK(previous.requestedKeys == 123);
    invalid = keys;
    if (mpi.rank == 0 && !invalid.empty())
        invalid.pop_back();
    CHECK_THROWS(cache.Evaluate(tree, {}, C::SizeEvaluationPhase::FinalLeaves, invalid, base, 1));
    CHECK_THROWS(cache.Evaluate(tree, {}, C::SizeEvaluationPhase::Leaves, keys, base, 2));
    CHECK_THROWS(cache.Evaluate(tree, {}, static_cast<C::SizeEvaluationPhase>(19), keys, base, 1));
    CHECK_THROWS(C::PreparedWallSizing<2>::Prepare(source, context, {{99, .25, 0}}));
    CHECK_THROWS(C::PreparedWallSizing<2>::Prepare(source, context, {{23, 0, 0}}));
    CHECK_THROWS(C::PreparedWallSizing<2>::Prepare(source, context, {{23, .25, -1}}));
    CHECK_THROWS(C::PreparedWallSizing<2>::Prepare(source, context, {{23, .25, 0}, {23, .125, 0}}));
    if (mpi.size > 1)
        CHECK_THROWS(C::PreparedWallSizing<2>::Prepare(source, context, {{23, mpi.rank == 0 ? .25 : .125, 0}}));

    C::SizeUpdateSettings settings;
    settings.minimumSide = .125;
    settings.maximumLevel = 3;
    settings.redistributeRefinement = true;
    C::SizeUpdateCounters before;
    before.preparationBatches = 77;
    std::optional<C::SizeEvaluation<2>> final;
    final.emplace(tree, C::CartesianRoot<2>{}, 99, C::ConstantSize<2>(1., 99));
    const C::SizePreparation<2> failed = [cache](const auto &current, const auto &root, auto phase, const auto &requested,
                                                 const auto &field, uint64_t version)
    {
        auto prepared = cache.Evaluate(current, root, phase, requested, field, version);
        current.Context()->LocalStage([&]
                                      { DNDS_check_throw_info(phase != C::SizeEvaluationPhase::FinalLeaves || current.Rank() != 0,
                                                              "injected final support failure"); });
        return prepared;
    };
    CHECK_THROWS(C::PrepareSizeUpdate<2>(tree, {}, base, 1, settings, {}, &before, {}, failed, &final));
    CHECK(tree.PublicationIdentity() == originalIdentity);
    CHECK(tree.OwnedCount() == originalCount);
    CHECK(before.preparationBatches == 77);
    REQUIRE(final);
    CHECK_NOTHROW(final->ValidateFor(tree, {}, 99));
    const C::SizePreparation<2> emptyField = [](const auto &, const auto &, auto, const auto &, const auto &, uint64_t)
    { return C::SizeField<2>{}; };
    CHECK_THROWS(C::PrepareSizeUpdate<2>(tree, {}, base, 1, settings, {}, nullptr, {}, emptyField));
    if (mpi.size > 1)
    {
        const auto inconsistent = mpi.rank == 0 ? cache.Preparation() : C::SizePreparation<2>{};
        CHECK_THROWS(C::PrepareSizeUpdate<2>(tree, {}, base, 1, settings, {}, nullptr, {}, inconsistent));
    }
    settings.maximumLevel = 2;
    CHECK_THROWS(C::PrepareSizeUpdate<2>(tree, {}, base, 1, settings, {}, nullptr, {}, cache.Preparation()));
    settings.maximumLevel = 3;
    const auto tooFine = C::PreparedWallSizing<2>::Prepare(source, context, {{23, .0625, 0}});
    CHECK_THROWS(C::PrepareSizeUpdate<2>(tree, {}, base, 1, settings, {}, nullptr, {}, tooFine.Preparation()));
    const auto recovered = C::PrepareSizeUpdate<2>(tree, {}, base, 1, settings, {}, &before, {}, cache.Preparation(), &final);
    CHECK_NOTHROW(final->ValidateFor(recovered, {}, 1));
    CHECK(before.preparationBatches != 77);
}

TEST_CASE("Prepared wall size callback retains source and finite support after owner release")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 0, D::SfcOrdering::Hilbert);
    const auto keys = Keys(tree, false);
    C::SizeField<2> field;
    C::SizePreparation<2> hook;
    {
        W::Fixture fixture(mpi, 2, {Body<2>(.25, .75, 23)});
        const auto source = fixture.Read(G::BoundaryDistribution::ReaderOwned);
        const auto owner = C::PreparedWallSizing<2>::Prepare(source, context, {{23, .25, 0}});
        field = owner.Evaluate(tree, {}, C::SizeEvaluationPhase::FinalLeaves, keys, C::ConstantSize<2>(1.), 1);
        hook = owner.Preparation();
    }
    for (const auto &key : keys)
    {
        const C::RootQueryGeometry<2> geometry({}, 6);
        CHECK(field(BoxValue<2>(geometry.CellBounds(key))).lower == .25);
    }
    C::SizeUpdateSettings settings;
    settings.minimumSide = .25;
    settings.maximumLevel = 2;
    CHECK_NOTHROW(C::PrepareSizeUpdate<2>(tree, {}, C::ConstantSize<2>(1.), 1, settings, {}, nullptr, {}, hook));
}

TEST_CASE("Wall sizing includes source Quad4 discrepancy in a zero-band cap")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    W::Fixture fixture(mpi, 3, {Body<3>(.125, .625, 23)}, true, 1.);
    const auto source = fixture.Read(G::BoundaryDistribution::ReaderOwned);
    REQUIRE(source.Bodies()[0].maximumRepresentationError > 0);
    const auto cache = C::PreparedWallSizing<3>::Prepare(source, context, {{23, .0625, 0}}, {16, 1});
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 6, 4, D::SfcOrdering::Hilbert);
    const auto field = cache.Evaluate(tree, {}, C::SizeEvaluationPhase::FinalLeaves, Keys(tree, false), C::ConstantSize<3>(1.), 1);
    const C::RootQueryGeometry<3> geometry({}, 6);
    uint64_t sampledCells = 0;
    for (I row = 0; row < tree.OwnedCount(); ++row)
    {
        const auto box = geometry.CellBounds(tree.OwnedNode(row));
        // Exact original bilinear top-face samples. The represented triangle
        // fan generally differs away from its vertices/center; source error
        // must retain cells containing these original points at band zero.
        for (double u : {.125, .25, .375, .5})
            for (double v : {.125, .25, .375, .5})
            {
                const G::tPoint point{.125 + .5 * u, .125 + .5 * v, .625 + u * v};
                if ((box.lower.array() <= point.array()).all() && (point.array() <= box.upper.array()).all())
                {
                    CHECK(field(BoxValue<3>(box)).lower == .0625);
                    ++sampledCells;
                }
            }
    }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(sampledCells, mpi.comm) >= 16);
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result;
    {
        mpi = DNDS::MPIInfo(MPI_COMM_WORLD);
        result = doctest::Context(argc, argv).run();
    }
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
