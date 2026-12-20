#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "CFV/Plans/QuadratureLayout.hpp"
#include "DNDS/Runtime/Storage/AllocationDiagnostics.hpp"
#include <array>
#include <cstdint>
#include <type_traits>

namespace F = DNDS::CFV;
namespace R = DNDS::Runtime;
using I = DNDS::index;

static_assert(std::is_trivially_copyable_v<F::UniformQuadratureView<int32_t>>);
static_assert(std::is_trivially_copyable_v<F::UniformQuadratureView<int64_t>>);
static_assert(std::is_trivially_copyable_v<F::StoredPrefixQuadratureView<int32_t>>);
static_assert(std::is_trivially_copyable_v<F::StoredPrefixQuadratureView<int64_t>>);
static_assert(std::is_aggregate_v<F::SampledScalarRows<double>>);

namespace
{
    F::QuadratureLayout Stored(std::initializer_list<F::LocalIndex> prefix)
    {
        R::Array<F::LocalIndex> values(R::RowLayout::Dense(prefix.size(), 1));
        {
            auto write = values.Write();
            std::copy(prefix.begin(), prefix.end(), write.View().data);
        }
        return F::QuadratureLayout(std::move(values));
    }
    template <class Index>
    void CheckUniformLimits()
    {
        using View = F::UniformQuadratureView<Index>;
        const I limit = std::numeric_limits<Index>::max();
        const auto terminal = View::Create(limit, 1);
        CHECK(terminal.TotalSamples() == limit);
        CHECK(terminal.Begin(limit - 1) == limit - 1);
        CHECK(terminal.End(limit - 1) == limit);
        const auto chunks = View::Create(limit / 7, 7);
        CHECK(chunks.TotalSamples() == (limit / 7) * 7);
        CHECK_THROWS(View::Create(limit / 7 + 1, 7));
        CHECK_THROWS(View::Create(limit, 2));
        CHECK_THROWS(View::Create(-1, 1));
        CHECK_THROWS(View::Create(1, -1));
        CHECK_THROWS(View::Create(1, 0));
        CHECK_THROWS(View::Create(0, 0));
        CHECK_THROWS(View::Create(0, -1));
        CHECK_THROWS(View::Create(0, 1, R::Device::Unspecified()));
        CHECK(View::Create(0, limit).TotalSamples() == 0);
        if constexpr (sizeof(Index) < sizeof(I))
        {
            CHECK_THROWS(View::Create(limit + 1, 1));
            CHECK_THROWS(View::Create(0, limit + 1));
        }
    }
}

TEST_CASE("Uniform quadrature terminal bounds are checked in the selected index width")
{
    CheckUniformLimits<int32_t>();
    CheckUniformLimits<int64_t>();
    const I localLimit = std::numeric_limits<F::LocalIndex>::max();
    CHECK_THROWS(F::QuadratureLayout::Uniform(localLimit / 4 + 1, 4));
    CHECK_THROWS(F::QuadratureLayout::Uniform(0, 0));
    CHECK(F::QuadratureLayout::Uniform(localLimit, 1).UniformView().TotalSamples() == localLimit);
}

TEST_CASE("Stored quadrature keeps prefix row semantics including both empty representations")
{
    F::QuadratureLayout empty;
    CHECK_FALSE(empty.IsUniform());
    CHECK(empty.RowCount() == 0);
    CHECK(empty.ParentCount() == 0);
    CHECK(empty.Layout().Width() == 1);
    CHECK(empty.Read().View().RowCount() == 0);
    {
        const auto access = empty.AcquireRead();
        CHECK(access.StoredView().PrefixLength() == 0);
        CHECK(access.StoredView().ParentCount() == 0);
        CHECK(access.StoredView().TotalSamples() == 0);
        CHECK_THROWS(access.UniformView());
    }
    auto zero = Stored({0});
    CHECK(zero.RowCount() == 1);
    CHECK(zero.ParentCount() == 0);
    CHECK(zero.AcquireRead().StoredView().TotalSamples() == 0);
    auto layout = Stored({0, 2, 2, 5});
    CHECK(layout.RowCount() == 4);
    CHECK(layout.ParentCount() == 3);
    const R::Array<F::LocalIndex> &legacy = layout;
    CHECK(legacy.RowCount() == 4);
    {
        auto write = layout.Write();
        write.View()(3, 0) = 6;
    }
    CHECK(layout.Read().View()(3, 0) == 6);
    CHECK(layout.AcquireRead().StoredView().RowSize(1) == 0);
    CHECK(layout.AcquireRead().StoredView().TotalSamples() == 6);
    auto copied = layout.To(R::Device::Host(), R::ExecutionContext::Host());
    CHECK_FALSE(copied.Same(layout));
    CHECK(copied.Offsets().Identity() != layout.Offsets().Identity());
    CHECK(copied.Read().View()(3, 0) == 6);
}

TEST_CASE("Typed quadrature scopes retain prefix leases through owner replacement")
{
    auto layout = Stored({0, 2, 2, 5});
    auto alias = layout;
    CHECK(alias.Same(layout));
    {
        const auto read = layout.AcquireRead();
        CHECK_THROWS(alias.Write());
        layout = F::QuadratureLayout::Uniform(7, 4);
        CHECK(read.StoredView().ParentCount() == 3);
        CHECK(read.StoredView().End(2) == 5);
        CHECK_FALSE(alias.Same(layout));
    }
    CHECK_NOTHROW(alias.Write());
    const auto retained = [&]
    {
        auto temporary = Stored({0, 1, 3});
        return temporary.AcquireRead();
    }();
    CHECK(retained.StoredView().RowSize(0) == 1);
    CHECK(retained.StoredView().RowSize(1) == 2);
    CHECK(retained.Visit([](auto view)
                         { return I(view.TotalSamples()); }) == 3);
}

TEST_CASE("Typed sampled rows agree with legacy aggregates without a loop-time layout branch")
{
    const std::array<F::LocalIndex, 4> prefix{0, 3, 6, 9};
    std::array<double, 9> values{0, 1, 2, 3, 4, 5, 6, 7, 8};
    const F::SampledScalarRows<double> legacy{values.data(), prefix.data(), 3, R::Device::Host()};
    const auto stored = F::StoredPrefixQuadratureView<>::Create(prefix.data(), I(prefix.size()), R::Device::Host());
    const auto uniform = F::UniformQuadratureView<>::Create(3, 3);
    auto check = [&](auto view)
    {
        const auto rows = F::MakeSampledScalarRows(values.data(), view, R::Device::Host());
        rows.ValidateDevice(R::Device::Host());
        CHECK(rows.RowCount() == legacy.RowCount());
        for (I row = 0; row < rows.RowCount(); ++row)
        {
            CHECK(view.Begin(row) == row * 3);
            CHECK(view.End(row) == (row + 1) * 3);
            CHECK(rows.RowSize(row) == legacy.RowSize(row));
            for (I q = 0; q < rows.RowSize(row); ++q)
            {
                CHECK(&rows(row, q) == &legacy(row, q));
                CHECK(rows[row][q] == double(3 * row + q));
            }
        }
        CHECK_THROWS(rows.ValidateDevice(R::Device::CUDA(0)));
    };
    check(stored);
    check(uniform);
    const auto constRows = F::MakeSampledScalarRows(static_cast<const double *>(values.data()), uniform, R::Device::Host());
    static_assert(std::is_same_v<decltype(constRows(0, 0)), const double &>);
    CHECK(constRows(2, 2) == 8);
    CHECK_THROWS(F::MakeSampledScalarRows(values.data(), uniform, R::Device::CUDA(0)));
}

TEST_CASE("Uniform quadrature allocates no Runtime prefix and rejects legacy array access")
{
    struct Diagnostics
    {
        bool enabled = R::AllocationDiagnostics::Enabled();
        Diagnostics() { R::AllocationDiagnostics::Enable(); }
        ~Diagnostics()
        {
            if (!enabled)
                R::AllocationDiagnostics::Enable(false);
        }
    } diagnostics;
    const auto before = R::AllocationDiagnostics::Snapshot();
    auto layout = F::QuadratureLayout::Uniform(100000000, 4);
    const auto alias = layout;
    const auto read = layout.AcquireRead();
    CHECK(layout.ParentCount() == 100000000);
    CHECK(read.UniformView().TotalSamples() == 400000000);
    CHECK(read.Visit([](auto view)
                     { return I(view.TotalSamples()); }) == 400000000);
    CHECK_THROWS(layout.Offsets());
    CHECK_THROWS(layout.Read());
    CHECK_THROWS(layout.Write());
    CHECK_THROWS(layout.Layout());
    CHECK_THROWS(layout.RowCount());
    CHECK_THROWS(read.StoredView());
    layout.SetName("test/uniform-no-allocation", DNDS_ALLOCATION_SITE());
    CHECK(alias.Same(layout));
    const auto after = R::AllocationDiagnostics::Snapshot();
    CHECK(after.allocations.size() == before.allocations.size());
    CHECK(after.liveBytes == before.liveBytes);
}

TEST_CASE("Quadrature residency and metadata are checked without hidden prefix materialization")
{
    F::UniformQuadratureView<> defaultUniform;
    F::StoredPrefixQuadratureView<> defaultStored;
    CHECK(defaultUniform.ParentCount() == 0);
    CHECK(defaultUniform.TotalSamples() == 0);
    CHECK(defaultStored.TotalSamples() == 0);
    CHECK_NOTHROW(defaultUniform.ValidateDevice(R::Device::Host()));
    CHECK_NOTHROW(defaultStored.ValidateDevice(R::Device::Host()));
    CHECK_THROWS(defaultUniform.ValidateDevice(R::Device::Unspecified()));
    const auto zero = F::QuadratureLayout::Uniform(0, 7);
    CHECK(zero.ParentCount() == 0);
    CHECK(zero.UniformView().TotalSamples() == 0);
    CHECK(zero.UniformView().Residency() == R::Device::Host());
    // Arithmetic placement has no allocation/backend dependency; actual CUDA
    // execution is covered separately by the CUDA test target.
    const auto device = R::Device::CUDA(0);
    const R::ExecutionContext context{device, nullptr};
    const auto placed = zero.To(device, context);
    CHECK(placed.GetDevice() == device);
    CHECK_NOTHROW(placed.AcquireRead(context));
    CHECK_THROWS(placed.AcquireRead());
    CHECK_THROWS(zero.To(device, R::ExecutionContext::Host()));
    CHECK(placed.To(R::Device::Host(), context).GetDevice() == R::Device::Host());
    CHECK_THROWS(F::StoredPrefixQuadratureView<>::Create(nullptr, 1, R::Device::Host()));
    CHECK_THROWS(F::StoredPrefixQuadratureView<>::Create(nullptr, -1, R::Device::Host()));
    F::QuadratureLayout padded(R::Array<F::LocalIndex>(R::RowLayout::Dense(3, 1, 2)));
    CHECK(padded.RowCount() == 3); // Legacy storage access is preserved.
    CHECK_NOTHROW(padded.Read());
    CHECK_THROWS(padded.AcquireRead());
}
