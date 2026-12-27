#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "DNDS/Algebra/AmgXPreconditioner.hpp"
#include "DNDS/Algebra/AmgXPreconditioner_Inverse.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace R = DNDS::Runtime;
using I = DNDS::index;

TEST_CASE("AmgX wide numeric extents require the qualified native geometric profile")
{
    using namespace DNDS::Algebra;
    constexpr auto native = AmgXPatternUse::NativeAttachment, upload = AmgXPatternUse::General;
    constexpr I rows = 1000000, narrow = 85899345, wide = narrow + 1;
    CHECK(AmgXPatternFits(rows, narrow - rows, 5, true, upload, false, 2, 0));
    CHECK_FALSE(AmgXPatternFits(rows, wide - rows, 5, true, native, true, 2, 0));
    CHECK_FALSE(AmgXPatternFits(rows, wide - rows, 5, true, upload, true, 2, 1));
    CHECK_FALSE(AmgXPatternFits(rows, wide - rows, 5, true, native, false, 2, 1));
    CHECK_FALSE(AmgXPatternFits(rows, wide - 1, 5, false, native, true, 2, 1));
    CHECK_FALSE(AmgXPatternFits(rows, wide - rows, 5, true, native, true, 8, 1));
    CHECK_FALSE(AmgXPatternFits(rows, wide - rows, 7, true, native, true, 2, 1));
    CHECK_FALSE(AmgXPatternFits(rows, wide - rows, 19, true, native, true, 2, 1));
    CHECK_FALSE(AmgXPatternFits(rows, std::numeric_limits<int>::max(), 5, true, native, true, 2, 1));
    CHECK_FALSE(AmgXPatternFits(std::numeric_limits<int>::max() / 5 + 1, 0, 5, true, native, true, 2, 1));
    CHECK_FALSE(AmgXPatternFits(86000000, 86000000, 5, true, native, true, 2, 1));
    CHECK(AmgXPatternFits(rows, wide - rows, 5, true, native, true, 2, 1));
    CHECK(AmgXPatternFits(rows, 85000000, 5, true, native, true, 4, 1));
}

TEST_CASE("Width 19 keeps the same filtered inverse across the sparse replay threshold")
{
    constexpr int width = 19, block = width * width, rows = 263;
    const auto device = R::Device::CUDA(0);
    const auto context = R::ExecutionContext::CUDA(0);
    for (const int rejected : {0, 1, 128, 129})
    {
        CAPTURE(rejected);
        R::Array<int> diagonal(R::RowLayout::Dense(rows, 1));
        R::Array<double> input(R::RowLayout::Dense(rows * block, 1));
        {
            auto d = diagonal.Write();
            auto a = input.Write();
            for (int row = 0; row < rows; ++row)
            {
                d.View()(row, 0) = rows - 1 - row;
                const bool singular = row % 2 == 0 && row / 2 < rejected;
                for (int k = 0; k < block; ++k)
                    a.View()((rows - 1 - row) * block + k, 0) = k % (width + 1) == 0 && !(singular && k == block - 1) ? 2.0 : 0.0;
            }
        }
        const auto d = diagonal.To(device);
        const auto a = input.To(device);
        R::Array<double> output(R::RowLayout::Dense(rows * block, 1), device);
        DNDS::Algebra::GuardedAmgXInverseStatistics stats;
        {
            const auto dr = d.Read(context);
            const auto ar = a.Read(context);
            auto x = output.Write(context);
            REQUIRE(DNDS::Algebra::ComputeGuardedAmgXBlockInverse(rows, width, dr.View().data, ar.View().data,
                                                                  x.View().data, &stats) == 0);
        }
        CHECK(stats.fallbackBlocks == rejected);
        CHECK(stats.svdBlocks == rejected);
        CHECK(stats.truncatedModes == rejected);
        CHECK(stats.failedRow == -1);
        const auto host = output.To(R::Device::Host());
        const auto x = host.Read();
        bool correct = true;
        for (int row = 0; row < rows; ++row)
        {
            const bool singular = row % 2 == 0 && row / 2 < rejected;
            for (int k = 0; k < block; ++k)
            {
                const double expected = k % (width + 1) == 0 && !(singular && k == block - 1) ? .5 : 0.;
                correct &= std::abs(x.View()(row * block + k, 0) - expected) < 1e-13;
            }
        }
        CHECK(correct);
    }
}

TEST_CASE("Guarded Gauss-Jordan replays exceptional original diagonals")
{
    const auto device = R::Device::CUDA(0);
    const auto context = R::ExecutionContext::CUDA(0);
    // Incomplete final groups and noncontiguous diagonals. Exercise both
    // sparse and dense replay for the large reconstruction block.
    for (const auto &[width, rows] : {std::pair{2, 47}, {3, 47}, {4, 47}, {5, 47}, {6, 47}, {7, 47}, {8, 47}, {9, 47}, {10, 47}, {19, 47}, {19, 513}})
    {
        CAPTURE(width);
        CAPTURE(rows);
        const int entries = width * width;
        R::Array<int> diagonal(R::RowLayout::Dense(rows, 1));
        R::Array<double> input(R::RowLayout::Dense((2 * rows + 1) * entries, 1));
        std::vector<double> matrices(size_t(rows) * entries);
        {
            auto d = diagonal.Write();
            auto v = input.Write();
            for (I i = 0; i < input.RowCount(); ++i)
                v.View()(i, 0) = -123;
            for (int row = 0; row < rows; ++row)
            {
                const int kind = row % 11;
                d.View()(row, 0) = 2 * (rows - 1 - row) + 1;
                double *a = matrices.data() + size_t(row) * entries;
                for (int i = 0; i < width; ++i)
                    a[i * width + i] = 1;
                if (kind == 0)
                    for (int i = 0; i < width; ++i)
                        for (int j = 0; j < width; ++j)
                            a[i * width + j] = i == j ? 4 + .1 * i : .01 * (i - 2 * j);
                if (kind == 1 || kind == 2)
                {
                    a[0] = kind == 1 ? 0 : 1e-15;
                    a[1] = a[width] = 1;
                    a[width + 1] = kind == 1 ? 0 : 1;
                }
                if (kind == 3)
                    for (int i = 0; i < entries; ++i)
                        a[i] *= 1e-15;
                if (kind == 4)
                    std::fill(a, a + entries, 0);
                if (kind == 5)
                    a[entries - 1] = 0;
                if (kind == 6)
                {
                    a[0] = 1;
                    a[1] = 1e16;
                    a[width] = 1;
                }
                if (kind == 7)
                {
                    a[0] = 1e-9;
                    a[1] = a[width] = 1;
                }
                if (kind == 8)
                    a[1] = a[width] = 1; // Rank deficient after a later pivot.
                if (kind == 9 || kind == 10)
                    for (int i = 0; i < entries; ++i)
                        a[i] *= kind == 9 ? -1.23e-4 : 1e100;
                for (int i = 0; i < entries; ++i)
                    v.View()(I(d.View()(row, 0)) * entries + i, 0) = a[i];
            }
        }
        auto d = diagonal.To(device);
        auto a = input.To(device);
        R::Array<double> output(R::RowLayout::Dense(rows * entries, 1), device);
        DNDS::Algebra::GuardedAmgXInverseStatistics statistics;
        {
            const auto dr = d.Read(context);
            const auto ar = a.Read(context);
            auto xw = output.Write(context);
            REQUIRE(DNDS::Algebra::ComputeGuardedAmgXBlockInverse(rows, width, dr.View().data, ar.View().data,
                                                                  xw.View().data, &statistics) == 0);
        }
        CHECK(statistics.fallbackBlocks > 0);
        if (width == 19)
            CHECK((statistics.fallbackBlocks <= 128) == (rows == 47));
        CHECK(statistics.rejectedPivots > 0);
        CHECK(statistics.excessiveGrowth > 0);
        CHECK(statistics.nonfiniteInputs == 0);
        CHECK(statistics.failedRow == -1);
        CHECK(statistics.svdBlocks > 0);
        CHECK(statistics.truncatedModes > 0);
        const auto host = output.To(R::Device::Host());
        const auto xr = host.Read();
        for (int row = 0; row < rows; ++row)
        {
            CAPTURE(row);
            const auto *original = matrices.data() + size_t(row) * entries;
            const auto *inverse = xr.View().data + size_t(row) * entries;
            const int kind = row % 11;
            // Independent algebraic invariant. Singular finite blocks retain
            // their normalized filtered generalized inverse, not an identity.
            for (int i = 0; i < entries; ++i)
                CHECK(std::isfinite(inverse[i]));
            if (kind == 4)
            {
                for (int i = 0; i < entries; ++i)
                    CHECK(inverse[i] == 0);
                continue;
            }
            if (kind == 6)
            {
                // Extreme scale can deliberately trigger normalized SVD
                // truncation. Verify generalized-inverse identities at that
                // scale rather than an identity the filtered modes cannot give.
                double aMax = 0, xMax = 0, axaError = 0, xaxError = 0;
                for (int q = 0; q < entries; ++q)
                {
                    aMax = std::max(aMax, std::abs(original[q]));
                    xMax = std::max(xMax, std::abs(inverse[q]));
                }
                for (int i = 0; i < width; ++i)
                    for (int j = 0; j < width; ++j)
                    {
                        double axa = 0, xax = 0;
                        for (int k = 0; k < width; ++k)
                            for (int l = 0; l < width; ++l)
                            {
                                axa += original[i * width + k] * inverse[k * width + l] * original[l * width + j];
                                xax += inverse[i * width + k] * original[k * width + l] * inverse[l * width + j];
                            }
                        axaError = std::max(axaError, std::abs(axa - original[i * width + j]));
                        xaxError = std::max(xaxError, std::abs(xax - inverse[i * width + j]));
                    }
                CHECK(xMax > 0);
                CHECK(axaError < 1e-12 * aMax);
                CHECK(xaxError < 1e-12 * xMax);
                continue;
            }
            for (int i = 0; i < width; ++i)
                for (int j = 0; j < width; ++j)
                {
                    double ax = 0, xa = 0;
                    for (int k = 0; k < width; ++k)
                    {
                        ax += original[i * width + k] * inverse[k * width + j];
                        xa += inverse[i * width + k] * original[k * width + j];
                    }
                    const double expected = kind == 5                     ? double(i == j && i < width - 1)
                                            : kind == 8 && i < 2 && j < 2 ? .5
                                                                          : double(i == j);
                    CHECK(ax == doctest::Approx(expected).epsilon(2e-10).scale(1));
                    CHECK(xa == doctest::Approx(expected).epsilon(2e-10).scale(1));
                }
        }
        for (double invalid : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()})
        {
            {
                auto w = input.Write();
                w.View()((2 * (rows - 1) + 1) * entries, 0) = invalid;
            }
            a.CopyFrom(input, context).Wait();
            const auto dr = d.Read(context);
            const auto ar = a.Read(context);
            auto xw = output.Write(context);
            CHECK(DNDS::Algebra::ComputeGuardedAmgXBlockInverse(rows, width, dr.View().data, ar.View().data,
                                                                xw.View().data, &statistics) != 0);
            CHECK(statistics.failedRow == 0);
            CHECK(statistics.nonfiniteInputs == 1);
        }
    }
}

TEST_CASE("Guarded inverse replays mixed exceptional rows across the grid-stride cap")
{
    constexpr int width = 6, entries = width * width, rows = 131103;
    const std::array<int, 3> exceptional{17, 131080, rows - 1};
    const auto isExceptional = [&](int row)
    { return std::find(exceptional.begin(), exceptional.end(), row) != exceptional.end(); };
    R::Array<int> diagonal(R::RowLayout::Dense(rows, 1));
    R::Array<double> values(R::RowLayout::Dense(I(rows) * entries, 1));
    R::Array<double> poison(values.Layout());
    {
        auto d = diagonal.Write();
        auto a = values.Write(), x = poison.Write();
        for (int row = 0; row < rows; ++row)
        {
            d.View()(row, 0) = row;
            for (int i = 0; i < width; ++i)
                for (int j = 0; j < width; ++j)
                {
                    a.View()(I(row) * entries + i * width + j, 0) =
                        isExceptional(row) && i < 2 && j < 2 ? double(i != j) : double(i == j);
                    x.View()(I(row) * entries + i * width + j, 0) = std::numeric_limits<double>::quiet_NaN();
                }
        }
    }
    const auto context = R::ExecutionContext::CUDA(0);
    auto d = diagonal.To(R::Device::CUDA(0));
    auto a = values.To(R::Device::CUDA(0)), x = poison.To(R::Device::CUDA(0));
    DNDS::Algebra::GuardedAmgXInverseStatistics statistics;
    {
        const auto dr = d.Read(context);
        const auto ar = a.Read(context);
        auto xw = x.Write(context);
        REQUIRE(DNDS::Algebra::ComputeGuardedAmgXBlockInverse(rows, width, dr.View().data,
                                                              ar.View().data, xw.View().data, &statistics) == 0);
    }
    CHECK(statistics.fallbackBlocks == 3);
    CHECK(statistics.svdBlocks == 0);
    CHECK(statistics.failedRow == -1);
    const auto host = x.To(R::Device::Host());
    const auto actual = host.Read(), original = values.Read();
    // Identity and permutation blocks are their own exact inverse; this
    // independent oracle also detects any unwritten poisoned entry.
    bool exact = true;
    for (I i = 0; i < I(rows) * entries; ++i)
        exact = exact && actual.View()(i, 0) == original.View()(i, 0);
    CHECK(exact);
}

TEST_CASE("Native flow-five AMG preserves an uncoupled zero transverse equation")
{
    constexpr I rows = 47, width = 5, entries = 3 * rows - 2;
    R::Array<int> offsets(R::RowLayout::Dense(rows + 1, 1)), columns(R::RowLayout::Dense(entries, 1));
    R::Array<double> values(R::RowLayout::Dense(entries * width * width, 1)), rhs(R::RowLayout::Dense(rows * width, 1));
    {
        auto o = offsets.Write(), c = columns.Write();
        auto a = values.Write(), b = rhs.Write();
        I entry = 0;
        for (I iRow = 0; iRow < rows; ++iRow)
        {
            o.View()(iRow, 0) = int(entry);
            for (I neighbor = std::max<I>(0, iRow - 1); neighbor <= std::min<I>(rows - 1, iRow + 1); ++neighbor)
            {
                c.View()(entry, 0) = int(neighbor);
                for (I i = 0; i < width; ++i)
                    for (I j = 0; j < width; ++j)
                        a.View()(entry * width * width + i * width + j, 0) = neighbor != iRow   ? (i == j ? -1 : 0)
                                                                             : i == j           ? 4
                                                                             : i == 3 || j == 3 ? 0
                                                                                                : -.1;
                ++entry;
            }
            for (I j = 0; j < width; ++j)
                b.View()(iRow * width + j, 0) = j == 3 ? 0 : 1 + .01 * (iRow + j);
        }
        o.View()(rows, 0) = int(entry);
        REQUIRE(entry == entries);
    }
    const auto device = R::Device::CUDA(0);
    const auto context = R::ExecutionContext::CUDA(0);
    DNDS::Algebra::AmgXSettings settings;
    SUBCASE("2D flow aggregate size") { settings.aggregateSize = 4; }
    SUBCASE("3D flow aggregate size") { settings.aggregateSize = 8; }
    DNDS::Algebra::AmgXPreconditioner provider(device, settings);
    const auto o = offsets.Read(), c = columns.Read();
    provider.SetPattern(offsets, columns, int(width));
    REQUIRE(provider.RowNumber() == rows * width);
    auto a = values.To(device), b = rhs.To(device);
    R::Array<double> x(R::RowLayout::Dense(rows * width, 1), device);
    {
        const auto ar = a.Read(context), br = b.Read(context);
        auto xw = x.Write(context);
        provider.UpdateValuesBorrowed(context, ar.View());
        provider.ApplyBorrowed(context, br.View(), xw.View());
    }
    const auto host = x.To(R::Device::Host());
    const auto xr = host.Read(), br = rhs.Read(), ar = values.Read();
    double initial = 0, residual = 0;
    for (I iRow = 0; iRow < rows; ++iRow)
    {
        CHECK(std::abs(xr.View()(iRow * width + 3, 0)) < 1e-14);
        for (I i = 0; i < width; ++i)
        {
            double defect = br.View()(iRow * width + i, 0);
            for (I k = o.View()(iRow, 0); k < o.View()(iRow + 1, 0); ++k)
                for (I j = 0; j < width; ++j)
                    defect -= ar.View()(k * width * width + i * width + j, 0) * xr.View()(c.View()(k, 0) * width + j, 0);
            initial += std::pow(br.View()(iRow * width + i, 0), 2);
            residual += defect * defect;
        }
    }
    CHECK(residual < .1 * initial);
}

TEST_CASE("Single-device AmgX applies a fixed linear local preconditioner and refreshes values")
{
    REQUIRE(DNDS::Algebra::AmgXPreconditioner::Available());
    // Each physical cell remains one native block row through aggregation,
    // restriction and smoothing, including the RANS widths six and seven.
    for (const I components : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 19})
    {
        INFO("components = ", components);
        constexpr I cells = 31;
        const I n = cells * components, nnz = 3 * cells - 2;
        R::Array<int> offsets(R::RowLayout::Dense(cells + 1, 1)), columns(R::RowLayout::Dense(nnz, 1));
        R::Array<double> hostValues(R::RowLayout::Dense(nnz * components * components, 1)), hostRhs(R::RowLayout::Dense(n, 1));
        {
            auto o = offsets.Write(), c = columns.Write();
            auto a = hostValues.Write(), r = hostRhs.Write();
            I entry = 0;
            for (I iCell = 0; iCell < cells; ++iCell)
            {
                o.View()(iCell, 0) = int(entry);
                for (I neighbor = std::max<I>(0, iCell - 1); neighbor <= std::min<I>(cells - 1, iCell + 1); ++neighbor)
                {
                    c.View()(entry, 0) = int(neighbor);
                    for (I i = 0; i < components; ++i)
                        for (I j = 0; j < components; ++j)
                            a.View()(entry * components * components + i * components + j, 0) =
                                neighbor == iCell ? (i == j ? 4 + .1 * std::max<I>(0, components - 5) : -.1) : (i == j ? -1 : 0);
                    ++entry;
                }
                for (I j = 0; j < components; ++j)
                    r.View()(iCell * components + j, 0) = 1 + .1 * (iCell * components + j);
            }
            o.View()(cells, 0) = int(entry);
            REQUIRE(entry == nnz);
        }
        const auto device = R::Device::CUDA(0);
        DNDS::Algebra::AmgXPreconditioner provider(device);
        {
            auto o = offsets.Read(), c = columns.Read();
            provider.SetPattern(offsets, columns, int(components));
        }
        auto values = hostValues.To(device), rhs = hostRhs.To(device);
        R::Array<double> solution(R::RowLayout::Dense(n, 1), device);
        auto apply = [&](bool update)
        {
            R::EagerEngine engine;
            auto stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(0));
            if (update)
                R::SubmitArrays(engine, stream, [&provider](auto context, auto a)
                                { provider.UpdateValuesBorrowed(context, a); }, R::Read(values));
            R::SubmitArrays(engine, stream, [&provider](auto context, auto r, auto z)
                            { provider.ApplyBorrowed(context, r, z); }, R::Read(rhs), R::Write(solution));
            engine.Close();
            return solution.To(R::Device::Host());
        };
        const auto first = apply(true);
        const auto firstRead = first.Read(), rRead = hostRhs.Read();
        const auto offsetRead = offsets.Read(), columnRead = columns.Read();
        double initial = 0, final = 0;
        for (I iRow = 0; iRow < n; ++iRow)
        {
            const auto v = firstRead.View();
            double residual = rRead.View()(iRow, 0);
            const I cell = iRow / components, i = iRow % components;
            for (I entry = offsetRead.View()(cell, 0); entry < offsetRead.View()(cell + 1, 0); ++entry)
            {
                const I column = columnRead.View()(entry, 0);
                for (I j = 0; j < components; ++j)
                {
                    const double value = column == cell ? (i == j ? 4 + .1 * std::max<I>(0, components - 5) : -.1) : (i == j ? -1 : 0);
                    residual -= value * v(column * components + j, 0);
                }
            }
            initial += std::pow(rRead.View()(iRow, 0), 2);
            final += residual * residual;
        }
        CHECK(final < 0.1 * initial);
        // Nonlinear setup/replacement and pMG keep multiple matrices alive.
        // AmgX Resources manages global pools: an independent resource per
        // instance used to invalidate the first matrix at creation/destruction
        // of the second. Different cycle settings must stay solver-local.
        {
            DNDS::Algebra::AmgXSettings settings;
            settings.cycles = 2;
            DNDS::Algebra::AmgXPreconditioner second(device, settings);
            second.SetPattern(offsets, columns, int(components));
            const auto valueRead = values.Read(R::ExecutionContext::CUDA(0));
            second.UpdateValuesBorrowed(R::ExecutionContext::CUDA(0), valueRead.View());
            const auto rhsRead = rhs.Read(R::ExecutionContext::CUDA(0));
            R::Array<double> other(R::RowLayout::Dense(n, 1), device);
            {
                auto write = other.Write(R::ExecutionContext::CUDA(0));
                second.ApplyBorrowed(R::ExecutionContext::CUDA(0), rhsRead.View(), write.View());
            }
            const auto hostOther = other.To(R::Device::Host());
            const auto readOther = hostOther.Read();
            for (I iRow = 0; iRow < n; ++iRow)
                CHECK(std::isfinite(readOther.View()(iRow, 0)));
        }
        // Repeated zero-start application must not retain the previous correction.
        // It must also survive retirement of the independent second solver.
        const auto again = apply(false);
        const auto againRead = again.Read();
        for (I iRow = 0; iRow < n; ++iRow)
            CHECK(againRead.View()(iRow, 0) == doctest::Approx(firstRead.View()(iRow, 0)).epsilon(1e-12));
        {
            auto a = hostValues.Write();
            for (I iRow = 0; iRow < nnz * components * components; ++iRow)
                a.View()(iRow, 0) *= 2;
        }
        values.CopyFrom(hostValues, R::ExecutionContext::CUDA(0)).Wait();
        const auto scaled = apply(true);
        const auto scaledRead = scaled.Read();
        for (I iRow = 0; iRow < n; ++iRow)
            CHECK(2 * scaledRead.View()(iRow, 0) == doctest::Approx(firstRead.View()(iRow, 0)).epsilon(1e-10));
        CHECK_THROWS(provider.ApplyBorrowed(R::ExecutionContext::Host(), {}, {}));
    }
}

TEST_CASE("Native flow and modal block inversion covers all launched thread scratch and dense entries")
{
    // The old grid-limit-sized scratch overflows beyond 256 block rows
    // (16 lanes/block); 5003 also exercises several full CTAs and a tail.
    // One uncoupled block per row makes one undamped Jacobi
    // sweep an exact solve, independently checked against a prescribed vector.
    for (I cells : {I(1), I(63), I(5003)})
        for (I n : {I(2), I(3), I(4), I(5), I(6), I(7), I(8), I(9), I(19)})
        {
            CAPTURE(n);
            CAPTURE(cells);
            R::Array<int> offsets(R::RowLayout::Dense(cells + 1, 1)), columns(R::RowLayout::Dense(cells, 1));
            R::Array<double> values(R::RowLayout::Dense(cells * n * n, 1)), rhs(R::RowLayout::Dense(cells * n, 1));
            const auto exact = [](I cell, I component)
            { return .5 + .0001 * cell + .03 * component; };
            {
                auto o = offsets.Write(), c = columns.Write();
                auto a = values.Write(), b = rhs.Write();
                for (I cell = 0; cell < cells; ++cell)
                {
                    o.View()(cell, 0) = c.View()(cell, 0) = int(cell);
                    for (I i = 0; i < n; ++i)
                    {
                        double sum = 0;
                        for (I j = 0; j < n; ++j)
                        {
                            const double value = i == j ? 4 + .1 * i : .01 * (i + 1) - .02 * (j + 1);
                            a.View()(cell * n * n + i * n + j, 0) = value;
                            sum += value * exact(cell, j);
                        }
                        b.View()(cell * n + i, 0) = sum;
                    }
                }
                o.View()(cells, 0) = int(cells);
            }
            DNDS::Algebra::AmgXSettings settings;
            settings.maxLevels = 1;
            settings.coarseSweeps = 1;
            settings.relaxation = 1;
            const auto device = R::Device::CUDA(0);
            const auto context = R::ExecutionContext::CUDA(0);
            DNDS::Algebra::AmgXPreconditioner provider(device, settings);
            const auto o = offsets.Read(), c = columns.Read();
            provider.SetPattern(offsets, columns, int(n));
            auto a = values.To(device), b = rhs.To(device);
            R::Array<double> x(rhs.Layout(), device);
            {
                const auto ar = a.Read(context), br = b.Read(context);
                auto xw = x.Write(context);
                provider.UpdateValuesBorrowed(context, ar.View());
                provider.ApplyBorrowed(context, br.View(), xw.View());
            }
            const auto host = x.To(R::Device::Host());
            const auto read = host.Read();
            for (I cell = 0; cell < cells; ++cell)
                for (I j = 0; j < n; ++j)
                    CHECK(read.View()(cell * n + j, 0) == doctest::Approx(exact(cell, j)).epsilon(2e-12));
        }
}

TEST_CASE("Native matrix attachment shares values with fixed-cycle upload equivalence and refresh")
{
    // One inline/native operator, one provider-private uploaded copy. Exercise
    // ordinary flow and the largest modal width without component padding.
    for (const I width : {I(4), I(5), I(6), I(7), I(19)})
        for (const bool separate : {false, true})
        {
            CAPTURE(width);
            CAPTURE(separate);
            constexpr I rows = 47;
            const I entries = separate ? 2 * rows - 2 : 3 * rows - 2;
            const I blocks = entries + (separate ? rows : 1);
            R::Array<int> offsets(R::RowLayout::Dense(rows + 1, 1)), columns(R::RowLayout::Dense(entries, 1));
            R::Array<double> host(R::RowLayout::Dense(blocks * width * width, 1));
            R::Array<double> hostRhs(R::RowLayout::Dense(rows * width, 1));
            {
                auto o = offsets.Write(), c = columns.Write();
                auto a = host.Write(), b = hostRhs.Write();
                I entry = 0;
                for (I iRow = 0; iRow < rows; ++iRow)
                {
                    o.View()(iRow, 0) = int(entry);
                    for (I column = std::max<I>(0, iRow - 1); column <= std::min<I>(rows - 1, iRow + 1); ++column)
                    {
                        const bool diagonal = iRow == column;
                        const I block = separate && diagonal ? entries + iRow : entry;
                        if (!separate || !diagonal)
                            c.View()(entry++, 0) = int(column);
                        for (I i = 0; i < width; ++i)
                            for (I j = 0; j < width; ++j)
                                a.View()(block * width * width + i * width + j, 0) =
                                    diagonal ? (i == j ? 6 + .1 * i : -.01) : (i == j ? -1 : 0);
                    }
                    for (I j = 0; j < width; ++j)
                        b.View()(iRow * width + j, 0) = 1 + .01 * (iRow + j);
                }
                o.View()(rows, 0) = int(entry);
                REQUIRE(entry == entries);
            }
            const auto device = R::Device::CUDA(0);
            const auto context = R::ExecutionContext::CUDA(0);
            const auto bytes = host.Storage().Bytes();
            auto backing = R::Buffer::Allocate(bytes + sizeof(double), device);
            auto values = R::Array<double>::FromStorage(host.Layout(), backing.Subspan(0, bytes));
            values.CopyFrom(host, context).Wait();
            auto rhs = hostRhs.To(device);
            R::Array<double> expected(hostRhs.Layout(), device), actual(hostRhs.Layout(), device);
            DNDS::Algebra::AmgXSettings settings;
            settings.geometricAggregation = separate;
            settings.aggregateSize = 4;
            settings.minCoarseRows = 3;
            DNDS::Algebra::AmgXPreconditioner upload(device, settings), attached(device, settings);
            upload.SetPattern(offsets, columns, int(width), separate);
            attached.SetPattern(offsets, columns, int(width), separate);
            if (separate)
            {
                R::Array<double> weights(R::RowLayout::Dense(entries, 1));
                {
                    auto a = weights.Write();
                    const auto o = offsets.Read(), c = columns.Read();
                    for (I row = 0; row < rows; ++row)
                        for (I j = o.View()(row, 0); j < o.View()(row + 1, 0); ++j)
                            a.View()(j, 0) = 1.0 + std::min<I>(row, c.View()(j, 0)) % 3;
                }
                const auto placed = weights.To(device);
                attached.SetGeometricWeights(placed);
                upload.SetGeometricWeights(placed);
            }
            {
                const auto read = values.Read(context);
                auto a = read.View();
                a.rows = entries * width * width;
                auto diagonal = read.View();
                diagonal.data += entries * width * width;
                diagonal.rows = rows * width * width;
                upload.UpdateValuesBorrowed(context, a, separate ? std::optional<decltype(diagonal)>(diagonal) : std::nullopt);
            }
            attached.AttachValues(context, values);
            if (width == 5 && separate)
            {
                auto shifted = R::Array<double>::FromStorage(host.Layout(), backing.Subspan(sizeof(double), bytes));
                CHECK_THROWS(attached.AttachValues(context, shifted));
            }
            if (width == 5 && !separate)
                CHECK_THROWS(attached.SetPattern(offsets, columns, int(width), separate));
            const auto apply = [&](auto &provider, auto &output)
            {
                const auto b = rhs.Read(context);
                auto x = output.Write(context);
                provider.ApplyBorrowed(context, b.View(), x.View());
            };
            apply(upload, expected);
            apply(attached, actual);
            const auto reference = expected.To(R::Device::Host()), result = actual.To(R::Device::Host());
            {
                const auto r = reference.Read(), x = result.Read();
                for (I i = 0; i < rows * width; ++i)
                    CHECK(x.View()(i, 0) == doctest::Approx(r.View()(i, 0)).epsilon(2e-12));
            }
            // Provider setup/application must not alter the caller's finest values.
            {
                const auto after = values.To(R::Device::Host());
                const auto a = after.Read(), h = host.Read();
                for (I i = 0; i < blocks * width * width; ++i)
                    CHECK(a.View()(i, 0) == h.View()(i, 0));
            }
            const auto memory = attached.MemorySnapshot(), publicMemory = upload.MemorySnapshot();
            REQUIRE(!memory.levels.empty());
            CHECK(memory.nativeStorage);
            CHECK(memory.levels.front().numericOwned == 0);
            CHECK(memory.levels.front().numericBorrowed == uint64_t(blocks * width * width * sizeof(double)));
            CHECK(memory.copies.matrixDeviceToDevice == 0);
            CHECK(publicMemory.copies.matrixDeviceToDevice == uint64_t((entries + (separate ? rows : 0)) * width * width * sizeof(double)));
            CHECK(publicMemory.levels.front().numericOwned >= publicMemory.copies.matrixDeviceToDevice);
            // Explicit between-solve mutation is allowed; unrefreshed application is not.
            {
                auto a = host.Write();
                for (I i = 0; i < blocks * width * width; ++i)
                    a.View()(i, 0) *= 2;
            }
            values.CopyFrom(host, context).Wait();
            {
                const auto b = rhs.Read(context);
                auto x = actual.Write(context);
                CHECK_THROWS(attached.ApplyBorrowed(context, b.View(), x.View()));
                x.CancelUnmodified();
            }
            attached.AttachValues(context, values);
            if (separate)
            {
                const auto refreshed = attached.MemorySnapshot();
                CHECK(refreshed.copies.numericRefreshes == 1);
                CHECK(refreshed.copies.patternHostToDevice == memory.copies.patternHostToDevice);
                CHECK(refreshed.levels.size() == memory.levels.size());
                CHECK(refreshed.levels.size() > 1);
            }
            apply(attached, actual);
            {
                const auto after = actual.To(R::Device::Host());
                const auto a = after.Read(), r = reference.Read();
                for (I i = 0; i < rows * width; ++i)
                    CHECK(2 * a.View()(i, 0) == doctest::Approx(r.View()(i, 0)).epsilon(2e-12));
            }
            // The provider retains the allocation even after the submitting
            // C++ handle is released. Public/private provider owners coexist.
            values = R::Array<double>{};
            apply(attached, actual);
        }
}

TEST_CASE("ACM block Jacobi preserves a null component through every geometric level and numeric refresh")
{
    constexpr int cells = 64;
    const auto device = R::Device::CUDA(0);
    const auto context = R::ExecutionContext::CUDA(0);
    for (const int width : {4, 5, 6})
    {
        CAPTURE(width);
        R::Array<int> offsets(R::RowLayout::Dense(cells + 1, 1)), columns(R::RowLayout::Dense(2 * cells, 1));
        R::Array<double> weights(columns.Layout()), rhs(R::RowLayout::Dense(cells * width, 1));
        {
            auto o = offsets.Write(), c = columns.Write();
            auto w = weights.Write(), r = rhs.Write();
            for (int i = 0; i < cells; ++i)
            {
                o.View()(i, 0) = 2 * i;
                c.View()(2 * i, 0) = std::min((i + 1) % cells, (i + cells - 1) % cells);
                c.View()(2 * i + 1, 0) = std::max((i + 1) % cells, (i + cells - 1) % cells);
                w.View()(2 * i, 0) = w.View()(2 * i + 1, 0) = 1;
                for (int j = 0; j < width; ++j)
                    r.View()(i * width + j, 0) = j + 1;
            }
            o.View()(cells, 0) = 2 * cells;
        }
        DNDS::Algebra::AmgXSettings settings;
        settings.geometricAggregation = true;
        settings.minCoarseRows = 2;
        settings.relaxation = 1;
        DNDS::Algebra::AmgXPreconditioner provider(device, settings);
        provider.SetPattern(offsets, columns, width, true);
        provider.SetGeometricWeights(weights.To(device));
        R::Array<double> host(R::RowLayout::Dense(3 * cells * width * width, 1));
        auto values = host.To(device), b = rhs.To(device);
        R::Array<double> x(rhs.Layout(), device);
        for (int scale : {1, 2})
        {
            {
                auto v = host.Write();
                for (int k = 0; k < 3 * cells; ++k)
                    for (int i = 0; i < width; ++i)
                        for (int j = 0; j < width; ++j)
                        {
                            // Swap two axes (zero diagonal), leave the last row and
                            // column null. Different coefficients on each refresh.
                            const double entry = i < 2 ? (j == 1 - i ? i + 1 : 0) : double(i == j && i < width - 1);
                            v.View()((k * width + i) * width + j, 0) = (k < 2 * cells ? -.01 : 1.02) * scale * entry;
                        }
            }
            values.CopyFrom(host, context).Wait();
            provider.AttachValues(context, values);
            {
                const auto br = b.Read(context);
                auto xw = x.Write(context);
                provider.ApplyBorrowed(context, br.View(), xw.View());
            }
            const auto snapshot = provider.MemorySnapshot();
            CHECK(snapshot.levels.size() > 1);
            CHECK(snapshot.copies.numericRefreshes == scale - 1);
            // Retained restriction/contributor maps promise fixed topology.
            // A changed pattern must create a new application provider.
            CHECK_THROWS(provider.SetPattern(offsets, columns, width, true));
            const auto result = x.To(R::Device::Host());
            const auto read = result.Read();
            for (int cell = 0; cell < cells; ++cell)
                for (int j = 0; j < width; ++j)
                {
                    const double expected = j == width - 1 ? 0. : j < 2 ? 1.
                                                                        : double(j + 1);
                    CHECK(read.View()(cell * width + j, 0) == doctest::Approx(expected / scale).epsilon(1e-4));
                }
        }
    }
}

TEST_CASE("ACM block Jacobi converges for the finite SUBOFF diagonal after 49 refreshes")
{
    // Production P1 Green–Gauss SUBOFF, finest level row 3377546.
    // Diagonal scaling leaves this block full rank with rcond below the LU
    // guard. The previous Jacobi-SVD tolerance exhausted the sweep limit.
    constexpr int width = 6;
    constexpr double diagonal[width][width]{
        {1.9773279177536006e-06, 2.78948246221429e-10, 4.7942875085516649e-12, 5.5440499376024187e-07, 0, 0},
        {2.4953281034257269e-10, 1.9852122945221907e-06, 5.6571792666637391e-12, 2.3083121957118749e-11, 0, 0},
        {1.7935857173181472e-13, 5.6754644299345757e-12, 2.2043606864614808e-06, -3.6823537682031406e-12, 0, 0},
        {2.5832140947605813e-10, 2.9344443750127994e-11, -1.6240924771264112e-13, 5.5269599405838417e-07, 0, 0},
        {7.8161370079229362e-20, 8.9476796893732532e-21, -2.6721550189705077e-18, 1.7281279542395811e-17, 1.970162848671865e-06, 0},
        {1.2221518875188255e-06, 1.8254839805430317e-08, 0.015601468117405128, 0.0080930418839256987, 0, 1.9703836544799005e-06},
    };
    constexpr double exact[width]{1, -2, 3, -4, 5, -6};
    const auto device = R::Device::CUDA(0);
    const auto context = R::ExecutionContext::CUDA(0);
    R::Array<int> offsets(R::RowLayout::Dense(2, 1)), columns(R::RowLayout::Dense(1, 1));
    R::Array<double> values(R::RowLayout::Dense(width * width, 1)), rhs(R::RowLayout::Dense(width, 1));
    {
        auto o = offsets.Write(), c = columns.Write();
        auto a = values.Write(), b = rhs.Write();
        o.View()(0, 0) = c.View()(0, 0) = 0;
        o.View()(1, 0) = 1;
        for (int i = 0; i < width; ++i)
        {
            double sum = 0;
            for (int j = 0; j < width; ++j)
            {
                a.View()(i * width + j, 0) = diagonal[i][j];
                sum += diagonal[i][j] * exact[j];
            }
            b.View()(i, 0) = sum;
        }
    }
    DNDS::Algebra::AmgXSettings settings;
    settings.relaxation = 1;
    DNDS::Algebra::AmgXPreconditioner provider(device, settings);
    provider.SetPattern(offsets, columns, width);
    const auto a = values.To(device), b = rhs.To(device);
    R::Array<double> solution(rhs.Layout(), device);
    {
        auto output = solution.Write(context);
        auto input = b.Read(context);
        auto matrix = a.Read(context);
        provider.UpdateValuesBorrowed(context, matrix.View());
        provider.ApplyBorrowed(context, input.View(), output.View());
    }
    const auto host = solution.To(R::Device::Host());
    const auto read = host.Read();
    for (int i = 0; i < width; ++i)
        CHECK(read.View()(i, 0) == doctest::Approx(exact[i]).epsilon(1e-6));
}

TEST_CASE("Custom block inverse supports all accepted widths including 1..10 and 19")
{
    const auto device = R::Device::CUDA(0);
    const auto context = R::ExecutionContext::CUDA(0);
    for (const int width : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 19})
    {
        CAPTURE(width);
        constexpr int cells = 4;
        R::Array<int> offsets(R::RowLayout::Dense(cells + 1, 1)), columns(R::RowLayout::Dense(cells, 1));
        R::Array<double> values(R::RowLayout::Dense(cells * width * width, 1)), rhs(R::RowLayout::Dense(cells * width, 1));
        auto exact = [&](int cell, int j)
        { return 1.0 + 0.1 * cell + 0.05 * j; };
        {
            auto o = offsets.Write(), c = columns.Write();
            auto a = values.Write(), b = rhs.Write();
            for (int cell = 0; cell < cells; ++cell)
            {
                o.View()(cell, 0) = cell;
                c.View()(cell, 0) = cell;
                for (int i = 0; i < width; ++i)
                {
                    double sum = 0;
                    for (int j = 0; j < width; ++j)
                    {
                        const double entry = i == j ? 4.0 + 0.1 * i : 0.01 * (i - j);
                        a.View()((cell * width + i) * width + j, 0) = entry;
                        sum += entry * exact(cell, j);
                    }
                    b.View()(cell * width + i, 0) = sum;
                }
            }
            o.View()(cells, 0) = cells;
        }
        DNDS::Algebra::AmgXSettings settings;
        settings.maxLevels = 1;
        settings.coarseSweeps = 1;
        settings.relaxation = 1;
        DNDS::Algebra::AmgXPreconditioner provider(device, settings);
        provider.SetPattern(offsets, columns, width);
        auto a = values.To(device), b = rhs.To(device);
        R::Array<double> x(rhs.Layout(), device);
        {
            auto ar = a.Read(context), br = b.Read(context);
            auto xw = x.Write(context);
            provider.UpdateValuesBorrowed(context, ar.View());
            provider.ApplyBorrowed(context, br.View(), xw.View());
        }
        const auto host = x.To(R::Device::Host());
        const auto xr = host.Read();
        for (int cell = 0; cell < cells; ++cell)
            for (int j = 0; j < width; ++j)
                CHECK(xr.View()(cell * width + j, 0) == doctest::Approx(exact(cell, j)).epsilon(1e-10));
    }
}
