#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "DNDS/Core/Algorithm.hpp"
#include "DNDS/Core/FormatSpec.hpp"
#include "DNDS/Core/IndexBounds.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/Offsets.hpp"
#include "DNDS/Core/Permutation.hpp"
#include "DNDS/Core/Ranges.hpp"
#include "DNDS/Core/RowRanges.hpp"
#include "DNDS/Math/EigenString.hpp"
#include "DNDS/Algebra/OperandChecks.hpp"
#include "DNDS/Runtime/Array/Array.hpp"

#include <limits>
#include <vector>
#if defined(__unix__)
#    include <csignal>
#    include <sys/wait.h>
#    include <unistd.h>
#endif

TEST_CASE("SortUnique and SortUniqueRemove handle empty, duplicate, reverse, and sentinel rows")
{
    std::vector<DNDS::index> empty;
    DNDS::SortUnique(empty);
    CHECK(empty.empty());

    std::vector<DNDS::index> single{7};
    DNDS::SortUnique(single);
    CHECK(single == std::vector<DNDS::index>{7});

    std::vector<DNDS::index> vals{5, 1, 5, 3, 1, 2, 5};
    DNDS::SortUnique(vals);
    CHECK(vals == std::vector<DNDS::index>{1, 2, 3, 5});

    std::vector<DNDS::index> withSentinel{DNDS::UnInitIndex, 4, DNDS::UnInitIndex, 2, 4, 2, DNDS::UnInitIndex};
    DNDS::SortUniqueRemove(withSentinel, DNDS::UnInitIndex);
    CHECK(withSentinel == std::vector<DNDS::index>{2, 4});

    std::vector<DNDS::index> allSentinel{DNDS::UnInitIndex, DNDS::UnInitIndex};
    DNDS::SortUniqueRemove(allSentinel, DNDS::UnInitIndex);
    CHECK(allSentinel.empty());
}

TEST_CASE("CheckedLowerBoundRow, AllUnique, and IsPermutation cover boundary and error cases")
{
    const std::vector<DNDS::index> empty;
    CHECK_THROWS(DNDS::CheckedLowerBoundRow(empty, DNDS::index(0)));
    CHECK(DNDS::AllUnique(empty));
    CHECK(DNDS::IsPermutation(empty, 0));
    CHECK_FALSE(DNDS::IsPermutation(empty, 1));

    const std::vector<DNDS::index> sorted{2, 5, 9, 14};
    CHECK(DNDS::CheckedLowerBoundRow(sorted, DNDS::index(2)) == 0);
    CHECK(DNDS::CheckedLowerBoundRow(sorted, DNDS::index(14)) == 3);
    CHECK_THROWS(DNDS::CheckedLowerBoundRow(sorted, DNDS::index(1)));
    CHECK_THROWS(DNDS::CheckedLowerBoundRow(sorted, DNDS::index(6)));
    CHECK_THROWS(DNDS::CheckedLowerBoundRow(sorted, DNDS::index(20)));

    CHECK(DNDS::AllUnique(std::vector<DNDS::index>{3, 1, 4, 2}));
    CHECK_FALSE(DNDS::AllUnique(std::vector<DNDS::index>{3, 1, 4, 1}));

    CHECK(DNDS::IsPermutation(std::vector<DNDS::index>{2, 0, 1}, 3));
    CHECK_FALSE(DNDS::IsPermutation(std::vector<DNDS::index>{2, 0, 2}, 3));
    CHECK_FALSE(DNDS::IsPermutation(std::vector<DNDS::index>{0, 1, 3}, 3));
    CHECK_FALSE(DNDS::IsPermutation(std::vector<DNDS::index>{-1, 0, 1}, 3));
}

TEST_CASE("ExclusiveOffsets and BuildCSRFromRows check overflow, negatives, and filtered entries")
{
    CHECK(DNDS::ExclusiveOffsets(std::vector<DNDS::index>{}) == std::vector<DNDS::index>{0});
    CHECK(DNDS::ExclusiveOffsets(std::vector<DNDS::index>{4}) == std::vector<DNDS::index>{0, 4});
    CHECK(DNDS::ExclusiveOffsets(std::vector<DNDS::index>{0, 3, 0, 2}) == std::vector<DNDS::index>{0, 0, 3, 3, 5});
    CHECK_THROWS(DNDS::ExclusiveOffsets(std::vector<DNDS::index>{1, -1, 2}));
    CHECK_THROWS(DNDS::ExclusiveOffsets(std::vector<DNDS::index>{std::numeric_limits<DNDS::index>::max(), 1}));

    const std::vector<std::vector<DNDS::index>> rows{{1, 5, 2}, {}, {0, 3, 7}};
    auto [off, cols] = DNDS::BuildCSRFromRows<int32_t, int32_t>(rows, [](DNDS::index v, int32_t &out)
                                                                {
        if (v < 1 || v > 5)
            return false;
        out = int32_t(v - 1);
        return true; });
    CHECK(off == std::vector<int32_t>{0, 3, 3, 4});
    CHECK(cols == std::vector<int32_t>{0, 4, 1, 2});
}

TEST_CASE("Permutation helpers validate, invert, detect duplicates, and build from ranges")
{
    CHECK_NOTHROW(DNDS::ValidatePermutation(std::vector<DNDS::index>{}));
    CHECK_NOTHROW(DNDS::ValidatePermutation(std::vector<DNDS::index>{2, 0, 1}, 3));
    CHECK_THROWS(DNDS::ValidatePermutation(std::vector<DNDS::index>{2, 0, 1}, 2));
    CHECK_THROWS(DNDS::ValidatePermutation(std::vector<DNDS::index>{0, 0, 1}));
    CHECK_THROWS(DNDS::ValidatePermutation(std::vector<DNDS::index>{0, 3, 1}));

    const auto inv = DNDS::InvertPermutationChecked(std::vector<DNDS::index>{2, 0, 3, 1});
    CHECK(inv == std::vector<DNDS::index>{1, 3, 0, 2});
    CHECK_THROWS(DNDS::InvertPermutationChecked(std::vector<DNDS::index>{1, 1, 0}));

    CHECK_FALSE(DNDS::PermutationHasDuplicates(std::vector<DNDS::index>{4, 1, 2}, 6));
    CHECK(DNDS::PermutationHasDuplicates(std::vector<DNDS::index>{4, 1, 4}, 6));
    CHECK_THROWS(DNDS::PermutationHasDuplicates(std::vector<DNDS::index>{6, 0}, 6));

    auto [order, pos] = DNDS::BuildPermutationFromRanges(4, std::vector<DNDS::index>{2, 0}, std::vector<DNDS::index>{3, 1});
    CHECK(order == std::vector<DNDS::index>{2, 0, 3, 1});
    CHECK(pos == std::vector<DNDS::index>{1, 3, 0, 2});
    CHECK_THROWS(DNDS::BuildPermutationFromRanges(4, std::vector<DNDS::index>{0, 1}, std::vector<DNDS::index>{1, 2}));
    CHECK_THROWS(DNDS::BuildPermutationFromRanges(4, std::vector<DNDS::index>{0, 1}, std::vector<DNDS::index>{2}));
}

TEST_CASE("ValidateContiguousRanges covers empty, unsorted, gap, overlap, and zero-width cases")
{
    CHECK(DNDS::ValidateContiguousRanges({}, 0, false));
    CHECK_FALSE(DNDS::ValidateContiguousRanges({{0, 1}}, 0, false));
    CHECK(DNDS::ValidateContiguousRanges({{2, 5}, {0, 2}, {5, 6}}, 6, false));
    CHECK_FALSE(DNDS::ValidateContiguousRanges({{0, 2}, {3, 5}}, 5, false));
    CHECK_FALSE(DNDS::ValidateContiguousRanges({{0, 3}, {2, 5}}, 5, false));
    CHECK_FALSE(DNDS::ValidateContiguousRanges({{0, 0}, {0, 3}}, 3, false));
    CHECK_THROWS(DNDS::ValidateContiguousRanges({{0, 2}}, 4, true));
}

TEST_CASE("Logical worker block sizes give exact coverage without arithmetic overflow")
{
    CHECK(DNDS::WorkerRangesFromBlockSize(0, 0).empty());
    CHECK(DNDS::WorkerRangesFromBlockSize(0, 3).empty());
    CHECK_THROWS(DNDS::WorkerRangesFromBlockSize(-1, 3));
    CHECK_THROWS(DNDS::WorkerRangesFromBlockSize(3, -1));
    for (DNDS::index width : {DNDS::index(0), DNDS::index(100)})
    {
        const auto whole = DNDS::WorkerRangesFromBlockSize(5, width);
        REQUIRE(whole.size() == 1);
        CHECK(whole[0].first.begin == 0);
        CHECK(whole[0].first.end == 5);
        CHECK(whole[0].second.Size() == 0);
    }
    auto blocks = DNDS::WorkerRangesFromBlockSize(10, 3);
    REQUIRE(blocks.size() == 4);
    CHECK_NOTHROW(DNDS::ValidateWorkerRanges(blocks, 10));
    for (DNDS::index row = 0; row < 10; ++row)
    {
        CHECK(blocks[size_t(row / 3)].Contains(row));
        CHECK(blocks[size_t(row / 3)].RowAt(row % 3) == row);
        CHECK(blocks[size_t(row / 3)].second.Size() == 0);
    }
    CHECK(blocks.back().Size() == 1);
    const auto largest = std::numeric_limits<DNDS::index>::max();
    auto tail = DNDS::WorkerRangesFromBlockSize(largest, largest - 1);
    REQUIRE(tail.size() == 2);
    CHECK(tail[0].Size() == largest - 1);
    CHECK(tail[1].first.begin == largest - 1);
    CHECK(tail[1].first.end == largest);
    CHECK_NOTHROW(DNDS::ValidateWorkerRanges(tail, largest));
}

TEST_CASE("Format::ParseFloatSpec parses alignment, sign, width, precision, and rejects invalid chars")
{
    DNDS::Format::FloatSpec s;
    const std::string specStr = "+08.2e}";
    auto it = DNDS::Format::ParseFloatSpec(specStr.begin(), specStr.end(), s, true);
    CHECK(it == specStr.end() - 1);
    CHECK(s.sign == '+');
    CHECK(s.width == 8);
    CHECK(s.precision == 2);
    CHECK(s.type == 'e');
    const auto formatted = s.ToFormatString(true);
    CHECK((formatted == "{:>+#8.2e}" || formatted == "{:>+8.2e}"));

    DNDS::Format::FloatSpec s2;
    const std::string pStr = ".4g}";
    DNDS::Format::ParseFloatSpec(pStr.begin(), pStr.end(), s2, true);
    CHECK(s2.precision == 4);
    CHECK(s2.type == 'g');
    CHECK(s2.ToFormatString(false) == "{:.4g}");

    const std::string bad = "z}";
    CHECK_THROWS_WITH_AS(DNDS::Format::ParseFloatSpec(bad.begin(), bad.end(), s2, true),
                         doctest::Contains("invalid float format spec character 'z'"), std::runtime_error);
    const std::string lenient = "^+z11.3F}";
    CHECK(DNDS::Format::ParseFloatSpec(lenient.begin(), lenient.end(), s2, false) == lenient.end() - 1);
    CHECK(s2.ToFormatString() == "{:^+11.3F}");
    CHECK(s2.ToFormatString(false) == "{:11.3F}");
    s2.width = -1;
    CHECK(s2.ToFormatString() == "{:^+.3F}");
    for (const std::string value : {"2147483648", ".99999999999999"})
        CHECK_THROWS_AS(DNDS::Format::ParseFloatSpec(value.begin(), value.end(), s2), std::runtime_error);
}

TEST_CASE("Eigen text owns the formatted result of the live expression")
{
    Eigen::Vector2d values(1.25, 2.5);
    auto text = DNDS::to_string(values.head<1>(), 3, true);
    values.setZero();
    CHECK(text == "1.250e+00");
    CHECK(DNDS::to_string(values, 0) == "0\n0");
    CHECK(DNDS::to_string(Eigen::MatrixXd(0, 0)).empty());
}

TEST_CASE("RequirePairwiseDisjoint catches aliased outputs and output-vs-input overlap")
{
    namespace R = DNDS::Runtime;
    R::Array<double> a(R::RowLayout::Dense(4, 2));
    R::Array<double> b(R::RowLayout::Dense(4, 2));
    R::Array<double> c(R::RowLayout::Dense(4, 2));
    const DNDS::OptionalRef<const R::Array<double>> out(a), first(b), second(c);
    CHECK_NOTHROW(DNDS::Algebra::Detail::RequirePairwiseDisjoint({out, {}}, {first, second}));
    CHECK_THROWS(DNDS::Algebra::Detail::RequirePairwiseDisjoint({out, out}, {first}));
    CHECK_THROWS(DNDS::Algebra::Detail::RequirePairwiseDisjoint({out}, {first, out}));
}

TEST_CASE("OMP::ExclusivePrefixRowsWithThreads handles requested threads exceeding available threads")
{
    constexpr DNDS::index n = 100;
    std::vector<DNDS::index> counts(static_cast<size_t>(n), 0);
    std::vector<DNDS::index> offsets(static_cast<size_t>(n) + 1, -1);
    for (DNDS::index i = 0; i < n; ++i)
        counts[size_t(i)] = (i % 7) + 1;
    // Request more threads than typical OMP_NUM_THREADS to verify all worker chunks are counted.
    const DNDS::index total = DNDS::OMP::ExclusivePrefixRowsWithThreads(
        n, 32,
        [&](DNDS::index row)
        { return counts[size_t(row)]; },
        [&](DNDS::index row, DNDS::index off)
        { offsets[size_t(row)] = off; });
    offsets[size_t(n)] = total;
    DNDS::index expected = 0;
    for (DNDS::index i = 0; i < n; ++i)
    {
        CHECK(offsets[size_t(i)] == expected);
        expected += counts[size_t(i)];
    }
    CHECK(total == expected);
}

TEST_CASE("Index storage validates narrowing, prefix totals and byte displacements at their limits")
{
    namespace B = DNDS::IndexBounds;
    constexpr auto max32 = std::numeric_limits<std::int32_t>::max();
    constexpr auto max64 = std::numeric_limits<std::int64_t>::max();
    static_assert(B::Cast<std::int64_t>(std::int32_t(-1), "wide") == -1);
    static_assert(B::Cast<std::int32_t>(std::int64_t(-7), "signed") == -7);
    static_assert(B::Multiply<std::int64_t>(std::uint32_t(0), std::uint64_t(-1), "empty") == 0);
    CHECK(B::Add<std::int32_t>(max32 - 7, 7u, "offsets") == max32);
    CHECK(B::Multiply<std::int64_t>(max64 / 8, 8, "MPI byte displacement") == max64 - 7);
#if defined(__unix__)
    const auto aborts = [](auto operation)
    {
        const auto pid = fork();
        REQUIRE(pid >= 0);
        if (pid == 0)
        {
            std::signal(SIGABRT, SIG_DFL);
            operation();
            _exit(0);
        }
        int status = 0;
        REQUIRE(waitpid(pid, &status, 0) == pid);
        CHECK(WIFSIGNALED(status));
        if (WIFSIGNALED(status))
            CHECK(WTERMSIG(status) == SIGABRT);
    };
    aborts([&]
           { B::Cast<std::int32_t>(std::uint64_t(max32) + 1, "test column", 3); });
    aborts([&]
           { B::Cast<std::uint32_t>(-1, "test unsigned extent"); });
    aborts([&]
           { B::Add<std::int32_t>(max32 - 1, 2, "test CSR terminal offset"); });
    aborts([&]
           { B::Multiply<std::int64_t>(max64 / 8 + 1, 8, "test MPI byte displacement"); });
#endif
}
