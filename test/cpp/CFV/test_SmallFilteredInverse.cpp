#include "SmallFilteredInverseFixture.hpp"

TEST_CASE("Bounded filtered inverse matches independent SVD for square rectangular and tiny spectra")
{
    const auto cases = SmallFilteredInverseTest::Matrices();
    SmallFilteredInverseTest::Check(cases, SmallFilteredInverseTest::Host(cases));
}
TEST_CASE("Bounded filtered inverse rejects invalid or unresolved results and admits valid retry")
{
    const auto cases = SmallFilteredInverseTest::Failures();
    SmallFilteredInverseTest::Check(cases, SmallFilteredInverseTest::Host(cases));
}

TEST_CASE("Filtered inverse can consume a square or tall matrix and reuse dirty right-vector storage")
{
    using namespace SmallFilteredInverseTest;
    const auto cases = Matrices();
    std::vector<Result> results(cases.size());
    std::vector<double> right(Capacity * Capacity, std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < cases.size(); ++i)
    {
        auto in = cases[i].input;
        auto &out = results[i];
        const auto solve = [&]
        {
            return M::SmallFilteredInverseWithWorkspace<Capacity>(in.values, in.rows, in.columns, out.values, in.relativeCutoff,
                                                                  in.absoluteCutoff, out.diagnostics, in.values, right.data());
        };
        if (in.rows < in.columns)
        {
            CHECK_FALSE(solve());
            Evaluate(in, out);
        }
        else
            out.success = solve();
    }
    Check(cases, results);
}
