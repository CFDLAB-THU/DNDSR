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
