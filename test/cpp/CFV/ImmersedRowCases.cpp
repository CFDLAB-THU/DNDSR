#include "doctest.h"
#include "CFV/Detail/ImmersedKernels.hpp"

namespace
{
    namespace D = DNDS::CFV::Detail;
    using DNDS::CFV::ImmersedLaw;
    using DNDS::Geom::tPoint;
    using Matrix = Eigen::MatrixXd;
    using Vec = Eigen::VectorXd;
    struct Field
    {
        double v[10]{};
        double operator()(DNDS::index, int i) const { return v[i]; }
    };
}

TEST_CASE("Immersed gradient uses the scaled rectangular design and the available rank")
{
    D::ImmersedRowBuilder builder;
    std::vector<D::ImmersedObservation> points(3);
    points[0].basis = Eigen::Vector2d(1, 0);
    points[1].basis = Eigen::Vector2d(2, 0);
    points[2].basis = Eigen::Vector2d(.15, .5);
    points[2].weight = 2;
    points[2].wall = true;
    points[2].normal = tPoint(1, 1, 0).normalized();
    D::ImmersedRow row;
    row.cell = 0;
    row.wallSlots = 4;
    builder.Direct(row, points, .25, 1e-12, 1e-13);
    row.cell = 2;
    row.law = ImmersedLaw::Slip;
    builder.Direct(row, points, .25, 1e-12, 1e-13);
    for (auto &p : points)
        p.basis *= 1e-15;
    row.cell = 3;
    builder.Direct(row, points, .25, 1e-12, 1e-13);
    const auto rows = builder.Finish();
    const D::ImmersedRows::Read read(rows, {});
    const auto data = read.View();
    CHECK(data.Find(1) == -1);
    CHECK(data.Find(3) == 2);
    CHECK(data.rows(0, 0).freeRank == 1);
    CHECK(data.rows(0, 0).constrainedRank == 2);
    CHECK(data.rows(1, 0).constrainedRank == 4);
    CHECK(data.rows(2, 0).constrainedRank == 0);
    Eigen::Map<const Matrix> free(data.maps.Row(0), 2, 3), wall(data.maps.Row(0) + data.rows(0, 0).constrained, 2, 3);
    const Eigen::Vector3d values(1, 2, 2.15);
    CHECK((free * values - Eigen::Vector2d(4, 0)).norm() < 1e-12);
    CHECK((wall * values - Eigen::Vector2d(4, 16)).norm() < 1e-12);
    Eigen::Map<const Matrix> slip(data.maps.Row(1) + data.rows(1, 0).constrained, 6, 9);
    Vec tangent = Vec::Zero(9);
    tangent[2] = 1;
    tangent[5] = -1;
    CHECK((slip * tangent).norm() < 1e-12);
}

TEST_CASE("Immersed modal gain restores a null mode and is invariant to duplicated wall samples")
{
    Matrix a = Matrix::Zero(2, 2);
    a(0, 0) = 2;
    D::ImmersedRowBuilder builder;
    D::ImmersedRow row;
    row.cell = 0;
    row.wallSlots = 1;
    D::ImmersedObservation s;
    s.wall = true;
    s.basis = Eigen::Vector2d(.3, -.4);
    builder.Modal(row, {s}, a, 4, 1e-13, 1e-14);
    row.cell = 1;
    s.weight = .5;
    builder.Modal(row, {s, s}, a, 4, 1e-13, 1e-14);
    row.cell = 2;
    row.law = ImmersedLaw::Isothermal;
    row.gamma = 1.4;
    row.rt = 2;
    builder.Modal(row, {s}, a, 4, 1e-13, 1e-14);
    const auto rows = builder.Finish();
    const D::ImmersedRows::Read read(rows, {});
    const auto data = read.View();
    for (int i = 0; i < 3; ++i)
    {
        const auto &op = data.rows(i, 0);
        CHECK(op.freeRank == 1);
        CHECK(op.constrainedRank == 2);
        const auto map = data.maps.Row(i);
        const Matrix h = a + 4 * s.basis * s.basis.transpose();
        CHECK((Eigen::Map<const Matrix>(map + op.constrained, 2, 2) - h.inverse()).norm() < 1e-12);
        Field mean{{1, .2, .1, 0, 2.525}}, coeff;
        double rhs[7][19]{}, z[7][19]{};
        rhs[0][0] = rhs[3][0] = 2;
        REQUIRE(D::ImmersedCandidate(op, map, 2, mean, coeff, op.gamma > 0 ? 5 : 4, rhs, z));
        if (i < 2)
        {
            CHECK(z[0][0] == doctest::Approx(1.));
            CHECK(z[0][1] == doctest::Approx(3.25));
            CHECK(z[3][0] == doctest::Approx(1.));
            CHECK(z[3][1] == 0);
        }
        else
        {
            double trace[5]{};
            for (int c = 0; c < 5; ++c)
                trace[c] = mean.v[c] + s.basis[0] * z[c][0] + s.basis[1] * z[c][1];
            CHECK(trace[0] == doctest::Approx(.5));
            CHECK(trace[4] == doctest::Approx(2.5));
            CHECK(D::IdealWallPressure(trace, 1.4) == doctest::Approx(1.));
        }
    }
}
