#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include <map>
#include <set>

namespace
{
    namespace P = CartesianPolynomialTest;
    namespace T = P::T;
    namespace F = P::F;
    namespace R = P::R;
    using I = DNDS::index;

    template <int dim>
    R::Array<double> BankRule(int order)
    {
        const DNDS::Geom::Elem::Quadrature quadrature(
            DNDS::Geom::Elem::Element{dim == 2 ? DNDS::Geom::Elem::Line2 : DNDS::Geom::Elem::Quad4}, order);
        R::Array<double> result(R::RowLayout::Dense(quadrature.GetNumPoints(), 4));
        {
            auto write = result.Write();
            for (int q = 0; q < quadrature.GetNumPoints(); ++q)
            {
                const auto [point, weight] = quadrature.GetQuadraturePointInfo(q);
                for (int axis = 0; axis < 3; ++axis)
                    write.View()(q, axis) = point[axis];
                write.View()(q, 3) = weight;
            }
        }
        return result;
    }

    struct AffineMap
    {
        std::array<double, 3> shift{}, scale{1, 1, 1};
        std::array<double, 3> Apply(const std::array<double, 3> &point) const
        {
            std::array<double, 3> result;
            for (int axis = 0; axis < 3; ++axis)
                result[axis] = shift[axis] + scale[axis] * point[axis];
            return result;
        }
    };

    template <int dim>
    AffineMap CoordinateMap(const T::C::CartesianMeshKernelView<dim> &mesh, I cell, I face)
    {
        AffineMap result;
        const I other = mesh.OtherCell(cell, face);
        if (other == DNDS::UnInitIndex)
        {
            const auto side = mesh.FaceInCell(cell, face).boxSide;
            result.shift[side / 2] = side % 2 ? 2 : -2;
            result.scale[side / 2] = -1;
        }
        else
        {
            // Independent physical-center calculation, not the bank's bounded
            // stencil tokens, integer neighbor offsets or symmetry helpers.
            const auto from = mesh.CellCenter(cell), to = mesh.CellCenter(other);
            for (int axis = 0; axis < dim; ++axis)
            {
                result.scale[axis] = mesh.CellSide(cell) / mesh.CellSide(other);
                for (int world = 0; world < dim; ++world)
                    result.shift[axis] += mesh.root.axes[world][axis] *
                                          (from[world] - to[world]) / (.5 * mesh.CellSide(other));
            }
        }
        return result;
    }

    double Choose(int n, int k)
    {
        if (k > n)
            return 0;
        double result = 1;
        for (int j = 1; j <= k; ++j)
            result *= double(n - j + 1) / j;
        return result;
    }

    Eigen::MatrixXd AnalyticTransform(const std::vector<P::Powers> &orders, const AffineMap &map)
    {
        const int modes = int(orders.size()) - 1;
        Eigen::MatrixXd result(modes, modes);
        for (int row = 0; row < modes; ++row)
            for (int column = 0; column < modes; ++column)
            {
                const auto &alpha = orders[size_t(row + 1)], &beta = orders[size_t(column + 1)];
                double value = 1;
                for (int axis = 0; axis < 3; ++axis)
                {
                    if (alpha[axis] > beta[axis])
                    {
                        value = 0;
                        break;
                    }
                    value *= Choose(beta[axis], alpha[axis]) * std::pow(map.scale[axis], alpha[axis]) *
                             std::pow(map.shift[axis], beta[axis] - alpha[axis]);
                }
                result(row, column) = value;
            }
        return result;
    }

    template <class Actual, class Expected>
    void Near(const Actual &actual, const Expected &expected, double tolerance = 2e-12)
    {
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        CHECK(actual.allFinite());
        CHECK((actual - expected).norm() <= tolerance * std::max(1., expected.norm()));
    }

    double Value(const std::vector<P::Powers> &orders, const Eigen::VectorXd &coefficients,
                 const std::array<double, 3> &point)
    {
        double result = 0;
        for (int mode = 0; mode < coefficients.size(); ++mode)
        {
            const auto &powers = orders[size_t(mode + 1)];
            double value = 1;
            for (int axis = 0; axis < 3; ++axis)
                value *= std::pow(point[axis], powers[axis]);
            result += coefficients[mode] * (value - P::CubeMean(powers));
        }
        return result;
    }

    template <int dim>
    Eigen::MatrixXd ReadSecondary(const F::Detail::CartesianReconstructionBankView<dim> &view,
                                  const T::C::CartesianMeshKernelView<dim> &mesh, I cell, I face)
    {
        const auto selected = view.Select(mesh, cell);
        const auto ordinal = view.RawFaceOrdinal(selected, mesh, cell, face);
        Eigen::MatrixXd result(view.modes, view.modes);
        for (int row = 0; row < view.modes; ++row)
            for (int column = 0; column < view.modes; ++column)
                result(row, column) = view.Secondary(selected, ordinal, row, column);
        return result;
    }

    template <int dim>
    void CheckCase(int degree, T::D::SfcOrdering ordering, bool adaptive, bool rotated,
                   unsigned level = 1, MPI_Comm communicator = MPI_COMM_WORLD)
    {
        INFO("dimension=", dim, ", degree=", degree, ", ordering=", int(ordering),
             ", adaptive=", adaptive, ", rotated=", rotated, ", level=", level);
        const auto space = T::Space<dim>(ordering, adaptive, rotated, level, communicator);
        const auto geometryRead = space.Mesh().AcquireRead();
        const auto mesh = geometryRead.View();
        const auto settings = P::Settings(degree);
        const auto rule = BankRule<dim>(settings.intOrder);
        const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(mesh, settings, rule, true);
        const auto read = bank.AcquireRead();
        const auto view = read.View();
        const auto orders = P::Orders(dim, degree);
        REQUIRE(view.hasSecondary);
        REQUIRE(view.modes == int(orders.size()) - 1);
        CHECK(view.secondary.RowCount() == bank.InteractionCount());
        CHECK(view.secondary.Width() == view.modes * view.modes);
        // Per side: one root boundary, one same-level neighbor, and one
        // fine/coarse interaction per half-face tangential position.
        CHECK(bank.InteractionCount() <= 2 * dim * (2 + 2 * (I(1) << (dim - 1))));
        CHECK(bank.StorageReport().tables.size() == 8);
        Eigen::VectorXd donor(view.modes);
        for (int mode = 0; mode < view.modes; ++mode)
            donor[mode] = .13 + .07 * std::sin(mode + 1.);
        const std::array<std::array<double, 3>, 3> points{{{-.37, .19, dim == 3 ? -.23 : 0},
                                                           {.41, -.31, dim == 3 ? .17 : 0},
                                                           {.07, .43, dim == 3 ? .29 : 0}}};
        unsigned relations = 0, boundaries = 0;
        std::set<I> referencedInteractions;
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            CAPTURE(cell);
            const auto selected = view.Select(mesh, cell);
            for (I face : mesh.CellFaces(cell))
            {
                CAPTURE(face);
                const I other = mesh.OtherCell(cell, face);
                const auto ordinal = view.RawFaceOrdinal(selected, mesh, cell, face);
                referencedInteractions.insert(view.CanonicalFace(selected, ordinal));
                const auto map = CoordinateMap(mesh, cell, face);
                const auto actual = ReadSecondary(view, mesh, cell, face);
                Near(actual, AnalyticTransform(orders, map));
                const Eigen::VectorXd receiver = actual * donor;
                for (const auto &point : points)
                {
                    // Secondary excludes the constant/mean. Compare value
                    // differences, so changing zero-mean origins is respected.
                    const double expected = Value(orders, donor, map.Apply(point)) - Value(orders, donor, map.shift);
                    const double observed = Value(orders, receiver, point) - Value(orders, receiver, {});
                    CHECK(observed == doctest::Approx(expected).epsilon(3e-11).scale(1));
                }
                if (other == DNDS::UnInitIndex)
                {
                    boundaries |= 1u << mesh.FaceInCell(cell, face).boxSide;
                    Near((actual * actual).eval(), Eigen::MatrixXd::Identity(view.modes, view.modes));
                    // Polynomial reflection is not solution-vector reflection:
                    // the same scalar map is used for every vector component.
                    const auto side = mesh.FaceInCell(cell, face).boxSide;
                    const auto center = mesh.CellCenter(cell);
                    for (const auto &point : points)
                    {
                        const auto mapped = map.Apply(point);
                        std::array<double, dim> physical{}, wall{};
                        for (int world = 0; world < dim; ++world)
                        {
                            physical[world] = center[world];
                            wall[world] = center[world] + mesh.root.axes[world][side / 2] *
                                                              .5 * mesh.CellSide(cell) * (side % 2 ? 1 : -1);
                            for (int axis = 0; axis < dim; ++axis)
                                physical[world] += mesh.root.axes[world][axis] * .5 * mesh.CellSide(cell) * point[axis];
                        }
                        double signedDistance = 0;
                        for (int world = 0; world < dim; ++world)
                            signedDistance += mesh.root.axes[world][side / 2] * (physical[world] - wall[world]);
                        for (int world = 0; world < dim; ++world)
                        {
                            const double reflected = physical[world] - 2 * mesh.root.axes[world][side / 2] * signedDistance;
                            double transformed = center[world];
                            for (int axis = 0; axis < dim; ++axis)
                                transformed += mesh.root.axes[world][axis] * .5 * mesh.CellSide(cell) * mapped[axis];
                            CHECK(transformed == doctest::Approx(reflected).epsilon(2e-12).scale(1));
                        }
                    }
                }
                else
                {
                    relations |= 1u << (int(mesh.CellKey(other).level) - int(mesh.CellKey(cell).level) + 1);
                    if (other < mesh.ownedCells)
                        Near((actual * ReadSecondary(view, mesh, other, face)).eval(),
                             Eigen::MatrixXd::Identity(view.modes, view.modes));
                }
            }
        }
        CHECK(referencedInteractions.size() == size_t(bank.InteractionCount()));
        MPI_Allreduce(MPI_IN_PLACE, &relations, 1, MPI_UNSIGNED, MPI_BOR, communicator);
        MPI_Allreduce(MPI_IN_PLACE, &boundaries, 1, MPI_UNSIGNED, MPI_BOR, communicator);
        CHECK(boundaries == (1u << (2 * dim)) - 1);
        CHECK(relations == (adaptive ? 7u : level ? 2u
                                                  : 0u));
        if (mesh.ownedCells == 0)
        {
            CHECK(bank.RawCount() == 0);
            CHECK(bank.InteractionCount() == 0);
            const auto fixedBytes = sizeof(F::Math::CartesianTaylorBasisParameters) +
                                    uint64_t(rule.RowCount()) * (4 + view.FaceTemplates * view.modes * (view.modes + 1)) * sizeof(double);
            CHECK(bank.StorageReport().retainedPayloadBytes == fixedBytes);
        }
    }

    template <int dim>
    void CheckSharedStorage()
    {
        std::map<std::string, uint64_t> previous;
        I previousCells = 0;
        for (unsigned level : {2u, 3u})
        {
            const auto space = T::Space<dim>(T::D::SfcOrdering::Hilbert, false, true, level, MPI_COMM_SELF);
            const auto geometryRead = space.Mesh().AcquireRead();
            const auto mesh = geometryRead.View();
            const auto settings = P::Settings(3);
            const auto rule = BankRule<dim>(settings.intOrder);
            const auto plain = F::Detail::CartesianReconstructionBank<dim>::Build(mesh, settings, rule);
            const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(mesh, settings, rule, true);
            const auto plainRead = plain.AcquireRead();
            const auto read = bank.AcquireRead();
            CHECK_FALSE(plainRead.View().hasSecondary);
            CHECK(plainRead.View().secondary.RowCount() == 0);
            CHECK(plain.StorageReport().tables.size() == 7);
            CHECK(bank.StorageReport().tables.size() == 8);
            std::map<I, I> signatureFaces;
            for (I row = 0; row < bank.RawCount(); ++row)
                signatureFaces.emplace(read.View().lookup(row, F::Detail::CartesianReconstructionBankView<dim>::CanonicalColumn),
                                       read.View().lookup(row, 0));
            I unsharedFaces = 0;
            for (const auto &entry : signatureFaces)
                unsharedFaces += entry.second;
            CHECK(bank.InteractionCount() < unsharedFaces);
            const uint64_t secondaryBytes = uint64_t(bank.InteractionCount()) * read.View().modes * read.View().modes * sizeof(double);
            CHECK(bank.StorageReport().retainedPayloadBytes == plain.StorageReport().retainedPayloadBytes + secondaryBytes);
            std::map<std::string, uint64_t> bytes;
            for (const auto &table : bank.StorageReport().tables)
                bytes.emplace(table.name, table.payloadBytes);
            if (level == 3)
            {
                CHECK(mesh.ownedCells == (I(1) << dim) * previousCells);
                CHECK(bytes == previous);
            }
            previous = std::move(bytes);
            previousCells = mesh.ownedCells;
        }
    }
}

TEST_CASE("Cartesian secondary reproduces and reverses degree1..3 neighbor and root-reflection polynomials")
{
    for (int degree : {1, 2, 3})
        for (auto ordering : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
            for (bool adaptive : {false, true})
                for (bool rotated : {false, true})
                {
                    CheckCase<2>(degree, ordering, adaptive, rotated);
                    CheckCase<3>(degree, ordering, adaptive, rotated);
                }
}

TEST_CASE("Cartesian secondary supports empty ranks and same-rank reciprocal coarse-fine transforms")
{
    CheckCase<2>(3, T::D::SfcOrdering::Hilbert, false, true, 0);
    CheckCase<3>(3, T::D::SfcOrdering::Hilbert, false, true, 0);
    for (int degree : {1, 2, 3})
    {
        CheckCase<2>(degree, T::D::SfcOrdering::Hilbert, true, true, 1, MPI_COMM_SELF);
        CheckCase<3>(degree, T::D::SfcOrdering::Hilbert, true, true, 1, MPI_COMM_SELF);
    }
}

TEST_CASE("Cartesian secondary storage is optional and shared by repeated oriented interactions")
{
    CheckSharedStorage<2>();
    CheckSharedStorage<3>();
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
