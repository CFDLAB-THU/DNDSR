#include "doctest.h"
#include "CartesianReconstructionFixture.hpp"
#include <Eigen/Cholesky>

namespace CartesianReconstructionTest
{
    template <int dim>
    Eigen::MatrixXd SweepOracle(const T::C::CartesianCellSpace<dim> &space,
                                const F::FVField &means, const F::FVField &coefficients, double relax)
    {
        using Vector = Eigen::Matrix<double, dim, 1>;
        using Matrix = Eigen::Matrix<double, dim, dim>;
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const auto axes = Axes(space.Mesh().Root());
        const Matrix inverse = axes.inverse();
        const auto uo = means.Owned().Read(), ug = means.Ghost().Read();
        const auto co = coefficients.Owned().Read(), cg = coefficients.Ghost().Read();
        auto u = [&](I cell, int component)
        { return cell < mesh.ownedCells ? uo.View()(cell, component) : ug.View()(cell - mesh.ownedCells, component); };
        auto rec = [&](I cell, int component)
        {
            Vector result;
            for (int mode = 0; mode < dim; ++mode)
                result[mode] = cell < mesh.ownedCells ? co.View()(cell, component * dim + mode) : cg.View()(cell - mesh.ownedCells, component * dim + mode);
            return result;
        };
        Eigen::MatrixXd expected(mesh.ownedCells, dim * Components);
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            const Vector center = Center(mesh, cell).template head<dim>();
            const double half = .5 * mesh.CellSide(cell);
            const Matrix gradients = inverse.transpose() / half;
            Matrix a = Matrix::Zero();
            Eigen::Matrix<double, dim, Components> rhs = Eigen::Matrix<double, dim, Components>::Zero();
            for (const auto face : mesh.CellFaces(cell))
            {
                const auto key = mesh.IntegrationFaceKey(face);
                const auto geometric = mesh.FaceGeometry(face);
                Vector midpoint;
                for (int axis = 0; axis < dim; ++axis)
                    midpoint[axis] = geometric.center[axis];
                const double faceHalf = .5 * std::ldexp(space.Mesh().Root().side, -int(key.level));
                const double weight = std::pow(faceHalf, dim - 1);
                const I neighbor = mesh.OtherCell(cell, face);
                const bool boundary = neighbor == DNDS::UnInitIndex;
                const Vector otherCenter = boundary ? center : Center(mesh, neighbor).template head<dim>().eval();
                const double otherHalf = boundary ? half : .5 * mesh.CellSide(neighbor);
                const double distance = boundary ? 2 * half : (otherCenter - center).norm();
                for (unsigned corner = 0; corner < (1u << (dim - 1)); ++corner)
                {
                    Vector point = midpoint;
                    unsigned tangent = 0;
                    for (int axis = 0; axis < dim; ++axis)
                        if (axis != key.axis)
                        {
                            point += axes.col(axis) * (faceHalf / std::sqrt(3.) * ((corner >> tangent) & 1u ? 1 : -1));
                            ++tangent;
                        }
                    const Vector phi = inverse * (point - center) / half;
                    a += weight * phi * phi.transpose();
                    if (!boundary)
                        a += weight * distance * distance * gradients.transpose() * gradients;
                    for (int component = 0; component < Components; ++component)
                    {
                        double target;
                        if (boundary)
                        {
                            G::tPoint physical = G::tPoint::Zero();
                            physical.template head<dim>() = point;
                            target = Value(physical, component, dim);
                        }
                        else
                        {
                            const Vector otherPhi = inverse * (point - otherCenter) / otherHalf;
                            target = u(neighbor, component) + otherPhi.dot(rec(neighbor, component));
                            rhs.col(component) += weight * distance * distance * gradients.transpose() *
                                                  inverse.transpose() * rec(neighbor, component) / otherHalf;
                        }
                        rhs.col(component) += weight * phi * (target - u(cell, component));
                    }
                }
            }
            const auto solver = a.ldlt();
            REQUIRE(solver.info() == Eigen::Success);
            REQUIRE(solver.isPositive());
            const Eigen::Matrix<double, dim, Components> result = solver.solve(rhs);
            for (int component = 0; component < Components; ++component)
            {
                const Vector updated = (1 - relax) * rec(cell, component) + relax * result.col(component);
                for (int mode = 0; mode < dim; ++mode)
                    expected(cell, component * dim + mode) = updated[mode];
            }
        }
        return expected;
    }

    template Eigen::MatrixXd SweepOracle<2>(const T::C::CartesianCellSpace<2> &, const F::FVField &, const F::FVField &, double);
    template Eigen::MatrixXd SweepOracle<3>(const T::C::CartesianCellSpace<3> &, const F::FVField &, const F::FVField &, double);
}
