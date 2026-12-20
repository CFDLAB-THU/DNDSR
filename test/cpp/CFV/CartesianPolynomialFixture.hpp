#pragma once

#include "CartesianReconstructionFixture.hpp"

namespace CartesianPolynomialTest
{
    namespace V = CartesianReconstructionTest;
    namespace F = V::F;
    namespace G = V::G;
    namespace R = V::R;
    namespace T = V::T;
    using I = DNDS::index;
    using Powers = std::array<int, 3>;
    constexpr int Components = V::Components;

    /// Explicit public modal-order contract; numerical oracles do not use the
    /// production Taylor, functional, symmetry or reconstruction-bank helpers.
    std::vector<Powers> Orders(int dimension, int degree);
    int Degree(const Powers &powers);
    double CubeMean(const Powers &powers);
    double MonomialDerivative(const Powers &alpha, const Powers &beta, const G::tPoint &point);
    F::ReconstructionSettings Settings(int degree, int integrationOrder = -1);

    /// Manufactured polynomial in global root coordinates. Expansion about a
    /// cell gives exact means and modal coefficients; a separate composition
    /// into world coordinates supplies physical derivative references.
    class Polynomial
    {
        int _dimension, _degree;
        std::vector<Powers> _orders;
        G::tPoint _origin;
        G::tGPoint _axes;
        double _side;
        Eigen::MatrixXd _rootCoefficients, _worldCoefficients;

    public:
        Polynomial(int dimension, int degree, const G::tPoint &origin, const G::tGPoint &axes, double side);
        int Modes() const { return int(_orders.size()) - 1; }
        const std::vector<Powers> &PowersList() const { return _orders; }
        double Evaluate(const G::tPoint &point, int component, int derivative = 0) const;
        Eigen::VectorXd CellCoefficients(const G::tPoint &rootCenter, double rootHalf, int component) const;
        double CellMean(const G::tPoint &rootCenter, double rootHalf, int component) const;
    };

    template <int dim>
    Polynomial MakePolynomial(const T::C::CartesianCellSpace<dim> &space, int degree)
    {
        const auto &root = space.Mesh().Root();
        G::tPoint origin = G::tPoint::Zero();
        G::tGPoint axes = G::tGPoint::Identity();
        for (int row = 0; row < dim; ++row)
        {
            origin[row] = root.origin[row];
            for (int col = 0; col < dim; ++col)
                axes(row, col) = root.axes[row][col];
        }
        return Polynomial(dim, degree, origin, axes, root.side);
    }

    template <int dim>
    void Fill(const T::C::CartesianCellSpace<dim> &, const F::VariationalReconstructionPlan &,
              const Polynomial &, F::FVField &, F::FVField &, F::ReconstructionBoundaryValues &, bool perturb);

    struct FaceOperator
    {
        I face;
        Eigen::MatrixXd coupling;
        Eigen::VectorXd mean;
    };
    struct LocalOperator
    {
        Eigen::MatrixXd matrix, inverse;
        std::vector<FaceOperator> faces;
        int rank = 0;
    };
    template <int dim>
    std::vector<LocalOperator> Operators(const T::C::CartesianCellSpace<dim> &, const F::ReconstructionSettings &);
    template <int dim>
    Eigen::MatrixXd Sweep(const T::C::CartesianCellSpace<dim> &, const F::ReconstructionSettings &,
                          const Polynomial &, const F::FVField &, const F::FVField &);
    struct LinearReference
    {
        Eigen::MatrixXd action, rhs, inverse;
    };
    /// Physical-coordinate functional assembly, before inverse application.
    /// Kept out of CUDA translation units and independent of production banks.
    template <int dim>
    LinearReference Linear(const T::C::CartesianCellSpace<dim> &, const F::ReconstructionSettings &,
                           const Polynomial &, const F::FVField &, const F::FVField &);
    /// Independent ordered recurrence on original owned-ID chunks. Core-first
    /// classification is derived directly from neighbor ownership, without
    /// production work partitions or prepared reconstruction scheduling data.
    template <int dim>
    Eigen::MatrixXd OrderedSweep(const T::C::CartesianCellSpace<dim> &, const F::ReconstructionSettings &,
                                 const Polynomial &, const F::FVField &, const F::FVField &, I blockCells, bool coreFirst);
    template <int dim>
    Eigen::MatrixXd LimitedSweep(const T::C::CartesianCellSpace<dim> &, const F::ReconstructionSettings &,
                                 const Polynomial &, const F::FVField &, const F::FVField &,
                                 const F::FVField &target, const R::Array<double> &alpha, I blockCells, bool coreFirst);
    void CheckField(const F::FVField &, const Eigen::MatrixXd &, double tolerance = 3e-10);
}
