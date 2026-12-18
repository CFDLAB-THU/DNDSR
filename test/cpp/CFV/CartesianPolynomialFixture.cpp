#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include <Eigen/Eigenvalues>
#include <map>
#include <optional>

namespace CartesianPolynomialTest
{
    namespace
    {
        int Factorial(int n) { return n < 2 ? 1 : n == 2 ? 2
                                                         : 6; }
        double Power(double x, int n) { return n == 0 ? 1 : n == 1 ? x
                                                        : n == 2   ? x * x
                                                                   : x * x * x; }
        double Binomial(int n, int k) { return double(Factorial(n)) / (Factorial(k) * Factorial(n - k)); }
        std::vector<std::pair<double, double>> Gauss(int order)
        {
            if (order <= 1)
                return {{0, 2}};
            if (order <= 3)
                return {{-1 / std::sqrt(3.), 1}, {1 / std::sqrt(3.), 1}};
            if (order <= 5)
                return {{-std::sqrt(.6), 5. / 9}, {0, 8. / 9}, {std::sqrt(.6), 5. / 9}};
            const double a = std::sqrt((3 + 2 * std::sqrt(6. / 5)) / 7);
            const double b = std::sqrt((3 - 2 * std::sqrt(6. / 5)) / 7);
            const double wa = (18 - std::sqrt(30.)) / 36, wb = (18 + std::sqrt(30.)) / 36;
            return {{-a, wa}, {-b, wb}, {b, wb}, {a, wa}};
        }
        Eigen::MatrixXd Basis(const std::vector<Powers> &orders, const G::tPoint &normalized, double half)
        {
            const int n = int(orders.size());
            Eigen::MatrixXd result(n, n - 1);
            for (int derivative = 0; derivative < n; ++derivative)
                for (int mode = 1; mode < n; ++mode)
                    result(derivative, mode - 1) = MonomialDerivative(orders[mode], orders[derivative], normalized) /
                                                       Power(half, Degree(orders[derivative])) -
                                                   (derivative == 0 ? CubeMean(orders[mode]) : 0);
            return result;
        }
    }

    int Degree(const Powers &powers) { return powers[0] + powers[1] + powers[2]; }
    std::vector<Powers> Orders(int dimension, int degree)
    {
        const std::vector<Powers> all2{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {2, 0, 0}, {1, 1, 0}, {0, 2, 0}, {3, 0, 0}, {2, 1, 0}, {1, 2, 0}, {0, 3, 0}};
        const std::vector<Powers> all3{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}, {3, 0, 0}, {0, 3, 0}, {0, 0, 3}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {0, 1, 2}, {1, 0, 2}, {2, 0, 1}, {1, 1, 1}};
        std::vector<Powers> result;
        for (auto powers : dimension == 2 ? all2 : all3)
            if (Degree(powers) <= degree)
                result.push_back(powers);
        return result;
    }
    double CubeMean(const Powers &powers)
    {
        double value = 1;
        for (int p : powers)
        {
            if (p % 2)
                return 0;
            value /= p + 1;
        }
        return value;
    }
    double MonomialDerivative(const Powers &alpha, const Powers &beta, const G::tPoint &point)
    {
        double value = 1;
        for (int axis = 0; axis < 3; ++axis)
        {
            if (beta[axis] > alpha[axis])
                return 0;
            value *= double(Factorial(alpha[axis])) / Factorial(alpha[axis] - beta[axis]) *
                     Power(point[axis], alpha[axis] - beta[axis]);
        }
        return value;
    }
    F::ReconstructionSettings Settings(int degree, int integrationOrder)
    {
        auto result = V::Settings();
        result.maxOrder = degree;
        result.intOrder = integrationOrder < 0 ? (degree == 3 ? 6 : 5) : integrationOrder;
        result.functional.manualDirWeights = {1, .75, .25, .1};
        return result;
    }
    Polynomial::Polynomial(int dimension, int degree, const G::tPoint &origin, const G::tGPoint &axes, double side)
        : _dimension(dimension), _degree(degree), _orders(Orders(dimension, degree)), _origin(origin), _axes(axes), _side(side),
          _rootCoefficients(Eigen::MatrixXd::Zero(_orders.size(), Components)),
          _worldCoefficients(Eigen::MatrixXd::Zero(_orders.size(), Components))
    {
        for (int component = 0; component < Components; ++component)
        {
            _rootCoefficients(0, component) = 2 + component;
            for (int mode = 1; mode < int(_orders.size()); ++mode)
                _rootCoefficients(mode, component) = component == 0 ? 0 : .07 * ((mode * (component + 2)) % 7 - 3) / (1 + Degree(_orders[mode]));
            for (int mode = 0; mode < int(_orders.size()); ++mode)
            {
                std::map<Powers, double> expanded{{Powers{0, 0, 0}, _rootCoefficients(mode, component)}};
                for (int axis = 0; axis < dimension; ++axis)
                    for (int repeat = 0; repeat < _orders[mode][axis]; ++repeat)
                    {
                        std::map<Powers, double> next;
                        for (const auto &[powers, coefficient] : expanded)
                            for (int world = 0; world < dimension; ++world)
                            {
                                auto target = powers;
                                ++target[world];
                                next[target] += coefficient * axes(world, axis);
                            }
                        expanded = std::move(next);
                    }
                for (int target = 0; target < int(_orders.size()); ++target)
                    _worldCoefficients(target, component) += expanded[_orders[target]];
            }
        }
    }
    double Polynomial::Evaluate(const G::tPoint &point, int component, int derivative) const
    {
        const G::tPoint normalized = (point - _origin) / _side;
        double result = 0;
        for (int mode = 0; mode < int(_orders.size()); ++mode)
            result += _worldCoefficients(mode, component) * MonomialDerivative(_orders[mode], _orders[derivative], normalized);
        return result / Power(_side, Degree(_orders[derivative]));
    }
    Eigen::VectorXd Polynomial::CellCoefficients(const G::tPoint &center, double half, int component) const
    {
        Eigen::VectorXd result = Eigen::VectorXd::Zero(_orders.size());
        for (int target = 0; target < int(_orders.size()); ++target)
            for (int source = 0; source < int(_orders.size()); ++source)
            {
                double term = _rootCoefficients(source, component) * Power(half, Degree(_orders[target]));
                for (int axis = 0; axis < _dimension; ++axis)
                    if (_orders[target][axis] > _orders[source][axis])
                        term = 0;
                    else
                        term *= Binomial(_orders[source][axis], _orders[target][axis]) *
                                Power(center[axis], _orders[source][axis] - _orders[target][axis]);
                result[target] += term;
            }
        return result;
    }
    double Polynomial::CellMean(const G::tPoint &center, double half, int component) const
    {
        const auto coefficients = CellCoefficients(center, half, component);
        double value = 0;
        for (int mode = 0; mode < int(_orders.size()); ++mode)
            value += coefficients[mode] * CubeMean(_orders[mode]);
        return value;
    }

    template <int dim>
    void Fill(const T::C::CartesianCellSpace<dim> &space, const F::VariationalReconstructionPlan &plan,
              const Polynomial &polynomial, F::FVField &means, F::FVField &coefficients,
              F::ReconstructionBoundaryValues &boundary, bool perturb)
    {
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        REQUIRE(plan.NRecDOF() == polynomial.Modes());
        {
            auto mean = means.Owned().Write(), rec = coefficients.Owned().Write();
            for (I cell = 0; cell < mesh.ownedCells; ++cell)
            {
                const auto key = mesh.CellKey(cell);
                const double half = std::ldexp(.5, -int(key.level));
                G::tPoint center = G::tPoint::Zero();
                for (int axis = 0; axis < dim; ++axis)
                    center[axis] = std::ldexp(double(key.anchor[axis]), -int(mesh.height)) + half;
                for (int component = 0; component < Components; ++component)
                {
                    mean.View()(cell, component) = polynomial.CellMean(center, half, component);
                    const auto modal = polynomial.CellCoefficients(center, half, component);
                    for (int mode = 0; mode < polynomial.Modes(); ++mode)
                        rec.View()(cell, component * polynomial.Modes() + mode) = modal[mode + 1] +
                                                                                  (perturb ? .01 * std::sin(double(space.Cells().LocalToGlobal(cell)) + 2 * component + mode + 1) : 0);
                }
            }
        }
        {
            auto values = boundary.values.Write();
            for (I q = 0; q < plan.NumBoundaryQuadrature(); ++q)
                for (int component = 0; component < Components; ++component)
                    values.View()(q, component) = polynomial.Evaluate(plan.GetBoundaryQuadrature(q).point, component);
        }
        plan.Metrics().BindHalo(means).Begin().Wait();
        plan.BindHalo(coefficients).Begin().Wait();
    }

    template <int dim, class Visitor>
    void VisitFace(const T::C::CartesianMeshKernelView<dim> &mesh, I cell, I face,
                   const F::ReconstructionSettings &settings, Visitor visit)
    {
        const auto orders = Orders(dim, settings.maxOrder);
        const auto axes = V::Axes(mesh.root);
        const auto quadrature = Gauss(settings.intOrder);
        const auto key = mesh.IntegrationFaceKey(face);
        const auto geometry = mesh.FaceGeometry(face);
        G::tPoint middle = G::tPoint::Zero();
        for (int axis = 0; axis < dim; ++axis)
            middle[axis] = geometry.center[axis];
        const double faceHalf = .5 * std::ldexp(mesh.root.side, -int(key.level));
        const double half = .5 * mesh.CellSide(cell);
        const auto center = V::Center(mesh, cell);
        const I neighbor = mesh.OtherCell(cell, face);
        const bool boundary = neighbor == DNDS::UnInitIndex;
        const auto otherCenter = boundary ? center : V::Center(mesh, neighbor);
        const double otherHalf = boundary ? half : .5 * mesh.CellSide(neighbor);
        const double distance = boundary ? 2 * half : (otherCenter - center).norm();
        const int samples = dim == 2 ? int(quadrature.size()) : int(quadrature.size() * quadrature.size());
        for (int q = 0; q < samples; ++q)
        {
            auto point = middle;
            double weight = Power(faceHalf, dim - 1);
            int slot = q;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != key.axis)
                {
                    const auto [coordinate, gaussWeight] = quadrature[size_t(slot) % quadrature.size()];
                    slot /= int(quadrature.size());
                    point.template head<dim>() += faceHalf * coordinate * axes.col(axis);
                    weight *= gaussWeight;
                }
            G::tPoint local = G::tPoint::Zero(), other = G::tPoint::Zero();
            local.template head<dim>() = axes.transpose() * (point - center).template head<dim>() / half;
            other.template head<dim>() = axes.transpose() * (point - otherCenter).template head<dim>() / otherHalf;
            const auto left = Basis(orders, local, half), right = Basis(orders, other, otherHalf);
            Eigen::VectorXd factors(orders.size());
            for (int derivative = 0; derivative < int(orders.size()); ++derivative)
            {
                const auto alpha = orders[derivative];
                const int order = Degree(alpha);
                double directional = settings.functional.manualDirWeights[order];
                if (boundary)
                    directional *= settings.bcWeight * settings.boundaryDerivativeWeights[order];
                const double multiplicity = double(Factorial(order)) / (Factorial(alpha[0]) * Factorial(alpha[1]) * Factorial(alpha[2]));
                factors[derivative] = weight * directional * directional *
                                      std::pow(distance * settings.functional.scaleMultiplier, 2 * order) * multiplicity;
            }
            visit(point, left, right, factors, neighbor);
        }
    }

    template <int dim>
    std::vector<LocalOperator> Operators(const T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings)
    {
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const int n = int(Orders(dim, settings.maxOrder).size()) - 1;
        std::vector<LocalOperator> result(size_t(mesh.ownedCells));
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            auto &op = result[size_t(cell)];
            op.matrix = Eigen::MatrixXd::Zero(n, n);
            for (I face : mesh.CellFaces(cell))
            {
                FaceOperator block{face, Eigen::MatrixXd::Zero(n, n), Eigen::VectorXd::Zero(n)};
                VisitFace(mesh, cell, face, settings, [&](const auto &, const auto &left, const auto &right, const auto &factors, I neighbor)
                          {
                    op.matrix.noalias() += left.transpose() * factors.asDiagonal() * left;
                    if (neighbor != DNDS::UnInitIndex)
                    {
                        block.coupling.noalias() += left.transpose() * factors.asDiagonal() * right;
                        block.mean.noalias() += factors[0] * left.row(0).transpose();
                    } });
                op.faces.push_back(std::move(block));
            }
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(op.matrix);
            REQUIRE(eigensolver.info() == Eigen::Success);
            const auto eigenvalues = eigensolver.eigenvalues();
            REQUIRE(eigenvalues.minCoeff() >= -1e-12 * std::max(1., eigenvalues.maxCoeff()));
            Eigen::VectorXd reciprocal = Eigen::VectorXd::Zero(n);
            for (int mode = 0; mode < n; ++mode)
                if (eigenvalues[mode] > settings.svdAbsoluteTolerance &&
                    eigenvalues[mode] > settings.svdTolerance * eigenvalues.maxCoeff())
                {
                    reciprocal[mode] = 1 / eigenvalues[mode];
                    ++op.rank;
                }
            op.inverse = eigensolver.eigenvectors() * reciprocal.asDiagonal() * eigensolver.eigenvectors().transpose();
        }
        return result;
    }

    template <int dim>
    Eigen::MatrixXd Sweep(const T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings,
                          const Polynomial &polynomial, const F::FVField &means, const F::FVField &coefficients)
    {
        const auto operators = Operators(space, settings);
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const int n = polynomial.Modes();
        const auto mo = means.Owned().Read(), mg = means.Ghost().Read();
        const auto co = coefficients.Owned().Read(), cg = coefficients.Ghost().Read();
        const auto mean = [&](I cell, int component)
        { return cell < mesh.ownedCells ? mo.View()(cell, component) : mg.View()(cell - mesh.ownedCells, component); };
        const auto modal = [&](I cell, int component)
        {
            Eigen::VectorXd result(n);
            for (int mode = 0; mode < n; ++mode)
                result[mode] = cell < mesh.ownedCells ? co.View()(cell, component * n + mode) : cg.View()(cell - mesh.ownedCells, component * n + mode);
            return result;
        };
        Eigen::MatrixXd result(mesh.ownedCells, n * Components);
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n, Components);
            for (I face : mesh.CellFaces(cell))
                VisitFace(mesh, cell, face, settings, [&](const auto &point, const auto &left, const auto &right, const auto &factors, I neighbor)
                          {
                    for (int component = 0; component < Components; ++component)
                    {
                        Eigen::VectorXd target = Eigen::VectorXd::Zero(n + 1);
                        if (neighbor == DNDS::UnInitIndex) target[0] = polynomial.Evaluate(point, component) - mean(cell, component);
                        else
                        {
                            target = right * modal(neighbor, component);
                            target[0] += mean(neighbor, component) - mean(cell, component);
                        }
                        rhs.col(component).noalias() += left.transpose() * factors.asDiagonal() * target;
                    } });
            const Eigen::MatrixXd next = operators[size_t(cell)].inverse * rhs;
            for (int component = 0; component < Components; ++component)
                result.row(cell).segment(component * n, n) =
                    ((1 - settings.jacobiRelax) * modal(cell, component) + settings.jacobiRelax * next.col(component)).transpose();
        }
        return result;
    }
    template <int dim>
    LinearReference Linear(const T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings,
                           const Polynomial &polynomial, const F::FVField &means, const F::FVField &coefficients)
    {
        const auto operators = Operators(space, settings);
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const int n = polynomial.Modes();
        const auto mo = means.Owned().Read(), mg = means.Ghost().Read();
        const auto co = coefficients.Owned().Read(), cg = coefficients.Ghost().Read();
        const auto mean = [&](I cell, int component)
        { return cell < mesh.ownedCells ? mo.View()(cell, component) : mg.View()(cell - mesh.ownedCells, component); };
        const auto modal = [&](I cell, int component)
        {
            Eigen::VectorXd value(n);
            for (int mode = 0; mode < n; ++mode)
                value[mode] = cell < mesh.ownedCells ? co.View()(cell, component * n + mode) : cg.View()(cell - mesh.ownedCells, component * n + mode);
            return value;
        };
        LinearReference result{Eigen::MatrixXd::Zero(mesh.ownedCells, n * Components),
                               Eigen::MatrixXd::Zero(mesh.ownedCells, n * Components),
                               Eigen::MatrixXd::Zero(mesh.ownedCells, n * Components)};
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            const auto &op = operators[size_t(cell)];
            for (int component = 0; component < Components; ++component)
            {
                result.action.row(cell).segment(component * n, n) = (op.matrix * modal(cell, component)).transpose();
                result.inverse.row(cell).segment(component * n, n) = (op.inverse * modal(cell, component)).transpose();
                for (const auto &face : op.faces)
                {
                    const I neighbor = mesh.OtherCell(cell, face.face);
                    if (neighbor != DNDS::UnInitIndex)
                    {
                        result.action.row(cell).segment(component * n, n) -= (face.coupling * modal(neighbor, component)).transpose();
                        result.rhs.row(cell).segment(component * n, n) += ((mean(neighbor, component) - mean(cell, component)) * face.mean).transpose();
                    }
                    else
                        VisitFace(mesh, cell, face.face, settings, [&](const auto &point, const auto &left, const auto &, const auto &factors, I)
                                  { result.rhs.row(cell).segment(component * n, n) += factors[0] *
                                                                                      (polynomial.Evaluate(point, component) - mean(cell, component)) * left.row(0); });
                }
            }
        }
        return result;
    }
    template <int dim>
    Eigen::MatrixXd OrderedSweepImpl(const T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings,
                                     const Polynomial &polynomial, const F::FVField &means, const F::FVField &coefficients,
                                     I blockCells, bool coreFirst, const F::FVField *target, const R::Array<double> *alpha)
    {
        REQUIRE(blockCells >= 0);
        const auto operators = Operators(space, settings);
        const auto affine = Linear(space, settings, polynomial, means, coefficients).rhs;
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const int modes = polynomial.Modes();
        const auto owned = coefficients.Owned().Read(), ghost = coefficients.Ghost().Read();
        std::optional<R::Array<double>::ReadLease> targets, penalties;
        if (target)
        {
            targets.emplace(target->Owned().Read());
            penalties.emplace(alpha->Read());
        }
        Eigen::MatrixXd original(mesh.localCells, modes * Components);
        for (I cell = 0; cell < mesh.localCells; ++cell)
            for (I column = 0; column < modes * Components; ++column)
                original(cell, column) = cell < mesh.ownedCells ? owned.View()(cell, column) : ghost.View()(cell - mesh.ownedCells, column);
        Eigen::MatrixXd result = original.topRows(mesh.ownedCells);
        std::vector<uint8_t> core(size_t(mesh.ownedCells), 1), completed(size_t(mesh.ownedCells), 0);
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
            for (I face : mesh.CellFaces(cell))
            {
                const I neighbor = mesh.OtherCell(cell, face);
                if (neighbor != DNDS::UnInitIndex && neighbor >= mesh.ownedCells)
                    core[size_t(cell)] = 0;
            }
        const I width = blockCells ? blockCells : std::max<I>(1, mesh.ownedCells);
        for (I first = 0; first < mesh.ownedCells;)
        {
            const I end = first + std::min(width, mesh.ownedCells - first);
            std::vector<I> order;
            for (int pass = 0; pass < (coreFirst ? 2 : 1); ++pass)
                for (I cell = first; cell < end; ++cell)
                    if (!coreFirst || bool(core[size_t(cell)]) == (pass == 0))
                        order.push_back(cell);
            for (I cell : order)
            {
                const auto &op = operators[size_t(cell)];
                for (int component = 0; component < Components; ++component)
                {
                    const double penalty = penalties ? penalties->View()(cell, 0) : 0;
                    Eigen::VectorXd update = Eigen::VectorXd::Zero(modes);
                    if (penalty < 1 && settings.jacobiRelax != 0)
                    {
                        Eigen::VectorXd rhs = affine.row(cell).segment(component * modes, modes).transpose();
                        for (const auto &face : op.faces)
                        {
                            const I other = mesh.OtherCell(cell, face.face);
                            if (other == DNDS::UnInitIndex)
                                continue;
                            const bool useNew = other >= first && other < end && completed[size_t(other)];
                            if (useNew)
                                rhs.noalias() += face.coupling * result.row(other).segment(component * modes, modes).transpose();
                            else
                                rhs.noalias() += face.coupling * original.row(other).segment(component * modes, modes).transpose();
                        }
                        update.noalias() = (1 - penalty) * (op.inverse * rhs);
                    }
                    if (targets)
                        for (int mode = 0; mode < modes; ++mode)
                            update[mode] += penalty * targets->View()(cell, component * modes + mode);
                    result.row(cell).segment(component * modes, modes) =
                        (1 - settings.jacobiRelax) * original.row(cell).segment(component * modes, modes) +
                        settings.jacobiRelax * update.transpose();
                }
                completed[size_t(cell)] = 1;
            }
            first = end;
        }
        return result;
    }
    template <int dim>
    Eigen::MatrixXd OrderedSweep(const T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings,
                                 const Polynomial &polynomial, const F::FVField &means, const F::FVField &coefficients,
                                 I blockCells, bool coreFirst)
    {
        return OrderedSweepImpl(space, settings, polynomial, means, coefficients, blockCells, coreFirst, nullptr, nullptr);
    }
    template <int dim>
    Eigen::MatrixXd LimitedSweep(const T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings,
                                 const Polynomial &polynomial, const F::FVField &means, const F::FVField &coefficients,
                                 const F::FVField &target, const R::Array<double> &alpha, I blockCells, bool coreFirst)
    {
        return OrderedSweepImpl(space, settings, polynomial, means, coefficients,
                                settings.SORInstead ? blockCells : I(1), coreFirst, &target, &alpha);
    }
    void CheckField(const F::FVField &field, const Eigen::MatrixXd &expected, double tolerance)
    {
        const auto read = field.Owned().Read();
        REQUIRE(read.View().RowCount() == expected.rows());
        REQUIRE(read.View().Width() == expected.cols());
        CHECK(expected.allFinite());
        for (I row = 0; row < expected.rows(); ++row)
            for (I col = 0; col < expected.cols(); ++col)
            {
                CAPTURE(row);
                CAPTURE(col);
                CHECK(read.View()(row, col) == doctest::Approx(expected(row, col)).epsilon(tolerance).scale(1));
            }
    }

    template void Fill<2>(const T::C::CartesianCellSpace<2> &, const F::VariationalReconstructionPlan &, const Polynomial &, F::FVField &, F::FVField &, F::ReconstructionBoundaryValues &, bool);
    template void Fill<3>(const T::C::CartesianCellSpace<3> &, const F::VariationalReconstructionPlan &, const Polynomial &, F::FVField &, F::FVField &, F::ReconstructionBoundaryValues &, bool);
    template std::vector<LocalOperator> Operators<2>(const T::C::CartesianCellSpace<2> &, const F::ReconstructionSettings &);
    template std::vector<LocalOperator> Operators<3>(const T::C::CartesianCellSpace<3> &, const F::ReconstructionSettings &);
    template Eigen::MatrixXd Sweep<2>(const T::C::CartesianCellSpace<2> &, const F::ReconstructionSettings &, const Polynomial &, const F::FVField &, const F::FVField &);
    template Eigen::MatrixXd Sweep<3>(const T::C::CartesianCellSpace<3> &, const F::ReconstructionSettings &, const Polynomial &, const F::FVField &, const F::FVField &);
    template LinearReference Linear<2>(const T::C::CartesianCellSpace<2> &, const F::ReconstructionSettings &, const Polynomial &, const F::FVField &, const F::FVField &);
    template LinearReference Linear<3>(const T::C::CartesianCellSpace<3> &, const F::ReconstructionSettings &, const Polynomial &, const F::FVField &, const F::FVField &);
    template Eigen::MatrixXd OrderedSweep<2>(const T::C::CartesianCellSpace<2> &, const F::ReconstructionSettings &, const Polynomial &, const F::FVField &, const F::FVField &, I, bool);
    template Eigen::MatrixXd OrderedSweep<3>(const T::C::CartesianCellSpace<3> &, const F::ReconstructionSettings &, const Polynomial &, const F::FVField &, const F::FVField &, I, bool);
    template Eigen::MatrixXd LimitedSweep<2>(const T::C::CartesianCellSpace<2> &, const F::ReconstructionSettings &, const Polynomial &, const F::FVField &, const F::FVField &, const F::FVField &, const R::Array<double> &, I, bool);
    template Eigen::MatrixXd LimitedSweep<3>(const T::C::CartesianCellSpace<3> &, const F::ReconstructionSettings &, const Polynomial &, const F::FVField &, const F::FVField &, const F::FVField &, const R::Array<double> &, I, bool);
}
