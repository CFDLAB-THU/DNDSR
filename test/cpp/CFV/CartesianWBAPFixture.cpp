#include "doctest.h"
#include "CartesianWBAPFixture.hpp"
#include <algorithm>
#include <cmath>

namespace CartesianWBAPTest
{
    namespace
    {
        int Binomial(int n, int k)
        {
            if (k < 0 || k > n)
                return 0;
            int value = 1;
            for (int j = 1; j <= k; ++j)
                value = value * (n - j + 1) / j;
            return value;
        }
        double Power(double x, int n)
        {
            double value = 1;
            for (int j = 0; j < n; ++j)
                value *= x;
            return value;
        }
        long double Pair(long double center, long double other)
        {
            if (other == 0)
                return 0;
            const long double eps = std::pow(static_cast<long double>(DNDS::verySmallReal), .25L);
            const long double ratio = center * (other > 0 ? 1 : -1) / (std::abs(other) + eps);
            if (std::abs(ratio) > 1e70L)
                return center / ratio;
            return center * (1 + ratio * ratio * ratio) / (1 + ratio * ratio * ratio * ratio);
        }
        long double Ratio(long double center, long double limited)
        {
            const long double eps = std::pow(static_cast<long double>(DNDS::verySmallReal), .25L);
            return std::clamp(center * (limited > 0 ? 1 : -1) / (std::abs(limited) + eps), -1e70L, 1e70L);
        }
    }

    F::ReconstructionCapabilities Capabilities()
    {
        auto result = P::V::Capabilities();
        result.wbap = true;
        return result;
    }
    F::ReconstructionSettings Settings(int degree)
    {
        auto result = P::Settings(degree);
        result.WBAP_nStd = 3;
        return result;
    }
    template <int dim>
    void Fill(const T::C::CartesianCellSpace<dim> &space, F::FVField &field, int degree)
    {
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const I modes = I(P::Orders(dim, degree).size()) - 1;
        const I components = field.Owned().Layout().Width() / modes;
        auto write = field.Owned().Write();
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            const auto key = mesh.CellKey(cell);
            double phase = 0;
            for (int axis = 0; axis < dim; ++axis)
                phase += (3 + 2 * axis) * (std::ldexp(double(key.anchor[axis]), -int(mesh.height)) + std::ldexp(.5, -int(key.level)));
            for (I component = 0; component < components; ++component)
                for (I mode = 0; mode < modes; ++mode)
                    write.View()(cell, component * modes + mode) = (component + mode) % 11 == 0 ? 0 : .04 * (component + 1) * (mode + 1) / modes * std::sin(phase + .7 * mode + .31 * component);
        }
    }

    template <int dim>
    Eigen::MatrixXd Limit(const T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings,
                          const F::FVField &field, int order, const std::vector<int> &mirrorZones,
                          const std::vector<I> &vectorStarts, const F::FaceCharacteristicTransform *transform,
                          const R::Array<double> *indicator, double threshold)
    {
        const auto geometry = space.Mesh().AcquireRead();
        const auto mesh = geometry.View();
        const auto powers = P::Orders(dim, settings.maxOrder);
        const I modes = I(powers.size()) - 1, components = field.Owned().Layout().Width() / modes;
        const auto owned = field.Owned().Read(), ghost = field.Ghost().Read();
        const auto row = [&](I cell)
        {
            Eigen::MatrixXd result(modes, components);
            const auto values = cell < mesh.ownedCells ? owned.View()[cell] : ghost.View()[cell - mesh.ownedCells];
            for (I component = 0; component < components; ++component)
                for (I mode = 0; mode < modes; ++mode)
                    result(mode, component) = values[component * modes + mode];
            return result;
        };
        std::optional<R::Array<double>::ReadLease> forward, inverse, active;
        if (transform && transform->count)
        {
            forward.emplace(transform->forward.Read());
            inverse.emplace(transform->inverse.Read());
        }
        if (indicator)
            active.emplace(indicator->Read());
        I begin = 0, count = 0;
        for (I mode = 0; mode < modes; ++mode)
            if (P::Degree(powers[size_t(mode + 1)]) < order)
                ++begin;
            else if (P::Degree(powers[size_t(mode + 1)]) == order)
                ++count;
        REQUIRE(count > 0);
        Eigen::MatrixXd result(mesh.ownedCells, modes * components);
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            auto local = row(cell);
            if (!active || active->View()(cell, 0) >= threshold)
            {
                Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> numerator(count, components), denominator(count, components);
                numerator.setConstant(settings.WBAP_nStd);
                denominator.setConstant(settings.WBAP_nStd);
                Eigen::ArrayXXi valid = Eigen::ArrayXXi::Ones(count, components);
                const auto key = mesh.CellKey(cell);
                const double half = std::ldexp(.5, -int(key.level));
                for (I face : mesh.CellFaces(cell))
                {
                    const I neighbor = mesh.OtherCell(cell, face);
                    const bool mirror = neighbor == DNDS::UnInitIndex;
                    if (mirror && std::find(mirrorZones.begin(), mirrorZones.end(), mesh.faceInfo(face, 0).zone) == mirrorZones.end())
                        continue;
                    const I donor = mirror ? cell : neighbor;
                    const auto otherKey = mesh.CellKey(donor);
                    const double otherHalf = std::ldexp(.5, -int(otherKey.level)), scale = half / otherHalf;
                    G::tPoint shift = G::tPoint::Zero();
                    const auto faceKey = mesh.IntegrationFaceKey(face);
                    if (mirror)
                    {
                        const auto faceGeometry = mesh.FaceGeometry(face);
                        const auto center = P::V::Center(mesh, cell);
                        const auto axes = P::V::Axes(mesh.root);
                        G::tPoint delta = G::tPoint::Zero();
                        for (int axis = 0; axis < dim; ++axis)
                            delta[axis] = faceGeometry.center[axis] - center[axis];
                        shift[faceKey.axis] = delta.template head<dim>().dot(axes.col(faceKey.axis)) > 0 ? 2 : -2;
                    }
                    else
                        for (int axis = 0; axis < dim; ++axis)
                            shift[axis] = (std::ldexp(double(key.anchor[axis]) - double(otherKey.anchor[axis]), -int(mesh.height)) + half - otherHalf) / otherHalf;
                    Eigen::MatrixXd substitution = Eigen::MatrixXd::Zero(count, modes);
                    for (I a = 0; a < count; ++a)
                        for (I b = 0; b < modes; ++b)
                        {
                            const auto alpha = powers[size_t(begin + a + 1)], beta = powers[size_t(b + 1)];
                            double value = 1;
                            for (int axis = 0; axis < dim; ++axis)
                                if (beta[axis] < alpha[axis])
                                {
                                    value = 0;
                                    break;
                                }
                                else
                                    value *= Binomial(beta[axis], alpha[axis]) * Power(scale, alpha[axis]) *
                                             Power(shift[axis], beta[axis] - alpha[axis]);
                            if (mirror && alpha[faceKey.axis] % 2)
                                value = -value;
                            substitution(a, b) = value;
                        }
                    Eigen::MatrixXd center = local.middleRows(begin, count), other = substitution * row(donor);
                    if (mirror)
                    {
                        G::tPoint normal = G::tPoint::Zero();
                        const auto axes = P::V::Axes(mesh.root);
                        normal.template head<dim>() = axes.col(faceKey.axis);
                        const Eigen::Matrix3d reflection = Eigen::Matrix3d::Identity() - 2 * normal * normal.transpose();
                        for (I first : vectorStarts)
                            other.middleCols(first, 3) = (other.middleCols(first, 3) * reflection.transpose()).eval();
                    }
                    const I first = transform ? transform->first : 0, width = transform ? transform->count : 0;
                    if (width)
                    {
                        const Eigen::Map<const Eigen::MatrixXd> left(forward->View()[face].data(), width, width);
                        center.middleCols(first, width) = (center.middleCols(first, width) * left.transpose()).eval();
                        other.middleCols(first, width) = (other.middleCols(first, width) * left.transpose()).eval();
                    }
                    Eigen::MatrixXd limited(count, components);
                    for (I a = 0; a < count; ++a)
                        for (I component = 0; component < components; ++component)
                            limited(a, component) = double(Pair(center(a, component), other(a, component)));
                    if (width)
                    {
                        const Eigen::Map<const Eigen::MatrixXd> right(inverse->View()[face].data(), width, width);
                        limited.middleCols(first, width) = (limited.middleCols(first, width) * right.transpose()).eval();
                    }
                    for (I a = 0; a < count; ++a)
                        for (I component = 0; component < components; ++component)
                        {
                            const double value = limited(a, component);
                            if (value == 0)
                            {
                                valid(a, component) = 0;
                                continue;
                            }
                            const auto ratio = Ratio(local(begin + a, component), value);
                            numerator(a, component) += ratio * ratio * ratio;
                            denominator(a, component) += ratio * ratio * ratio * ratio;
                        }
                }
                for (I a = 0; a < count; ++a)
                    for (I component = 0; component < components; ++component)
                        local(begin + a, component) = valid(a, component) ? double(local(begin + a, component) * numerator(a, component) / denominator(a, component)) : 0;
            }
            for (I component = 0; component < components; ++component)
                for (I mode = 0; mode < modes; ++mode)
                    result(cell, component * modes + mode) = local(mode, component);
        }
        return result;
    }
    void SetOwned(F::FVField &field, const Eigen::MatrixXd &values)
    {
        REQUIRE(field.Owned().RowCount() == values.rows());
        REQUIRE(field.Owned().Layout().Width() == values.cols());
        auto write = field.Owned().Write();
        for (I cell = 0; cell < values.rows(); ++cell)
            for (I col = 0; col < values.cols(); ++col)
                write.View()(cell, col) = values(cell, col);
    }
    void FillTransform(F::FaceCharacteristicTransform &transform)
    {
        REQUIRE(transform.count == 3);
        auto left = transform.forward.Write(), right = transform.inverse.Write();
        for (I face = 0; face < transform.forward.RowCount(); ++face)
        {
            Eigen::Matrix3d matrix;
            const double parameter = .1 + .01 * (face % 5);
            matrix << 1, .25, parameter, 0, 1, .2, .3, 0, 1;
            Eigen::Map<Eigen::Matrix3d>(left.View()[face].data()) = matrix;
            Eigen::Map<Eigen::Matrix3d>(right.View()[face].data()) = matrix.inverse();
        }
    }

    template void Fill<2>(const T::C::CartesianCellSpace<2> &, F::FVField &, int);
    template void Fill<3>(const T::C::CartesianCellSpace<3> &, F::FVField &, int);
    template Eigen::MatrixXd Limit<2>(const T::C::CartesianCellSpace<2> &, const F::ReconstructionSettings &, const F::FVField &, int,
                                      const std::vector<int> &, const std::vector<I> &, const F::FaceCharacteristicTransform *, const R::Array<double> *, double);
    template Eigen::MatrixXd Limit<3>(const T::C::CartesianCellSpace<3> &, const F::ReconstructionSettings &, const F::FVField &, int,
                                      const std::vector<int> &, const std::vector<I> &, const F::FaceCharacteristicTransform *, const R::Array<double> *, double);
}
