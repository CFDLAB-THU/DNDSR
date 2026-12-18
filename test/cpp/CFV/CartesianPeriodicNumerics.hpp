#pragma once

#include "../Geom/CartesianPeriodicFixture.hpp"
#include "CartesianFunctionalFixture.hpp"

namespace CartesianPeriodicNumerics
{
    namespace T = CartesianPeriodicTest;
    namespace W = CartesianFunctionalTest;
    namespace S = CartesianSolidNumericsTest;
    namespace F = DNDS::CFV;
    namespace R = DNDS::Runtime;
    namespace Q = CartesianPolynomialTest;
    using T::I;
    using T::Matrix;
    using T::Point;
    struct Geometry
    {
        S::Geometry expanded;
        I materialCells = 0;
        std::vector<I> material;
        Matrix Expand(const Matrix &values) const
        {
            Matrix result(material.size(), values.cols());
            for (size_t row = 0; row < material.size(); ++row)
                result.row(I(row)) = values.row(material[row]);
            return result;
        }
    };
    template <int dim>
    Geometry MakeGeometry(const T::Fixture<dim> &fixture)
    {
        Geometry result;
        auto &g = result.expanded.physical;
        const auto read = fixture.space.Mesh().AcquireRead();
        const auto view = read.HostView();
        const auto &root = fixture.space.Mesh().Root();
        g.dim = dim;
        g.owned = view.ownedCells;
        g.axes = T::Axes(root);
        result.materialCells = view.localCells;
        std::map<T::Key<dim>, I> local;
        for (I cell = 0; cell < view.localCells; ++cell)
        {
            const auto key = view.CellKey(cell);
            local.emplace(key, cell);
            g.centers.push_back(T::Center(root, key));
            g.side.push_back(std::ldexp(root.side, -int(key.level)));
            result.material.push_back(cell);
        }
        g.cells.resize(size_t(view.ownedCells));
        for (I cell = 0; cell < view.ownedCells; ++cell)
            for (const auto &contact : T::Contacts(view.CellKey(cell), fixture.keys, fixture.space.Mesh().Periodic()))
            {
                REQUIRE(local.count(contact.other) == 1);
                const I canonical = local.at(contact.other);
                I other = canonical;
                if (contact.Periodic())
                {
                    Point shift = Point::Zero();
                    for (int axis = 0; axis < dim; ++axis)
                        shift += root.side * contact.image[axis] * g.axes.col(axis);
                    other = I(g.centers.size());
                    g.centers.push_back(g.centers[size_t(canonical)] + shift);
                    g.side.push_back(g.side[size_t(canonical)]);
                    result.material.push_back(canonical);
                }
                g.cells[size_t(cell)].push_back({g.faces++, other, int(contact.side), -1,
                                                 contact.PointAt(root), (contact.side % 2 ? 1 : -1) * g.axes.col(contact.side / 2), contact.Area(root)});
            }
        result.expanded.active.assign(g.centers.size(), 1);
        return result;
    }
    F::ReconstructionSettings Settings(int degree, bool cache = false);
    Matrix Means(const Geometry &);
    Matrix Coefficients(const Geometry &, int degree);
    std::vector<S::CellOperator> Operators(const Geometry &, const F::ReconstructionSettings &, I *discarded = nullptr);
    Matrix PhysicalBasis(int dim, int degree, const Point &normalized, double half, const Eigen::Matrix3d &axes);
    void Check(const R::Array<double> &, const Matrix &, double tolerance = 3e-9);
}
