#pragma once

#include "CartesianFVFixture.hpp"
#include "CFV/Plans/GradientPlan.hpp"
#include <map>

namespace CartesianGradientTest
{
    namespace F = DNDS::CFV;
    namespace G = DNDS::Geom;
    namespace R = DNDS::Runtime;
    namespace T = CartesianFVTest;
    using I = DNDS::index;
    using Matrix = Eigen::MatrixXd;
    using Point = Eigen::Vector3d;

    R::Device TestDevice();
    struct Face
    {
        I id, other;
        int side, zone;
        Point center, normal;
        double area;
    };
    struct Geometry
    {
        int dim = 0;
        I owned = 0, faces = 0;
        Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
        std::vector<Point> centers;
        std::vector<double> side;
        std::vector<std::vector<Face>> cells;
    };

    template <int dim>
    T::C::CartesianCellSpace<dim> Space(T::D::SfcOrdering order, bool adaptive, unsigned level = 2,
                                        double scale = 1, MPI_Comm comm = MPI_COMM_WORLD,
                                        bool rotated = true, bool perturbed = false)
    {
        const auto base = T::Space<dim>(order, adaptive, rotated, level, comm);
        auto root = base.Mesh().Root();
        root.side *= scale;
        for (auto &value : root.origin)
            value *= scale;
        // Still within the public orthonormality tolerance, but large enough
        // to distinguish the represented inverse from the transpose in a
        // dedicated modal-conversion test.
        if (perturbed)
            root.axes[0][0] *= 1 + 3e-13;
        return T::C::CartesianCellSpace<dim>::Build(T::C::CartesianTreeMesh<dim>::Build(
            base.Mesh().Topology(), root, nullptr, base.Mesh().BoundaryZones()));
    }

    /// Coordinates/measures are assembled from integer keys and the affine
    /// root, without production FV metric, template or gradient helpers.
    template <int dim>
    Geometry MakeGeometry(const T::C::CartesianCellSpace<dim> &space)
    {
        Geometry result;
        result.dim = dim;
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.HostView();
        const auto &root = space.Mesh().Root();
        result.owned = mesh.ownedCells;
        result.faces = mesh.localFaces;
        Point origin = Point::Zero();
        for (int a = 0; a < dim; ++a)
        {
            origin[a] = root.origin[a];
            for (int b = 0; b < dim; ++b)
                result.axes(a, b) = root.axes[a][b];
        }
        result.centers.resize(size_t(mesh.localCells));
        result.side.resize(size_t(mesh.localCells));
        result.cells.resize(size_t(mesh.ownedCells));
        for (I cell = 0; cell < mesh.localCells; ++cell)
        {
            const auto key = mesh.CellKey(cell);
            const double normalizedSide = std::ldexp(1., -int(key.level));
            Point normalized = Point::Zero();
            for (int a = 0; a < dim; ++a)
                normalized[a] = std::ldexp(double(key.anchor[a]), -int(mesh.height)) + .5 * normalizedSide;
            result.centers[size_t(cell)] = origin + root.side * result.axes * normalized;
            result.side[size_t(cell)] = root.side * normalizedSide;
            if (cell >= mesh.ownedCells)
                continue;
            for (const I face : mesh.CellFaces(cell))
            {
                const auto patch = mesh.IntegrationFaceKey(face);
                const auto parents = mesh.FaceCells(face);
                const I other = parents[0] == cell ? parents[1] : parents[0];
                const int sign = patch.anchor[patch.axis] == key.anchor[patch.axis] ? -1 : 1;
                const int boxSide = 2 * patch.axis + (sign > 0);
                const double span = std::ldexp(1., -int(patch.level));
                Point center = Point::Zero();
                for (int a = 0; a < dim; ++a)
                    center[a] = std::ldexp(double(patch.anchor[a]), -int(mesh.height)) + (a == patch.axis ? 0 : .5 * span);
                result.cells[size_t(cell)].push_back({face, other, boxSide,
                                                      other == DNDS::UnInitIndex ? space.Mesh().BoundaryZones()[size_t(boxSide)] : -1,
                                                      origin + root.side * result.axes * center, sign * result.axes.col(patch.axis),
                                                      std::pow(root.side * span, dim - 1)});
            }
        }
        return result;
    }

    struct Operator
    {
        Matrix weights;
        std::vector<double> singular;
        int rank = 0;
    };
    Operator Assemble(const Geometry &, I cell, F::GradientMethod, F::LeastSquaresWeights = {},
                      double cutoff = 1e-13, const std::vector<int> &excluded = {});
    std::vector<Operator> Assemble(const Geometry &, F::GradientMethod, F::LeastSquaresWeights = {},
                                   double cutoff = 1e-13, const std::vector<int> &excluded = {});
    double Value(const Point &, int component, bool affine);
    Point Derivative(const Point &, int component, bool affine);
    Matrix Means(const Geometry &, int components, bool affine);
    Matrix InputGradients(const Geometry &, int components);
    void Fill(R::Array<double> &, const Matrix &, I begin = 0);
    Matrix Read(const R::Array<double> &);
    void Check(const R::Array<double> &, const Matrix &, double tolerance = 2e-11);
    std::map<I, I> BoundaryRows(const Geometry &, const F::GradientPlan &);
    void FillBoundary(const Geometry &, const F::GradientPlan &, R::Array<double> &, int components,
                      bool affine, const std::vector<int> &poison = {});
    Matrix Evaluate(const Geometry &, const std::vector<Operator> &, const Matrix &means, int components, bool affine);
    Matrix Barth(const Geometry &, const Matrix &means, const Matrix &gradient);
    Eigen::Matrix3d Characteristic(I face);
    Matrix WBAP(const Geometry &, const Matrix &input, const std::vector<int> &mirrors,
                bool vectors, bool characteristics, const Eigen::VectorXd &activation, double threshold = .5,
                double centerWeight = 3.25);
}
