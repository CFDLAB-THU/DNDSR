#pragma once

#include "CartesianGradientFixture.hpp"
#include "CartesianPolynomialFixture.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include <limits>

namespace CartesianSolidNumericsTest
{
    namespace P = CartesianGradientTest;
    namespace Q = CartesianPolynomialTest;
    namespace F = DNDS::CFV;
    namespace G = DNDS::Geom;
    namespace C = G::Cartesian;
    namespace R = DNDS::Runtime;
    namespace T = CartesianFVTest;
    using I = DNDS::index;
    using Matrix = Eigen::MatrixXd;
    using Point = Eigen::Vector3d;
    constexpr int WallZone = 23;
    constexpr double Sentinel = -913.25;
    enum class SolidCase
    {
        Low,
        High,
        All
    };
    R::Device TestDevice();
    inline R::ExecutionContext Context()
    {
        return TestDevice() == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(TestDevice().ordinal);
    }
    inline R::ExecutionStream Stream(R::EagerEngine &engine)
    {
        return TestDevice() == R::Device::Host() ? engine.CreateCPUStream()
                                                 : engine.CreateStream(std::make_shared<R::CUDALauncher>(TestDevice().ordinal));
    }
    inline R::RowLayout Layout(T::D::SfcOrdering order, I width)
    {
        return order == T::D::SfcOrdering::Morton ? R::RowLayout::Dense(0, width, width + 3)
                                                  : R::RowLayout::TiledColMajor(0, width, 16);
    }
    struct Geometry
    {
        P::Geometry physical;
        std::vector<uint8_t> active;
        P::Geometry leafPhysical;
        std::vector<uint8_t> leafActive;
        std::vector<I> cellToLeaf, leafToCell;
        I solidFaces = 0, parentOneWalls = 0, splitWalls = 0;
    };
    template <int dim>
    struct Fixture
    {
        C::CartesianCellSpace<dim> space;
        C::CartesianSolidMask<dim> mask;
        Geometry geometry;
        Fixture(T::D::SfcOrdering order, bool adaptive, SolidCase kind = SolidCase::High,
                bool rotated = true, unsigned level = 2, bool defaultRootZones = false)
            : space(BuildSpace(order, adaptive, rotated, level, defaultRootZones)),
              mask(BuildMask(space, kind)), geometry(BuildGeometry(space, kind)) {}

        static C::CartesianCellSpace<dim> BuildSpace(T::D::SfcOrdering order, bool adaptive, bool rotated,
                                                     unsigned level, bool defaultRootZones)
        {
            const auto base = P::Space<dim>(order, adaptive, level, 1, MPI_COMM_WORLD, rotated);
            if (!defaultRootZones)
                return base;
            // Omit boundary labels deliberately: this is Geom's public default.
            return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(base.Mesh().Topology(), base.Mesh().Root()));
        }

        static std::pair<Point, Point> Bounds(const C::CartesianCellSpace<dim> &space, SolidCase kind)
        {
            Point lower = Point::Zero(), upper = Point::Zero();
            for (int a = 0; a < dim; ++a)
            {
                lower[a] = -20;
                upper[a] = 20;
            }
            double cut = space.Mesh().Root().origin[0];
            for (int a = 0; a < dim; ++a)
                cut += .5 * space.Mesh().Root().side * space.Mesh().Root().axes[0][a];
            cut += (kind == SolidCase::Low ? .031 : -.031) * space.Mesh().Root().side;
            // Avoid endpoint-rounding ties. The slab support contains the
            // full fixture, so full-box containment is elementary.
            if (kind == SolidCase::Low)
                upper[0] = cut;
            if (kind == SolidCase::High)
                lower[0] = cut;
            return {lower, upper};
        }
        static C::CartesianSolidMask<dim> BuildMask(const C::CartesianCellSpace<dim> &space, SolidCase kind)
        {
            const auto [lower, upper] = Bounds(space, kind);
            G::AnalyticFrame frame;
            frame.origin = .5 * (lower + upper);
            const auto body = C::SolidBodyCertificate::Analytic(37, WallZone,
                                                                G::AnalyticRegion::Box(dim, .5 * (upper - lower), frame));
            return C::CartesianSolidMask<dim>::Prepare(space, {body});
        }
        static Geometry BuildGeometry(const C::CartesianCellSpace<dim> &space, SolidCase kind, bool compact = true)
        {
            Geometry result;
            result.physical = P::MakeGeometry(space);
            const auto [lower, upper] = Bounds(space, kind);
            auto &g = result.physical;
            result.active.resize(g.centers.size());
            for (size_t cell = 0; cell < g.centers.size(); ++cell)
            {
                // Independent extrema of all physical cell vertices. No solid
                // records, ActiveFaces or numerical-topology helper is queried.
                bool inside = true;
                for (int vertex = 0; vertex < (1 << dim); ++vertex)
                {
                    Point point = g.centers[cell];
                    for (int a = 0; a < dim; ++a)
                        point += ((vertex >> a) & 1 ? .5 : -.5) * g.side[cell] * g.axes.col(a);
                    for (int a = 0; a < dim; ++a)
                        inside = inside && point[a] >= lower[a] && point[a] <= upper[a];
                }
                result.active[cell] = !inside;
            }
            const auto read = space.Mesh().AcquireRead();
            const auto mesh = read.HostView();
            for (I cell = 0; cell < g.owned; ++cell)
            {
                if (!result.active[size_t(cell)])
                {
                    g.cells[size_t(cell)].clear();
                    continue;
                }
                for (auto &face : g.cells[size_t(cell)])
                    if (face.other != DNDS::UnInitIndex && !result.active[size_t(face.other)])
                    {
                        ++result.solidFaces;
                        result.parentOneWalls += mesh.FaceCells(face.id)[1] == cell;
                        result.splitWalls += std::abs(g.side[size_t(cell)] - g.side[size_t(face.other)]) > 1e-13;
                        face.other = DNDS::UnInitIndex;
                        face.zone = WallZone;
                    }
            }
            result.leafPhysical = result.physical;
            result.leafActive = result.active;
            result.leafToCell.assign(result.active.size(), DNDS::UnInitIndex);
            for (I leaf = 0; leaf < I(result.active.size()); ++leaf)
                if (!compact || result.active[size_t(leaf)])
                {
                    result.leafToCell[size_t(leaf)] = I(result.cellToLeaf.size());
                    result.cellToLeaf.push_back(leaf);
                }
            if (compact)
            {
                P::Geometry numerical;
                numerical.dim = g.dim;
                numerical.axes = g.axes;
                numerical.faces = g.faces;
                for (const auto leaf : result.cellToLeaf)
                {
                    numerical.centers.push_back(g.centers[size_t(leaf)]);
                    numerical.side.push_back(g.side[size_t(leaf)]);
                    if (leaf < g.owned)
                    {
                        ++numerical.owned;
                        numerical.cells.push_back(g.cells[size_t(leaf)]);
                        for (auto &face : numerical.cells.back())
                            if (face.other != DNDS::UnInitIndex)
                                face.other = result.leafToCell[size_t(face.other)];
                    }
                }
                result.physical = std::move(numerical);
                result.active.assign(result.cellToLeaf.size(), 1);
            }
            return result;
        }
    };
    void Upload(R::Array<double> &, const Matrix &);
    void Upload(F::FVField &, const Matrix &);
    Matrix Poison(const Geometry &, Matrix);
    Matrix WithHoleValue(const Geometry &, Matrix, double value = Sentinel);
    void Check(const Geometry &, const R::Array<double> &, const Matrix &, double hole = Sentinel, I first = 0, double tolerance = 2e-9);
    inline void CheckMask(const Geometry &g, const F::FiniteVolumePlan &metrics)
    {
        REQUIRE(metrics.NumCell() == g.physical.owned);
        REQUIRE(metrics.NumCellProc() == I(g.cellToLeaf.size()));
        const auto &numbering = metrics.CartesianNumbering();
        for (I leaf = 0; leaf < I(g.leafToCell.size()); ++leaf)
            CHECK(numbering.LeafToCell(leaf) == g.leafToCell[size_t(leaf)]);
        for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
            CHECK(numbering.CellToLeaf(cell) == g.cellToLeaf[size_t(cell)]);
        const auto field = metrics.BuildField(5);
        CHECK(field.Owned().RowCount() == metrics.NumCell());
        CHECK(field.Ghost().RowCount() == metrics.NumCellProc() - metrics.NumCell());
        CHECK(field.Owned().Layout().Elements() == size_t(metrics.NumCell()) * 5);
        CHECK(field.Ghost().Layout().Elements() == size_t(metrics.NumCellProc() - metrics.NumCell()) * 5);
        CHECK(metrics.NumCell() <= g.leafPhysical.owned);
        const auto read = metrics.AcquireRead();
        read.VisitTyped([&](const auto &view)
                        {
            using View = std::decay_t<decltype(view)>;
            if constexpr (std::is_same_v<View, F::CartesianFiniteVolumeView<2>> ||
                          std::is_same_v<View, F::CartesianFiniteVolumeView<3>>)
                for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
                    CHECK(view.IsActive(cell) == bool(g.active[size_t(cell)])); });
    }
    struct FaceOperator
    {
        I other;
        Matrix coupling;
        Eigen::VectorXd mean;
        Matrix boundary;
    };
    struct CellOperator
    {
        Matrix matrix, inverse;
        std::vector<FaceOperator> faces;
    };
    std::vector<CellOperator> Operators(const Geometry &, const F::ReconstructionSettings &, const Q::Polynomial &);
    struct Reference
    {
        Matrix action, rhs, inverse;
    };
    Reference Linear(const Geometry &, const std::vector<CellOperator> &, const Matrix &, const Matrix &);
    Matrix Sweep(const Geometry &, const std::vector<CellOperator> &, const F::ReconstructionSettings &,
                 const Matrix &, const Matrix &, const Matrix *target = nullptr, const Eigen::VectorXd *alpha = nullptr);
    Matrix WBAP(const Geometry &, const F::ReconstructionSettings &, const Matrix &, int order,
                const std::vector<int> &mirrorZones, const std::vector<I> &vectorStarts,
                const Eigen::VectorXd &indicator, double threshold = .5);
    template <int dim>
    std::pair<Matrix, Matrix> PolynomialValues(const Fixture<dim> &fixture, const Q::Polynomial &polynomial, bool perturb = true,
                                               const Geometry *selectedGeometry = nullptr)
    {
        const auto &geometry = selectedGeometry ? *selectedGeometry : fixture.geometry;
        const auto read = fixture.space.Mesh().AcquireRead();
        const auto mesh = read.HostView();
        Matrix means(geometry.cellToLeaf.size(), Q::Components), coefficients(geometry.cellToLeaf.size(), Q::Components * polynomial.Modes());
        for (I cell = 0; cell < I(geometry.cellToLeaf.size()); ++cell)
        {
            const auto leaf = geometry.cellToLeaf[size_t(cell)];
            const auto key = mesh.CellKey(leaf);
            const double half = std::ldexp(.5, -int(key.level));
            Point center = Point::Zero();
            for (int a = 0; a < dim; ++a)
                center[a] = std::ldexp(double(key.anchor[a]), -int(mesh.height)) + half;
            for (int c = 0; c < Q::Components; ++c)
            {
                means(cell, c) = polynomial.CellMean(center, half, c);
                const auto modes = polynomial.CellCoefficients(center, half, c);
                for (int k = 0; k < polynomial.Modes(); ++k)
                    coefficients(cell, c * polynomial.Modes() + k) = modes[k + 1] +
                                                                     (perturb ? .01 * std::sin(double(fixture.space.Cells().LocalToGlobal(leaf)) + 2 * c + k + 1) : 0);
            }
        }
        return {means, coefficients};
    }
}
