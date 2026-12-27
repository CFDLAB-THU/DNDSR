#pragma once

#include "CartesianTreeFixture.hpp"
#include "Cauchy/State/MeanStateCheck.hpp"
#include "Cauchy/State/StateDiagnostics.hpp"
#include "Cauchy/Core/TimeStageOperators.hpp"
#include "Cauchy/Implicit/NonlinearOperators.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include <set>
#include <cstring>

namespace CartesianTreeCellTest
{
    using namespace CartesianTreeCauchyTest;
    constexpr double Poison = std::numeric_limits<double>::quiet_NaN();

    // Derive numerical ordering from the independent physical leaf oracle.
    // Owners and then ghosts retain their original order; no production
    // numbering or numerical topology is used to select these rows.
    inline Geometry CompactGeometry(const Geometry &leaves)
    {
        Geometry result;
        result.physical.dim = leaves.physical.dim;
        result.physical.faces = leaves.physical.faces;
        result.physical.axes = leaves.physical.axes;
        result.parentOneWalls = leaves.parentOneWalls;
        result.splitWalls = leaves.splitWalls;
        result.ownedHoleGhostActive = leaves.ownedHoleGhostActive;
        result.ghostOnlyActiveFaces = leaves.ghostOnlyActiveFaces;
        std::vector<I> leafToCell(leaves.active.size(), DNDS::UnInitIndex);
        for (I leaf = 0; leaf < I(leaves.active.size()); ++leaf)
            if (leaves.active[size_t(leaf)])
            {
                leafToCell[size_t(leaf)] = I(result.physical.centers.size());
                result.physical.centers.push_back(leaves.physical.centers[size_t(leaf)]);
                result.physical.side.push_back(leaves.physical.side[size_t(leaf)]);
                result.active.push_back(1);
                if (leaf < leaves.physical.owned)
                {
                    ++result.physical.owned;
                    result.physical.cells.push_back(leaves.physical.cells[size_t(leaf)]);
                }
            }
        for (auto &faces : result.physical.cells)
            for (auto &face : faces)
                if (face.other != DNDS::UnInitIndex)
                {
                    REQUIRE(face.other >= 0);
                    REQUIRE(size_t(face.other) < leafToCell.size());
                    const auto other = leafToCell[size_t(face.other)];
                    REQUIRE(other != DNDS::UnInitIndex);
                    face.other = other;
                }
        return result;
    }

    template <class T>
    std::vector<T> CompactOwned(const Geometry &leaves, const std::vector<T> &values)
    {
        REQUIRE(values.size() == size_t(leaves.physical.owned));
        std::vector<T> result;
        for (I leaf = 0; leaf < leaves.physical.owned; ++leaf)
            if (leaves.active[size_t(leaf)])
                result.push_back(values[size_t(leaf)]);
        return result;
    }

    inline void Upload(R::Array<double> &array, const Matrix &values, R::ExecutionContext context)
    {
        REQUIRE(array.RowCount() == values.rows());
        REQUIRE(array.Layout().Width() == size_t(values.cols()));
        R::Array<double> host(array.Layout());
        {
            auto write = host.Write();
            for (I row = 0; row < values.rows(); ++row)
                for (I col = 0; col < values.cols(); ++col)
                    write.View()(row, col) = values(row, col);
        }
        array.CopyFrom(host, context).Wait();
    }
    inline Matrix Read(const R::Array<double> &array)
    {
        const auto host = array.To(R::Device::Host());
        const auto read = host.Read();
        Matrix result(host.RowCount(), host.Layout().Width());
        for (I row = 0; row < result.rows(); ++row)
            for (I col = 0; col < result.cols(); ++col)
                result(row, col) = read.View()(row, col);
        return result;
    }
    inline Matrix PoisonHoles(const Geometry &g, Matrix values)
    {
        for (I row = 0; row < values.rows(); ++row)
            if (!g.active[size_t(row)])
                values.row(row).setConstant(Poison);
        return values;
    }
    inline Matrix Means(const Geometry &g, bool acm)
    {
        Matrix result(g.physical.owned, acm ? 4 : 5);
        for (I row = 0; row < result.rows(); ++row)
            result.row(row) = State(g.physical.centers[size_t(row)], acm, 1).transpose();
        return PoisonHoles(g, std::move(result));
    }
    inline Matrix Values(const Geometry &g, I width, double factor)
    {
        Matrix result(g.physical.owned, width);
        for (I row = 0; row < result.rows(); ++row)
            for (I col = 0; col < width; ++col)
            {
                const auto &x = g.physical.centers[size_t(row)];
                result(row, col) = factor * (col + 1) * (1 + .17 * x[0] - .09 * x[1] + .04 * x[2]);
            }
        return PoisonHoles(g, std::move(result));
    }
    inline double Volume(const Geometry &g, I cell) { return std::pow(g.physical.side[size_t(cell)], g.physical.dim); }
    inline I ActiveCount(const Geometry &g)
    {
        return std::count(g.active.begin(), g.active.begin() + g.physical.owned, uint8_t(1));
    }
    inline void CheckRows(const Geometry &g, const R::Array<double> &array, const Matrix &expected, double hole = 0)
    {
        const auto actual = Read(array);
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        for (I row = 0; row < actual.rows(); ++row)
            for (I col = 0; col < actual.cols(); ++col)
            {
                INFO("row=", row, ", component=", col);
                if (!g.active[size_t(row)] && std::isnan(hole))
                    CHECK(std::isnan(actual(row, col)));
                else
                    CHECK(actual(row, col) == doctest::Approx(g.active[size_t(row)] ? expected(row, col) : hole).epsilon(3e-11).scale(1));
            }
    }
    inline void CheckVector(const std::vector<double> &actual, const std::vector<double> &expected)
    {
        REQUIRE(actual.size() == expected.size());
        for (size_t i = 0; i < actual.size(); ++i)
        {
            INFO("summary slot=", i);
            if (std::isnan(expected[i]))
                CHECK(std::isnan(actual[i]));
            else if (std::isinf(expected[i]))
                CHECK(actual[i] == expected[i]);
            else
                CHECK(actual[i] == doctest::Approx(expected[i]).epsilon(3e-11).scale(1));
        }
    }
    inline void CheckHoleCopy(const Geometry &g, const R::Array<double> &array, const Matrix &reference)
    {
        const auto actual = Read(array);
        for (I row = 0; row < actual.rows(); ++row)
            if (!g.active[size_t(row)])
                for (I col = 0; col < actual.cols(); ++col)
                    CHECK(std::memcmp(&actual(row, col), &reference(row, col), sizeof(double)) == 0);
    }
    inline C::EquationDofs Field(const C::FiniteVolume &plan, int layout)
    {
        const I width = I(plan.Equation().Schema().LogicalComponents().size());
        const auto shape = plan.Metrics().Device() != R::Device::Host() ? R::RowLayout::Dense(0, width) : layout == 1 ? R::RowLayout::ColMajor(0, width, {8, 1})
                                                                                                      : layout == 2   ? R::RowLayout::TiledColMajor(0, width, 32)
                                                                                                                      : R::RowLayout::Dense(0, width, width + 3);
        return C::EquationDofs::Coupled(plan.Equation().Schema(), plan.Metrics().BuildField(shape));
    }
    template <class Action>
    void Backends(const C::FiniteVolume &host, Action &&action)
    {
        for (int backend = 0; backend < 3; ++backend)
        {
            const bool device = backend == 2 && TestDevice() != R::Device::Host();
            INFO("consumer backend=", backend, ", device=", device);
            R::EagerEngine engine(backend == 1 ? 1 : 0, std::make_shared<R::AccessTrackingContext>());
            auto lane = engine.CreateCPUStream();
#ifdef DNDS_USE_CUDA
            if (device)
                lane = engine.CreateStream(std::make_shared<R::CUDALauncher>(TestDevice().ordinal));
#endif
            const auto plan = device ? host.Placed(TestDevice(), lane.Context()) : host;
            action(plan, engine, lane, backend);
            engine.Synchronize();
        }
    }
    template <int dim>
    void CheckTwoActiveSizes(const Fixture<dim> &fixture)
    {
        int sizes[2]{};
        for (I row = 0; row < fixture.geometry.physical.owned; ++row)
            if (fixture.geometry.active[size_t(row)])
            {
                const double h = fixture.geometry.physical.side[size_t(row)];
                CHECK((h == 1.8 / 2 || h == 1.8 / 4));
                sizes[h == 1.8 / 2 ? 0 : 1] = 1;
            }
        MPI_Allreduce(MPI_IN_PLACE, sizes, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        CHECK(sizes[0] == 1);
        CHECK(sizes[1] == 1);
    }
}
