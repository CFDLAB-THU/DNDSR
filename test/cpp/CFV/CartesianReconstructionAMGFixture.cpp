#include "CartesianReconstructionAMGFixture.hpp"
#include "CFV/Detail/CartesianReconstructionAMG.hpp"
#include "CFV/CPU/ReconstructionAMGKernels.hpp"
#include <cstring>
#include <numeric>

namespace CartesianReconstructionAMGTest
{
    Projected Project(const S::Geometry &geometry, const std::vector<S::CellOperator> &raw,
                      const Matrix &means, const std::vector<I> &material, I modes)
    {
        const I owned = geometry.physical.owned;
        Projected result{std::vector<std::map<I, Matrix>>(size_t(owned)), Matrix::Zero(owned, Components * modes)};
        for (I cell = 0; cell < owned; ++cell)
        {
            auto &row = result.rows[size_t(cell)];
            row.emplace(cell, Matrix::Identity(modes, modes));
            if (!geometry.active[size_t(cell)])
                continue;
            const auto &op = raw[size_t(cell)];
            Matrix forcing = Matrix::Zero(modes, Components);
            for (const auto &face : op.faces)
                if (face.other == DNDS::UnInitIndex)
                    forcing += face.boundary - face.mean * means.row(cell);
                else
                {
                    const I donor = material[size_t(face.other)];
                    REQUIRE(donor != cell);
                    REQUIRE(donor < owned);
                    REQUIRE(geometry.active[size_t(donor)]);
                    const Matrix coupling = -op.inverse * face.coupling;
                    auto inserted = row.emplace(donor, Matrix::Zero(modes, modes));
                    inserted.first->second += coupling;
                    forcing += face.mean * (means.row(face.other) - means.row(cell));
                }
            const Matrix projected = op.inverse * forcing;
            for (I c = 0; c < Components; ++c)
                result.rhs.row(cell).segment(c * modes, modes) = projected.col(c).transpose();
        }
        return result;
    }
    Problem::Problem(F::FiniteVolumePlan metric, F::ReconstructionSettings controls, S::Geometry shape,
                     std::vector<S::CellOperator> operators, Matrix values, Matrix modes, std::vector<I> canonical)
        : metrics(std::move(metric)), settings(std::move(controls)), plan(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings)),
          geometry(std::move(shape)), material(std::move(canonical)), raw(std::move(operators)), means(std::move(values)), coefficients(std::move(modes)),
          mean(metrics.BuildField(Components)), input(plan.BuildCoefficients(Components)), boundary(plan.BuildBoundaryValues(Components))
    {
        REQUIRE(DNDS::MPIInfo(metrics.Space().Communicator()).size == 1);
        if (material.empty())
        {
            material.resize(geometry.physical.centers.size());
            std::iota(material.begin(), material.end(), I(0));
        }
        projected = Project(geometry, raw, means, material, plan.NRecDOF());
        S::Upload(mean, S::Poison(geometry, means).topRows(metrics.NumCellProc()));
        S::Upload(input, S::Poison(geometry, coefficients).topRows(metrics.NumCellProc()));
        auto bc = boundary.values.Write();
        I previous = -1;
        for (I q = 0; q < plan.NumBoundaryQuadrature(); ++q)
        {
            const auto point = plan.GetBoundaryQuadrature(q);
            CHECK(point.face >= previous);
            previous = point.face;
            REQUIRE(geometry.active[size_t(point.cell)]);
            const auto &faces = geometry.physical.cells[size_t(point.cell)];
            const auto found = std::find_if(faces.begin(), faces.end(), [&](const auto &face)
                                            { return face.id == point.face; });
            REQUIRE(found != faces.end());
            REQUIRE(found->other == DNDS::UnInitIndex);
            CHECK((found->normal - point.normal).norm() < 3e-12);
            CHECK(std::abs((point.point - found->center).dot(found->normal)) < 3e-12);
            for (I c = 0; c < Components; ++c)
                bc.View()(q, c) = W::BoundaryValue(point.point, int(c));
        }
    }
    Matrix Defect(const Problem &problem, const Matrix &coefficients)
    {
        Matrix result = problem.projected.rhs;
        const I modes = problem.plan.NRecDOF();
        for (I cell = 0; cell < result.rows(); ++cell)
        {
            if (!problem.geometry.active[size_t(cell)])
            {
                result.row(cell).setZero();
                continue;
            }
            for (const auto &[other, block] : problem.projected.rows[size_t(cell)])
                for (I c = 0; c < Components; ++c)
                    result.row(cell).segment(c * modes, modes) -=
                        (block * coefficients.row(other).segment(c * modes, modes).transpose()).transpose();
        }
        return result;
    }
    double Norm(const Problem &problem, const Matrix &defect)
    {
        double sum = 0;
        for (I cell = 0; cell < defect.rows(); ++cell)
            if (problem.geometry.active[size_t(cell)])
                sum += defect.row(cell).squaredNorm();
        return std::sqrt(sum);
    }
    Matrix Values(const R::Array<double> &array) { return S::P::Read(array); }
    void CheckValues(const R::Array<double> &array, const Matrix &expected, double tolerance) { N::Check(array, expected, tolerance); }
    Matrix HeldRows(const Problem &problem)
    {
        Matrix held = Matrix::Constant(problem.metrics.NumCell(), Components * problem.plan.NRecDOF(), S::Sentinel);
        for (I cell = 0; cell < held.rows(); ++cell)
            if (!problem.geometry.active[size_t(cell)])
                for (I col = 0; col < held.cols(); ++col)
                {
                    const uint64_t bits = col % 2 ? UINT64_C(0x8000000000000000) : UINT64_C(0x7ff8000000000031) + uint64_t(cell);
                    std::memcpy(&held(cell, col), &bits, sizeof(double));
                }
        return held;
    }
    void CheckHeld(const S::Geometry &geometry, const R::Array<double> &array, const Matrix &reference)
    {
        const auto values = Values(array);
        for (I cell = 0; cell < values.rows(); ++cell)
            if (!geometry.active[size_t(cell)])
                for (I col = 0; col < values.cols(); ++col)
                    CHECK(std::memcmp(&values(cell, col), &reference(cell, col), sizeof(double)) == 0);
    }
    void CheckOperator(const F::ReconstructionAMGOperator &op, const Problem &problem)
    {
        const I owned = problem.metrics.NumCell(), modes = problem.plan.NRecDOF();
        REQUIRE(op.modes == modes);
        REQUIRE(op.rowOffsets.GetDevice() == R::Device::Host());
        REQUIRE(op.columns.GetDevice() == R::Device::Host());
        REQUIRE(op.values.GetDevice() == R::Device::Host());
        const auto rows = op.rowOffsets.Read(), columns = op.columns.Read();
        const auto values = op.values.Read();
        REQUIRE(rows.View().RowCount() == owned + 1);
        REQUIRE(rows.View()(0, 0) == 0);
        const I entries = rows.View()(owned, 0);
        REQUIRE(columns.View().RowCount() == entries);
        REQUIRE(values.View().RowCount() == (entries + 1) * modes * modes);
        for (I cell = 0; cell < owned; ++cell)
        {
            const auto &expected = problem.projected.rows[size_t(cell)];
            REQUIRE(rows.View()(cell + 1, 0) - rows.View()(cell, 0) == I(expected.size()));
            I entry = rows.View()(cell, 0);
            for (const auto &[other, block] : expected)
            {
                REQUIRE(columns.View()(entry, 0) == other);
                for (I i = 0; i < modes; ++i)
                    for (I j = 0; j < modes; ++j)
                        if (other == cell)
                            CHECK(values.View()(entry * modes * modes + i * modes + j, 0) == (i == j ? 1 : 0));
                        else
                            CHECK(values.View()(entry * modes * modes + i * modes + j, 0) == doctest::Approx(block(i, j)).epsilon(3e-8).scale(1));
                ++entry;
            }
        }
        for (I at = entries * modes * modes; at < (entries + 1) * modes * modes; ++at)
            CHECK(values.View()(at, 0) == 0);
    }
    void EvaluateCPU(const Problem &problem, R::Array<double> &output)
    {
        const auto metricRead = problem.metrics.AcquireRead();
        metricRead.VisitTyped([&](const auto &metric)
                              {
            using View = std::decay_t<decltype(metric)>;
            if constexpr (std::is_same_v<View, F::CartesianFiniteVolumeView<2>> || std::is_same_v<View, F::CartesianFiniteVolumeView<3>>)
            {
                constexpr int dim = std::is_same_v<View, F::CartesianFiniteVolumeView<2>> ? 2 : 3;
                R::Array<double> rule(R::RowLayout::Dense(metric.faceRule.RowCount(), 4));
                {
                    auto write = rule.Write();
                    for (I q = 0; q < rule.RowCount(); ++q)
                        for (I c = 0; c < 4; ++c) write.View()(q, c) = metric.faceRule(q, c);
                }
                const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(metric.NumericalTopology(), problem.settings, rule,
                    F::ReconstructionCapabilities::ForSweeps(false));
                const auto bankRead = bank.AcquireRead();
                std::set<I> selected;
                for (I q = 0; q < problem.plan.NumBoundaryQuadrature(); ++q) selected.insert(problem.plan.GetBoundaryQuadrature(q).face);
                const std::vector<I> faces(selected.begin(), selected.end());
                auto ids = R::BuildArrayRows<F::LocalIndex>(faces.size(), [](size_t) { return 1; },
                    [&](size_t row, auto out) { out[0] = F::LocalIndex(faces[row]); }, 1);
                const auto idsRead = ids.Read();
                const F::Detail::CartesianReconstructionAMGGeometry<dim> geometry{metric.NumericalTopology(), bankRead.View(), DNDS::Geom::ReadGeometryRows<1>(idsRead)};
                const auto means = problem.mean.Owned().Read(), input = problem.input.Owned().Read(), boundary = problem.boundary.values.Read();
                auto write = output.Write();
                Matrix held(output.RowCount(), output.Layout().Width());
                for (I row = 0; row < held.rows(); ++row)
                    for (I col = 0; col < held.cols(); ++col) held(row, col) = write.View()(row, col);
                if (output.RowCount())
                    CHECK_THROWS(F::CPU::BuildCartesianReconstructionAMGDefect(geometry, means.View(), write.View().ConstView(), boundary.View(), write.View()));
                auto wrong = write.View(); --wrong.rows;
                CHECK_THROWS(F::CPU::BuildCartesianReconstructionAMGDefect(geometry, means.View(), input.View(), boundary.View(), wrong));
                if (geometry.boundaryFaces.RowCount())
                {
                    auto missing = geometry; --missing.boundaryFaces.rows;
                    CHECK_THROWS(F::CPU::BuildCartesianReconstructionAMGDefect(missing, means.View(), input.View(), boundary.View(), write.View()));
                }
                for (I row = 0; row < held.rows(); ++row)
                    for (I col = 0; col < held.cols(); ++col)
                        CHECK(std::memcmp(&held(row, col), &write.View()(row, col), sizeof(double)) == 0);
                F::CPU::BuildCartesianReconstructionAMGDefect(geometry, means.View(), input.View(), boundary.View(), write.View());
            } });
    }
}
