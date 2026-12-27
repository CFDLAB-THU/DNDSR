#include "CFV/Detail/ImmersedRows.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include <iterator>

namespace DNDS::CFV::Detail
{
    namespace
    {
        using Matrix = Eigen::MatrixXd;
        void Append(std::vector<real> &storage, const Matrix &matrix)
        {
            DNDS_check_throw_info(matrix.allFinite(), "nonfinite immersed reconstruction map");
            storage.insert(storage.end(), matrix.data(), matrix.data() + matrix.size());
        }

        // Ordinary observations carry all three components. Slip observations
        // contribute only the normal projection. No tangential penalty remains.
        Matrix Projector(const ImmersedObservation &point, int components)
        {
            if (point.wall && components == 3)
                return point.normal * point.normal.transpose();
            return Matrix::Identity(components, components);
        }

        Matrix Inverse(const Matrix &design, real relative, real absolute, int &rank)
        {
            Matrix inverse;
            rank = int(HardEigen::EigenSVDInverse(design, inverse, relative, absolute).rank);
            return inverse;
        }
    }

    void ImmersedRowBuilder::Direct(ImmersedRow row, const std::vector<ImmersedObservation> &sites,
                                    real h, real relative, real absolute)
    {
        DNDS_check_throw_info(!sites.empty() && h > 0 && row.wallSlots, "empty immersed gradient design");
        const int n = int(sites.size()), d = int(sites.front().basis.size());
        auto &storage = _maps.emplace_back();
        const auto prepare = [&](bool constrained, int components, int &rank)
        {
            Matrix design = Matrix::Zero(n * components, d * components);
            Eigen::VectorXd weights(n * components);
            for (int i = 0; i < n; ++i)
            {
                const auto &s = sites[i];
                const real w = !constrained && s.wall ? 0 : std::sqrt(s.weight);
                const Matrix projection = Projector(s, components);
                for (int a = 0; a < components; ++a)
                {
                    weights[a * n + i] = w;
                    for (int b = 0; b < components; ++b)
                        design.block(a * n + i, b * d, 1, d) = w * projection(a, b) * s.basis.transpose();
                }
            }
            // The pseudoinverse itself annihilates the slip tangent in
            // observation space. No separate projection pass is necessary.
            Append(storage, Inverse(design, relative, absolute, rank) * weights.asDiagonal() / h);
        };
        prepare(false, 1, row.freeRank);
        row.constrained = int(storage.size());
        prepare(true, row.law == ImmersedLaw::Slip ? 3 : 1, row.constrainedRank);
        row.count = n;
        _rows.push_back(row);
    }

    void ImmersedRowBuilder::Modal(ImmersedRow row, const std::vector<ImmersedObservation> &sites,
                                   const Matrix &diagonal, real penalty, real relative, real absolute)
    {
        DNDS_check_throw_info(!sites.empty() && row.wallSlots && std::isfinite(penalty) && penalty >= 0, "invalid immersed penalty");
        const int n = int(diagonal.rows()), components = row.law == ImmersedLaw::Slip ? 3 : 1;
        auto &storage = _maps.emplace_back();
        Append(storage, Inverse(diagonal, relative, absolute, row.freeRank));
        row.constrained = int(storage.size());
        real mass = 0;
        for (const auto &s : sites)
            mass += s.weight;
        DNDS_check_throw_info(std::isfinite(mass) && mass > 0, "empty immersed sampling measure");
        Matrix h = Matrix::Zero(n * components, n * components);
        for (int a = 0; a < components; ++a)
            h.block(a * n, a * n, n, n) = diagonal;
        Matrix right = Matrix::Zero(n * components, components);
        for (const auto &s : sites)
        {
            const auto projection = Projector(s, components);
            for (int a = 0; a < components; ++a)
                for (int b = 0; b < components; ++b)
                {
                    const real w = (penalty * s.weight / mass) * projection(a, b);
                    h.block(a * n, b * n, n, n).noalias() += w * s.basis * s.basis.transpose();
                    right.block(a * n, b, n, 1) += w * s.basis;
                }
        }
        const Matrix inverse = Inverse(h, relative, absolute, row.constrainedRank);
        Append(storage, inverse);
        row.coupling = int(storage.size());
        Append(storage, inverse * right);
        // Keep a basis and scalar gain for every no-slip site. Isothermal
        // flow targets and resolved turbulence targets are state-dependent.
        row.sites = int(storage.size());
        if (row.law != ImmersedLaw::Slip)
            for (const auto &s : sites)
            {
                Append(storage, s.basis);
                Append(storage, inverse * s.basis * (penalty * s.weight / mass));
                ++row.count;
            }
        _rows.push_back(row);
    }

    void ImmersedRowBuilder::AppendBlock(ImmersedRowBuilder &&block)
    {
        _rows.insert(_rows.end(), block._rows.begin(), block._rows.end());
        _maps.insert(_maps.end(), std::make_move_iterator(block._maps.begin()), std::make_move_iterator(block._maps.end()));
    }

    ImmersedRows ImmersedRowBuilder::Finish() const
    {
        for (size_t i = 1; i < _rows.size(); ++i)
            DNDS_check_throw_info(_rows[i - 1].cell < _rows[i].cell, "immersed rows must be unique and ordered");
        return {Runtime::BuildArrayRows<ImmersedRow>(_rows.size(), [](size_t)
                                                     { return 1; }, [&](size_t i, auto out)
                                                     { out[0] = _rows[i]; }, 1),
                Runtime::BuildArrayRows<real>(_maps.size(), [&](size_t i)
                                              { return _maps[i].size(); }, [&](size_t i, auto out)
                                              { std::copy(_maps[i].begin(), _maps[i].end(), out.begin()); })};
    }
}
