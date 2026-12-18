#pragma once

#include "CartesianTreeCellFixture.hpp"
#include "Cauchy/Implicit/LinearProblem.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <map>

namespace CartesianTreeJacobianTest
{
    using namespace CartesianTreeCellTest;
    struct Mode
    {
        bool full = true, evaluated = false, rowMajor = false, physicalBoundary = true, roe = false, selected = false, native = false;
    };
    inline std::vector<Mode> Modes(bool acm)
    {
        if (acm)
            return {{true, false, false, true}, {true, false, true, false}, {true, false, false, true, false, true}, {true, false, true, false, false, false, true}};
        return {{false, false, false, true}, {false, true, false, false}, {true, false, false, true}, {true, true, false, true}, {true, false, true, false}, {true, false, false, true, true, false}, {true, true, false, true, true, false}, {true, false, false, true, false, true}, {true, true, false, true, false, true}, {true, false, false, true, true, true}, {true, true, false, true, true, true}, {true, false, true, false, false, false, true}};
    }
    inline bool Selected(I column, bool acm) { return column != 1 && (acm || column != 3); }
    struct OracleRow
    {
        Matrix diagonal;
        std::map<I, Matrix> neighbors;
        std::map<I, double> strengths;
    };
    using Oracle = std::vector<OracleRow>;
    struct Record
    {
        Matrix diagonal, action, jacobi;
    };
    Eigen::VectorXd Probe(const Point &, I width);
    Eigen::VectorXd RightHandSide(const Point &, I width);
    double InverseTime(const Point &);
    Oracle BuildOracle(const Geometry &, bool acm, Mode);
    Record Run(const C::PreparedDomainGeometry &, const std::vector<Point> &ownedCenters,
               const std::vector<uint8_t> &ownedActive, const Geometry *oracleGeometry,
               const C::DomainSettings &, bool acm, Mode, int backend);
}
