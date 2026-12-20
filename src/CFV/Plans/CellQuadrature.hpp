#pragma once

#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Config/IndexWidths.hpp"
#include "CFV/Plans/QuadratureLayout.hpp"

namespace DNDS::CFV
{
    /// Optional volume-rule payload requested during FV setup. Prefixes are
    /// cell-major, in element quadrature order. A full-local rule includes the
    /// owned prefix unchanged; consumers need not create another prefix.
    struct CellQuadratureRequest
    {
        int order = 1;
        bool fullLocal = false;
        bool coordinates = true;
        bool weights = true;
    };

    class CellQuadrature
    {
        QuadratureLayout _offsets;
        Runtime::Array<real> _points{Runtime::RowLayout::Dense(0, 3)};
        Runtime::Array<real> _weights{Runtime::RowLayout::Dense(0, 1)};
        Runtime::Array<real> _reference{Runtime::RowLayout::Dense(0, 4)};
        CellQuadratureRequest _request;
        friend class FiniteVolumePlan;
        friend class CellQuadratureRead;

    public:
        int Order() const { return _request.order; }
        bool FullLocal() const { return _request.fullLocal; }
        bool IsArithmetic() const { return _offsets.IsUniform(); }
        bool HasCoordinates() const { return _request.coordinates; }
        bool HasWeights() const { return _request.weights; }
        /// Logical owned numerical payload; shared mesh/activity are excluded.
        uint64_t PayloadBytes() const;
        const Runtime::Array<LocalIndex> &Offsets() const { return _offsets; }
        const QuadratureLayout &PointLayout() const { return _offsets; }
        const Runtime::Array<real> &Points() const
        {
            DNDS_check_throw_info(!IsArithmetic(), "arithmetic volume quadrature has no point array; use the typed read");
            return _points;
        }
        const Runtime::Array<real> &Weights() const
        {
            DNDS_check_throw_info(!IsArithmetic(), "arithmetic volume quadrature has no weight array; use the typed read");
            return _weights;
        }
        CellQuadrature Placed(Runtime::Device device, Runtime::ExecutionContext context) const;
    };
}
