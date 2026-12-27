#pragma once

#include "Cauchy/Boundary/WallModelExchange.hpp"
#include "Cauchy/Boundary/ShiftedWall.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "DNDS/Runtime/Execution/LocalCompute.hpp"
#include "DNDS/Runtime/Storage/Metadata.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;

    /// Static donor slots refer to the packed mean buffer. A column is
    /// attached to a physical sample, even when its origin is in a hole.
    struct ImmersedColumn
    {
        WallModel::WallReference wall{};
        index first = 0, end = 0, site = -1, molecular = -1;
        real height = 0;
    };
    /// Each active subface quadrature point owns one row. Coefficients
    /// already include the conversion from physical to Cartesian area.
    struct ImmersedFluxRow
    {
        index first, end, point;
    };
    struct ImmersedFluxWeight
    {
        index slot;
        real coefficient;
    };

    struct ImmersedFluxProjection
    {
        Runtime::Array<ImmersedFluxRow> rows;
        Runtime::Array<ImmersedFluxWeight> weights;
        Runtime::MetadataBuffer<index> observers;
        std::optional<Runtime::RowTransferPlan> route;
        index ghosts = 0, repairedSites = 0, repairedRows = 0;
        real maxSourceDefect = 0, maxRowDefect = 0;
        ImmersedFluxProjection Placed(Runtime::ExecutionContext context) const;
    };

    /// The cell owner packs one state per query. Zero modes denotes the
    /// unmodified center used only for a molecular fallback.
    struct ImmersedPolynomialPoint
    {
        int cell, modes;
        real shape[9]{};
    };

    /// Slots in the center pull. A negative endpoint denotes the wall
    /// trace. A zero third weight selects linear interpolation.
    struct ImmersedRayBracket
    {
        int lower, upper, third, anchor;
        real fraction, rightCorrection, thirdWeight;
    };

    struct ImmersedSampling
    {
        bool fixed = false, polynomial = false;
        Runtime::MetadataBuffer<ImmersedPolynomialPoint> queries;
        Runtime::MetadataBuffer<ImmersedRayBracket> brackets;
        index clipped = 0, unsupported = 0;
    };

    struct ImmersedColumnPlan
    {
        Runtime::Array<ImmersedColumn> columns;
        Runtime::Array<WallModel::PointRow> stations;
        ImmersedFluxProjection projection;
        Runtime::RowTransferPlan route;
        index samples = 0, remote = 0;
        WallModel::MixedControls controls{1, 1e-5, 0, 0};
        ImmersedSampling sampling;
        static ImmersedColumnPlan Prepare(const FiniteVolume &volume);
        ImmersedColumnPlan Placed(Runtime::ExecutionContext context) const;
    };

    /// Local station operands. Array and metadata handles share immutable
    /// plan storage. No route, provider, binding or engine is reachable here.
    struct ImmersedColumnFields
    {
        Runtime::Array<ImmersedColumn> columns;
        Runtime::Array<WallModel::PointRow> stations;
        Runtime::Array<ImmersedFluxRow> rows;
        Runtime::Array<ImmersedFluxWeight> weights;
        Runtime::MetadataBuffer<index> observers;
        ImmersedSampling sampling;
        WallModel::MixedControls controls;
        PerfectGas gas;
        index remote;
        Runtime::Array<real> polynomialSamples, gradients, traces, packed;
        /// Physical traction, heating, selection kind and height per site.
        Runtime::Array<real> values, ghostValues;

        DNDS_LOCAL_OPERATOR void PackPolynomial(const Runtime::LocalCompute &, const Runtime::Array<real> &state,
                                                const Runtime::Array<real> &finalized);
        DNDS_LOCAL_OPERATOR void MatchReady(const Runtime::LocalCompute &, const Runtime::Array<real> &samples,
                                            bool withGradients);
        DNDS_LOCAL_OPERATOR void ProjectReady(const Runtime::LocalCompute &);
    };

    /// The spatial controller retains workspace-backed routes through
    /// publication. Direct pulls of a stage's means belong to its
    /// ReconstructionState. Only local operands enter the kernels.
    class ImmersedColumnWorkspace
    {
        bool _hasResults;
        std::optional<Runtime::TransferBinding> _polynomialBinding, _gradientBinding, _fluxBinding;

    public:
        ImmersedColumnFields local;
        /// A mean-only observation can run between the terminal residual
        /// and commit. Share the immutable tables and reuse the receive
        /// scratch under lease, but never overwrite published site results.
        struct Observation
        {
            ImmersedColumnFields fields;
            std::optional<Runtime::TransferBinding> accepted, results;
        };
        std::optional<Observation> observation;
        ImmersedColumnWorkspace(const ImmersedColumnPlan &, const PerfectGas &,
                                const Runtime::Array<real> &state, const Runtime::Array<real> &traces,
                                OptionalRef<const Runtime::Array<real>> gradient, bool observe);
        void Install(std::vector<Runtime::TransferBinding> &slot, size_t first);
        bool Polynomial() const { return local.sampling.polynomial; }
        const Runtime::TransferBinding &PolynomialBinding() const { return _polynomialBinding.value(); }
        const std::optional<Runtime::TransferBinding> &GradientBinding() const { return _gradientBinding; }
        const std::optional<Runtime::TransferBinding> &FluxBinding() const { return _fluxBinding; }
        const Runtime::Array<real> &Traces() const { return local.traces; }
    };
}
