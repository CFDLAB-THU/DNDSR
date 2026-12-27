#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "ImmersedDiagnostics.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Runtime/Storage/Buffer.hpp"
#include <memory>
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include <map>
#include <optional>
#include <vector>

namespace DNDS::CFV
{
    struct DonorInputs;
}

namespace DNDS::Cauchy
{
    namespace WallLoad
    {
        struct Plan;
    }
    class FiniteVolume;
    struct ImmersedColumnFields;
    class EquationSystem;
    struct BoundarySettings;

    /// One visible fluid cell evaluates the polynomial for each physical
    /// observation. The load transfer to the residual has its own stencil.
    /// Receiver ordinals refer to the stationary FV boundary registry.
    struct ImmersedReceiver
    {
        index body, cell, faceRow;
        Geom::tPoint point, normal, arm, center;
        real weight, side;
        int zone;
        bool remote;
        index primitive, site;
        int ownerRank;
        index ownerRow;
    };

    struct ImmersedCurvature
    {
        struct Entry
        {
            index neighbor;
            Geom::tPoint coefficient;
            real side = 0;
        };
        std::vector<Entry> entries;
        bool complete = false;
        static ImmersedCurvature Fit(int dimension, real h, const std::vector<std::pair<index, Geom::tPoint>> &offsets);
    };

    /// No wall-wide gather. Geometry and small P1 differentiation maps are
    /// frozen for the lifetime of the matching stationary spatial operator.
    class ImmersedObservations
    {
        CFV::Math::CartesianTaylorBasisParameters _basis;
        std::vector<ImmersedReceiver> _sites;
        std::shared_ptr<const WallLoad::Plan> _plan;
        friend class ImmersedLoadBatch;
        /// Read only ready mean, reconstruction and optional station values.
        /// Local output rows are appended in quadrature order.
        DNDS_LOCAL_OPERATOR ImmersedLoads MeasureLocal(
            const EquationSystem &, const std::map<std::string, BoundarySettings> &,
            const CFV::DonorInputs &, std::optional<index>, OptionalRef<const ImmersedColumnFields> columns,
            Runtime::ExecutionContext, OptionalRef<std::vector<ImmersedSiteObservation>>) const;
        void Pack(const FiniteVolume &, const std::map<index, ImmersedCurvature> &);

    public:
        explicit ImmersedObservations(const FiniteVolume &);
        ImmersedObservations Placed(Runtime::ExecutionContext context) const;
        const std::vector<ImmersedReceiver> &Sites() const { return _sites; }
        ImmersedLoads Measure(const FiniteVolume &, const CFV::DonorInputs &, std::optional<index>,
                              OptionalRef<const ImmersedColumnFields> columns, Runtime::ExecutionContext context,
                              OptionalRef<std::vector<ImmersedSiteObservation>> rows = {}) const;
        static const ImmersedObservations &Of(const FiniteVolume &);
    };
}
