#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "ImmersedDiagnostics.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "CFV/Prepare/ImmersedExtension.hpp"
#include "CFV/Plans/ImmersedConstraints.hpp"
#include "Geom/Interface/DistributedDonorPointRoute.hpp"
#include "Geom/Cartesian/StationaryWallSupport.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;

    /// Values needed by a different stage on centers currently in solid.
    /// The common tree order remains fixed. Only fluid means are donors.
    struct ImmersedStage
    {
        std::optional<PreparedDomainGeometry> geometry; ///< Present if this mask differs from the endpoint.
        std::vector<index> rows;
        std::optional<CFV::ImmersedExtension> extension;
        real viscosity = 0;

        std::vector<CFV::ImmersedValue> Extend(const Runtime::Array<real> &means, OptionalRef<Runtime::Array<real>> rate) const;
        void WriteMeans(Runtime::Array<real> &means, const std::vector<CFV::ImmersedValue> &values) const;
    };

    /// A shared material catalog. Kinematics and stencil geometry are
    /// sampled independently at each physical stage.
    struct ImmersedWall
    {
        using Context = std::shared_ptr<Runtime::CommunicationContext>;
        using Array = Runtime::Array<real>;
        /// Prepare the accepted spatial publication once at the outer
        /// regrid boundary. Only the local phase runs inside a sampling batch.
        struct Sample
        {
            std::function<void()> prepare;
            std::function<Array(const Geom::DistributedDonorPointRoute &)> local;
        };
        struct Stage
        {
            RigidKinematics sample;
            Geom::RigidPose pose;
            CFV::ImmersedSite Site(const Geom::Cartesian::WallIntercept &wall,
                                   const Geom::tPoint &x, real h, real targetSide) const;
        };
        struct Body
        {
            Geom::Cartesian::ImmersedSurface surface;
            RigidMotion motion;
            real radius;
            bool centeredSphere;
            Stage At(real time, const Context &context) const;
        };
        std::vector<Body> bodies;
        std::optional<Geom::Cartesian::StationaryWallSupport> stationary;
        real finest, viscosity, maximumTravel;
        bool HasZone(int zone) const;
        struct ProjectionCache;
        struct ProjectionPreparation
        {
            std::shared_ptr<const CFV::ImmersedConstraints> constraints;
            std::shared_ptr<ProjectionCache> cache;
            /// Local counts of evaluated and reused imported-wall projections.
            std::pair<size_t, size_t> Counts() const;
        };
        static ProjectionPreparation PrepareConstraints(const PreparedDomainGeometry &geometry, const DomainSettings &settings);
        static Array PrepareFaceSites(const FiniteVolume &volume, const CFV::ImmersedConstraints &constraints, bool centers = false);
        std::vector<Stage> At(real time, const Context &context) const;
        std::vector<std::vector<Stage>> Stages(const std::vector<real> &times, const Context &context) const;

        struct Projection
        {
            std::vector<Geom::tPoint> points;
            std::vector<real> sizes, ranges;
            std::vector<Geom::Cartesian::WallIntercept> hits;
        };
        void Project(const std::vector<Stage> &poses, std::vector<Projection> &queries, const Context &context) const;
        void CheckSupport(const std::vector<Stage> &poses, size_t body, const CFV::ImmersedSite &site) const;
        static Geom::Cartesian::SourceMotion PassiveMotion(const DomainSettings &settings, real begin, real end);
        static real MinimumPassiveCap(const DomainSettings &settings);
        static CartesianMeshSettings Sizing(const DomainSettings &settings, real time);
        static PreparedDomainGeometry Initialize(const PreparedDomainGeometry &input, const DomainSettings &settings,
                                                 real time, ImmersedUpdate &update, bool place = true);
        struct Replacement
        {
            PreparedDomainGeometry geometry;
            Array history;
            std::optional<Array> initialRate;
            std::vector<ImmersedStage> stages;
        };
        std::optional<Replacement> Prepare(const PreparedDomainGeometry &geometry, const DomainSettings &settings,
                                           const Array &accepted, const std::function<Array()> &oldRate,
                                           const Sample &sample, real begin, real dt, real end,
                                           const TimeSettings &time, ImmersedUpdate &update) const;
        ImmersedLoads Measure(const PreparedDomainGeometry &geometry, const Array &state, real time,
                              std::optional<index> body = {}, OptionalRef<std::vector<ImmersedSiteObservation>> rows = {}) const;
    };

    /// Frozen geometry and donor scratch. The caller may retain the returned
    /// binding for a single pose and a fixed source allocation.
    class ImmersedTrace
    {
        std::optional<CFV::ImmersedExtension> _plan;
        real _time = 0;
        std::vector<index> _faces;
        index _rows = 0;
        Runtime::Array<real> _donors;
        std::optional<Runtime::Array<real>> _values;

    public:
        /// Prepare a new pose only on a cache miss. The controller keeps
        /// the binding alive until all independent requests are posted.
        Runtime::TransferBinding Prepare(const FiniteVolume &, const Runtime::Array<real> &, real time, Runtime::TransferOptions);
        const Runtime::Array<real> &ApplyReady(real viscosity, std::optional<Runtime::Array<real>> &output) const;
        const Runtime::Array<real> &ApplyReady(real viscosity);
        const Runtime::Array<real> &Evaluate(const FiniteVolume &volume, const Runtime::Array<real> &owned, real time);
        const Runtime::Array<real> &Traces() const { return _values.value(); }
    };
}
