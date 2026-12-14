#pragma once

#include "ImmersedDiagnostics.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "CFV/Prepare/ImmersedExtension.hpp"
#include "Geom/Interface/DistributedDonorPointRoute.hpp"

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

        std::vector<CFV::ImmersedValue> Extend(const Runtime::Array<real> &means, Runtime::Array<real> *rate) const;
        void WriteMeans(Runtime::Array<real> &means, const std::vector<CFV::ImmersedValue> &values) const;
    };

    /// A shared material catalog. Kinematics and stencil geometry are
    /// sampled independently at each physical stage.
    struct ImmersedWall
    {
        using Context = std::shared_ptr<Runtime::CommunicationContext>;
        using Array = Runtime::Array<real>;
        using Sample = std::function<Array(const Geom::DistributedDonorPointRoute &)>;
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
        real finest, viscosity, maximumTravel;
        bool HasZone(int zone) const;
        std::vector<Stage> At(real time, const Context &context) const;
        void CheckSupport(const std::vector<Stage> &poses, size_t body, const CFV::ImmersedSite &site) const;
        static CartesianMeshSettings Sizing(const DomainSettings &settings, real time);
        static PreparedDomainGeometry Initialize(const PreparedDomainGeometry &input, const DomainSettings &settings,
                                                 real time, ImmersedUpdate &update);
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
                              std::optional<index> body = {}) const;
    };

    /// Per-workspace frozen geometry. Dependent traces are refreshed at every
    /// residual from the supplied state, with no persistent field aliases.
    class ImmersedTrace
    {
        std::optional<CFV::ImmersedExtension> _plan;
        real _time = 0;
        std::vector<index> _faces;
        Runtime::Array<real> _values;

    public:
        const Runtime::Array<real> &Evaluate(const FiniteVolume &volume, const Runtime::Array<real> &owned, real time);
    };
}
