#pragma once

#include "ImmersedDiagnostics.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "CFV/Prepare/ImmersedExtension.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;

    /// Immutable Cauchy policy. The material wall and tree are shared across
    /// mask epochs. Only dependent traces change during nonlinear sweeps.
    struct ImmersedWall
    {
        Geom::Cartesian::ImmersedSurface surface;
        RigidMotion motion;
        real radius, finest, viscosity, maximumTravel;
        bool centeredSphere;

        struct Stage
        {
            RigidKinematics sample;
            Geom::RigidPose pose;
            CFV::ImmersedSite Site(const Geom::Cartesian::WallIntercept &wall,
                                   const Geom::tPoint &x, real h, real targetSide) const;
        };
        Stage At(real time, const std::shared_ptr<Runtime::CommunicationContext> &context) const;
        static PreparedDomainGeometry Initialize(const PreparedDomainGeometry &input, const DomainSettings &settings,
                                                 real time, ImmersedUpdate &update);
        struct Replacement
        {
            PreparedDomainGeometry geometry;
            std::vector<index> fresh;
            std::vector<CFV::ImmersedValue> history;
        };
        std::optional<Replacement> Prepare(const PreparedDomainGeometry &geometry, const Runtime::Array<real> &accepted,
                                           real begin, real end, const TimeSettings &time, ImmersedUpdate &update) const;
        ImmersedLoads Measure(const PreparedDomainGeometry &geometry, const Runtime::Array<real> &state, real time) const;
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
