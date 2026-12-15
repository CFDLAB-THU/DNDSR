#pragma once

#include "Cauchy/Physics/FlowState.hpp"
#include "Cauchy/Motion/RigidFrameParameters.hpp"
#include "Geom/Spatial/ElementGeometry.hpp"
#include "DNDS/Config/ConfigParam.hpp"

namespace DNDS::Cauchy
{
    /// World coordinates and derivatives at one absolute physical time.
    /// Orientation maps material axes to world axes, in (w,x,y,z) order.
    struct RigidKinematics
    {
        Vector3 center{}, velocity{}, angularVelocity{};
        std::array<real, 4> orientation{1, 0, 0, 0};
        std::optional<Vector3> acceleration, angularAcceleration;
    };

    /// Immutable, repeatable callbacks. No stepper state or collectives in
    /// the provider. The envelope covers every point in the supplied ball.
    struct PrescribedTrajectory
    {
        uint64_t revision = 0;
        std::function<RigidKinematics(real)> sample;
        std::function<real(real begin, real end, real radius)> travelUpper;
    };

    struct RigidExpressionSettings
    {
        std::vector<std::string> exprs;
        real maxTranslationSpeed = 0, maxAngularSpeed = 0;
        DNDS_DECLARE_CONFIG(RigidExpressionSettings)
        {
            DNDS_FIELD(exprs, "ExprTk program in absolute time t. Set x,y,z, qw,qx,qy,qz, linear v and angular w components and optional a,alpha components. Return zero");
            DNDS_FIELD(maxTranslationSpeed, "Upper bound on the world center speed over the entire motion");
            DNDS_FIELD(maxAngularSpeed, "Upper bound on the angular speed over the entire motion");
        }
    };

    /// Prescribed constant or analytical rigid motion. Reference coordinates
    /// stay unchanged; absolute fluid vectors use the moving mesh's axes.
    struct RigidMotionSettings
    {
        Vector3 angularVelocity{}, translationVelocity{}, center{};
        std::shared_ptr<const PrescribedTrajectory> trajectory;
        RigidExpressionSettings exprtk;
        void BindExpression(int dimension);
        void Validate(int dimension) const;
        DNDS_DECLARE_CONFIG(RigidMotionSettings)
        {
            DNDS_FIELD(angularVelocity, "Constant angular velocity in mesh/world initial axes; 2D requires the z axis");
            DNDS_FIELD(translationVelocity, "Constant ground-frame velocity of the reference center");
            DNDS_FIELD(center, "Fixed reference rotation center at time zero");
            config.field_section(&T::exprtk, "exprtk", "Prescribed analytical motion in world units, exclusive with constant velocities");
        }
    };

    /// Immutable stage-time kinematics, prepared once outside point loops.
    /// Stored momentum is absolute velocity expressed in these moving axes;
    /// energy is absolute total energy. No relative kinetic-energy correction.
    struct RigidFrame
    {
        Geom::RigidPose pose;
        Vector3 angularVelocity{}, centerVelocity{}, center{};
        bool moving = false;
        /// Freeze value-only kernel parameters outside point loops. The pose
        /// owner stays on the host; no Eigen object ABI is uploaded to CUDA.
        RigidFrameParameters KernelParameters() const;
        Vector3 GridVelocity(const Vector3 &referencePoint) const;
        Vector3 WorldVector(const Vector3 &local) const;
        Vector3 LocalVector(const Vector3 &world) const;
        Vector3 WorldPoint(const Vector3 &referencePoint) const;
        FlowState WorldState(FlowState local) const;
        FlowState LocalState(FlowState world) const;
        /// Component-axis source only: -Omega cross momentum; no energy work.
        FlowState RotationSource(const FlowState &state) const;
        /// Column-major negative source derivative used by the implicit
        /// residual mass*U - scale*RHS. Volume/scaling are caller policy.
        std::array<real, 25> NegativeSourceJacobian() const;
    };

    /// Solver motion policy; Geom consumes the resulting pose without any
    /// knowledge of physical time, fluid states or moving-frame source terms.
    class RigidMotion
    {
        RigidMotionSettings _settings;
        int _dimension;

    public:
        explicit RigidMotion(RigidMotionSettings settings, int dimension);
        const RigidMotionSettings &Settings() const { return _settings; }
        RigidKinematics Sample(real time) const;
        real TravelUpper(real begin, real end, real radius) const;
        void ValidateTravelSample(real begin, real time, real radius, real bound) const;
        RigidFrame At(real time) const;
    };
}
