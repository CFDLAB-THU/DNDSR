#include "Cauchy/Motion/RigidMotion.hpp"
#include <Eigen/Geometry>

namespace DNDS::Cauchy
{
    namespace
    {
        Geom::tPoint Point(const Vector3 &v) { return {v[0], v[1], v[2]}; }
        Vector3 Vector(const Geom::tPoint &v) { return {v[0], v[1], v[2]}; }
    }
    void RigidMotionSettings::Validate(int dimension) const
    {
        DNDS_check_throw_info(dimension == 2 || dimension == 3, "rigid motion requires a 2D/3D domain");
        DNDS_check_throw_info(!trajectory || (trajectory->revision && trajectory->sample && trajectory->travelUpper &&
                                              angularVelocity == Vector3{} && translationVelocity == Vector3{}),
                              "a prescribed trajectory needs a revision and both callbacks, without constant velocities");
        for (const auto &v : {angularVelocity, translationVelocity, center})
            for (real component : v)
                DNDS_check_throw_info(std::isfinite(component), "nonfinite rigid-motion parameter");
        DNDS_check_throw_info(dimension != 2 || (angularVelocity[0] == 0 && angularVelocity[1] == 0 && translationVelocity[2] == 0),
                              "planar rigid motion requires z-axis rotation and in-plane translation");
    }
    RigidMotion::RigidMotion(RigidMotionSettings settings, int dimension)
        : _settings(std::move(settings)), _dimension(dimension) { _settings.Validate(dimension); }

    real RigidMotion::TravelUpper(real begin, real end, real radius) const
    {
        DNDS_check_throw_info(std::isfinite(begin) && std::isfinite(end) && end > begin && std::isfinite(radius) && radius > 0,
                              "invalid rigid travel interval or radius");
        const real bound = _settings.trajectory ? _settings.trajectory->travelUpper(begin, end, radius) : (end - begin) * (Point(_settings.translationVelocity).norm() + radius * Point(_settings.angularVelocity).norm());
        DNDS_check_throw_info(std::isfinite(bound) && bound >= 0, "invalid prescribed travel bound");
        if (_settings.trajectory)
        {
            ValidateTravelSample(begin, begin + (end - begin) * .5, radius, bound);
            ValidateTravelSample(begin, end, radius, bound);
        }
        return bound;
    }

    void RigidMotion::ValidateTravelSample(real begin, real time, real radius, real bound) const
    {
        if (!_settings.trajectory)
            return;
        const auto start = Point(Sample(begin).center);
        const auto current = Point(Sample(time).center);
        const real translation = (current - start).norm();
        // For two rotations the two nonzero singular values of their
        // difference coincide. At least one of the antipodal maximizers
        // has displacement at least hypot(translation, rotation chord).
        const real chord = radius * (At(time).pose.rotation - At(begin).pose.rotation).norm() / std::sqrt(real(2));
        const real eps = 64 * std::numeric_limits<real>::epsilon() * std::max({real(1), radius, start.norm(), current.norm()});
        DNDS_check_throw_info(std::hypot(translation, chord) <= bound + eps,
                              "sampled rigid motion contradicts its declared travel bound");
    }

    RigidKinematics RigidMotion::Sample(real time) const
    {
        DNDS_check_throw_info(std::isfinite(time), "nonfinite rigid-frame stage time");
        if (_settings.trajectory)
        {
            auto sample = _settings.trajectory->sample(time);
            const auto &q = sample.orientation;
            const real norm = Eigen::Map<const Eigen::Vector4d>(q.data()).norm();
            DNDS_check_throw_info(std::isfinite(norm) && std::abs(norm - 1) < 1e-10 &&
                                      Point(sample.center).allFinite() && Point(sample.velocity).allFinite() &&
                                      Point(sample.angularVelocity).allFinite() &&
                                      (!sample.acceleration || Point(*sample.acceleration).allFinite()) &&
                                      (!sample.angularAcceleration || Point(*sample.angularAcceleration).allFinite()),
                                  "invalid prescribed pose or derivative");
            DNDS_check_throw_info(_dimension == 3 || (q[1] == 0 && q[2] == 0 && sample.center[2] == _settings.center[2] &&
                                                      sample.velocity[2] == 0 && sample.angularVelocity[0] == 0 && sample.angularVelocity[1] == 0),
                                  "prescribed planar motion must preserve the mesh plane");
            return sample;
        }
        const auto omega = Point(_settings.angularVelocity), velocity = Point(_settings.translationVelocity), center = Point(_settings.center);
        RigidKinematics sample;
        sample.center = Vector(center + velocity * time);
        sample.velocity = _settings.translationVelocity;
        sample.angularVelocity = _settings.angularVelocity;
        sample.acceleration = sample.angularAcceleration = Vector3{};
        const real speed = omega.norm();
        DNDS_check_throw_info(std::isfinite(speed * time), "rigid rotation angle overflow");
        if (speed != 0)
        {
            const Eigen::Quaternion<real> q(Eigen::AngleAxis<real>(speed * time, omega / speed));
            sample.orientation = {q.w(), q.x(), q.y(), q.z()};
        }
        return sample;
    }

    RigidFrame RigidMotion::At(real time) const
    {
        const auto sample = Sample(time);
        const auto &q = sample.orientation;
        RigidFrame frame;
        frame.center = _settings.center;
        frame.moving = bool(_settings.trajectory) || sample.angularVelocity != Vector3{} || sample.velocity != Vector3{};
        frame.pose.rotation = Eigen::Quaternion<real>(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
        frame.pose.translation = Point(sample.center) - frame.pose.rotation * Point(frame.center);
        frame.centerVelocity = Vector(frame.pose.rotation.transpose() * Point(sample.velocity));
        frame.angularVelocity = Vector(frame.pose.rotation.transpose() * Point(sample.angularVelocity));
        frame.pose.Validate();
        return frame;
    }
    Vector3 RigidFrame::GridVelocity(const Vector3 &point) const
    {
        if (!moving)
            return {};
        return Vector(Point(centerVelocity) + Point(angularVelocity).cross(Point(point) - Point(center)));
    }
    RigidFrameParameters RigidFrame::KernelParameters() const
    {
        RigidFrameParameters result;
        for (int j = 0; j < 3; ++j)
        {
            for (int i = 0; i < 3; ++i)
                result.rotation[i + 3 * j] = pose.rotation(i, j);
            result.translation[j] = pose.translation[j];
        }
        result.angularVelocity = angularVelocity;
        result.centerVelocity = centerVelocity;
        result.center = center;
        result.moving = moving;
        return result;
    }
    Vector3 RigidFrame::WorldVector(const Vector3 &v) const { return moving ? Vector(pose.rotation * Point(v)) : v; }
    Vector3 RigidFrame::LocalVector(const Vector3 &v) const { return moving ? Vector(pose.rotation.transpose() * Point(v)) : v; }
    Vector3 RigidFrame::WorldPoint(const Vector3 &p) const { return moving ? Vector(pose.Apply(Point(p))) : p; }
    FlowState RigidFrame::WorldState(FlowState u) const
    {
        const auto m = WorldVector({u[1], u[2], u[3]});
        for (int d = 0; d < 3; ++d)
            u[1 + d] = m[d];
        return u;
    }
    FlowState RigidFrame::LocalState(FlowState u) const
    {
        const auto m = LocalVector({u[1], u[2], u[3]});
        for (int d = 0; d < 3; ++d)
            u[1 + d] = m[d];
        return u;
    }
    FlowState RigidFrame::RotationSource(const FlowState &u) const
    {
        if (!moving)
            return {};
        const Geom::tPoint s = -Point(angularVelocity).cross(Geom::tPoint{u[1], u[2], u[3]});
        return {0, s[0], s[1], s[2], 0};
    }
    std::array<real, 25> RigidFrame::NegativeSourceJacobian() const
    {
        std::array<real, 25> matrix{};
        const auto &w = angularVelocity;
        matrix[1 + 5 * 2] = -w[2];
        matrix[1 + 5 * 3] = w[1];
        matrix[2 + 5 * 1] = w[2];
        matrix[2 + 5 * 3] = -w[0];
        matrix[3 + 5 * 1] = -w[1];
        matrix[3 + 5 * 2] = w[0];
        return matrix;
    }
}
