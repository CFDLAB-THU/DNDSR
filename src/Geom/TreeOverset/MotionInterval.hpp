#pragma once

#include "Assembly.hpp"

namespace DNDS::Geom::TreeOverset
{
    struct BodyMotion
    {
        ElementsGeometry::RigidCayleyPath path;
        real referenceRadius = 0;
        /// Optional deterministic absolute trajectory. The caller certifies
        /// travel of the entire reference ball throughout the interval.
        /// The path center is the ball center at the start in world axes.
        std::function<ElementsGeometry::RigidPose(real)> absolutePose;
        real travelUpper = 0;
        uint64_t revision = 0;
    };

    /// Admitted continuous motion over one immutable reference assembly. This
    /// object never changes margins, topology, ownership or masks. Rebinding a
    /// path to another assembly is a new collective admission, even when its
    /// local row counts and numerical generation happen to be equal.
    template <int dim>
    class MotionInterval
    {
        struct State
        {
            Assembly<dim> assembly;
            std::vector<BodyMotion> bodies;
            uint64_t beginTime, endTime;
            State(Assembly<dim> source, std::vector<BodyMotion> motion, uint64_t begin, uint64_t end)
                : assembly(std::move(source)), bodies(std::move(motion)), beginTime(begin), endTime(end) {}
        };
        std::shared_ptr<const State> _state;
        explicit MotionInterval(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        static MotionInterval Admit(Assembly<dim> assembly, std::vector<BodyMotion> bodies,
                                    uint64_t beginTime, uint64_t endTime)
        {
            const auto context = assembly.Overlay().Tree().Context();
            Setup::AgreeControl(context, std::array<uint64_t, 4>{beginTime, endTime, bodies.size(), assembly.Overlay().Revision()});
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(beginTime < endTime, "motion interval time identities must increase");
                DNDS_check_throw_info(bodies.size() == assembly.Margins().displacement.size(), "motion/body contract count mismatch");
                for (size_t body = 0; body < bodies.size(); ++body)
                {
                    const auto &motion = bodies[body];
                    motion.path.Validate();
                    DNDS_check_throw_info(motion.path.dimension == dim, "motion/mesh dimension mismatch");
                    if (motion.absolutePose)
                    {
                        DNDS_check_throw_info(motion.absolutePose(0).CanonicalEncoding() == assembly.Overlay().Poses()[body].CanonicalEncoding(),
                                              "absolute trajectory does not begin at the current pose");
                        DNDS_check_throw_info(motion.revision && motion.referenceRadius > 0 && std::isfinite(motion.referenceRadius),
                                              "invalid prescribed motion revision or radius");
                    }
                    const real bound = motion.absolutePose ? motion.travelUpper : motion.path.DisplacementUpper(motion.referenceRadius);
                    DNDS_check_throw_info(std::isfinite(bound) && bound >= 0 && bound <= assembly.Margins().displacement[body],
                                          "continuous rigid motion exceeds the predefined displacement budget");
                }
                const auto &overlay = assembly.Overlay();
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                {
                    const auto &cell = overlay.Owned()[row];
                    const auto &motion = bodies.at(cell.body);
                    // A protruding box can still enclose an admissible cell.
                    if (overlay.OwnedBounds()[row].CertifiedInsideBall(motion.path.center, motion.referenceRadius))
                        continue;
                    const auto coordinates = cell.Geometry().Coordinates();
                    for (index node = 0; node < coordinates.cols(); ++node)
                        DNDS_check_throw_info(overlay.Poses()[cell.body].PointInBall(
                                                  coordinates.col(node), motion.path.center, motion.referenceRadius),
                                              "represented FG/solid support exceeds the admitted reference ball");
                } });
            for (const auto &body : bodies)
            {
                std::array<uint64_t, 16> fields;
                fields[13] = bool(body.absolutePose);
                fields[14] = body.revision;
                fields[15] = RealBits(body.travelUpper);
                fields[0] = RealBits(body.referenceRadius);
                for (int axis = 0; axis < 3; ++axis)
                {
                    fields[size_t(1 + axis)] = RealBits(body.path.center[axis]);
                    fields[size_t(4 + axis)] = RealBits(body.path.q0[axis]);
                    fields[size_t(7 + axis)] = RealBits(body.path.q1[axis]);
                    fields[size_t(10 + axis)] = RealBits(body.path.translation[axis]);
                }
                Setup::AgreeControl(context, fields);
            }
            std::shared_ptr<const State> state;
            context->LocalStage([&]
                                { state = std::make_shared<const State>(std::move(assembly), std::move(bodies), beginTime, endTime); });
            return MotionInterval(std::move(state));
        }

        const Assembly<dim> &ReferenceAssembly() const { return _state->assembly; }
        const std::vector<BodyMotion> &Bodies() const { return _state->bodies; }
        uint64_t BeginTimeId() const { return _state->beginTime; }
        uint64_t EndTimeId() const { return _state->endTime; }
        std::shared_ptr<const void> Publication() const { return _state; }
        void ValidateFor(const Assembly<dim> &assembly) const
        {
            DNDS_check_throw_info(assembly.Publication() == _state->assembly.Publication(), "motion belongs to another assembly publication");
        }
        /// Cache these once per time location and reuse across all local
        /// queries. At lambda=1 they can seed the next stationary assembly.
        std::vector<ElementsGeometry::RigidPose> Poses(real lambda) const
        {
            std::vector<ElementsGeometry::RigidPose> result;
            result.reserve(_state->bodies.size());
            DNDS_check_throw_info(std::isfinite(lambda) && lambda >= 0 && lambda <= 1, "motion time is outside the admitted interval");
            for (size_t body = 0; body < _state->bodies.size(); ++body)
            {
                const auto &motion = _state->bodies[body];
                result.push_back(motion.absolutePose ? motion.absolutePose(lambda) : _state->assembly.Overlay().Poses()[body].Then(ElementsGeometry::RigidPose::At(motion.path, lambda)));
                DNDS_check_throw_info(dim == 3 || result.back().PreservesXY(), "trajectory leaves the mesh plane");
            }
            return result;
        }
        ElementsGeometry::QueryBox CellBounds(size_t ownedRow, real lambda) const
        {
            const auto &cell = _state->assembly.Overlay().Owned().at(ownedRow);
            return ElementsGeometry::PosedGeometryView(cell.Geometry(), Poses(lambda)[cell.body]).Bounds();
        }
        ElementsGeometry::PointCellResult PointCell(size_t ownedRow, const tPoint &worldPoint, real lambda) const
        {
            const auto &cell = _state->assembly.Overlay().Owned().at(ownedRow);
            const auto pose = Poses(lambda)[cell.body];
            const auto &settings = _state->assembly.Overlay().GeometrySettings();
            const auto geometry = ElementsGeometry::PreparedP1Point::Prepare(cell.Geometry(), settings);
            return geometry.PointCell(pose.Inverse(ElementsGeometry::GeometryPoint::FromCoordinates(worldPoint)));
        }
    };
}
