#include "Cauchy/Motion/RigidMotion.hpp"
#include "DNDS/Config/ExprtkWrapper.hpp"

#include <mutex>

namespace DNDS::Cauchy
{
    namespace
    {
        // ExprTk binds references to mutable scalars. Bind once and reset all
        // of them before every sample, including rejected and repeated stages.
        class RigidProgram
        {
            ExprtkWrapperEvaluator _evaluator;
            std::mutex _mutex;
            Vector3 _center;
            real _linear, _angular;

            static constexpr const char *names[] = {
                "t", "x0", "y0", "z0", "x", "y", "z", "qw", "qx", "qy", "qz",
                "vx", "vy", "vz", "wx", "wy", "wz", "ax", "ay", "az", "alphax", "alphay", "alphaz"};

        public:
            RigidProgram(const Vector3 &center, const RigidExpressionSettings &law)
                : _center(center), _linear(law.maxTranslationSpeed), _angular(law.maxAngularSpeed)
            {
                for (auto name : names)
                    _evaluator.AddScalar(name);
                std::string text;
                for (const auto &line : law.exprs)
                    text += line + "\n";
                _evaluator.Compile(text);
            }

            RigidKinematics Sample(real t)
            {
                std::lock_guard<std::mutex> lock(_mutex);
                auto var = [&](const char *name) -> real &
                { return _evaluator.Var(name); };
                for (auto name : names)
                    var(name) = 0;
                var("t") = t;
                var("x") = var("x0") = _center[0];
                var("y") = var("y0") = _center[1];
                var("z") = var("z0") = _center[2];
                var("qw") = 1;
                DNDS_check_throw_info(_evaluator.Evaluate() == 0, "rigid ExprTk program must return zero");
                RigidKinematics k;
                k.center = {var("x"), var("y"), var("z")};
                k.orientation = {var("qw"), var("qx"), var("qy"), var("qz")};
                k.velocity = {var("vx"), var("vy"), var("vz")};
                k.angularVelocity = {var("wx"), var("wy"), var("wz")};
                k.acceleration = Vector3{var("ax"), var("ay"), var("az")};
                k.angularAcceleration = Vector3{var("alphax"), var("alphay"), var("alphaz")};
                const auto within = [](const Vector3 &v, real bound)
                {
                    return std::hypot(v[0], v[1], v[2]) <= bound * (1 + 64 * std::numeric_limits<real>::epsilon());
                };
                DNDS_check_throw_info(within(k.velocity, _linear) && within(k.angularVelocity, _angular),
                                      "sampled rigid velocity exceeds its declared speed bound");
                return k;
            }
        };
    }

    void RigidMotionSettings::BindExpression(int dimension)
    {
        const auto linear = exprtk.maxTranslationSpeed;
        const auto angular = exprtk.maxAngularSpeed;
        if (exprtk.exprs.empty())
        {
            DNDS_check_throw_info(linear == 0 && angular == 0, "motion speed bounds require an ExprTk program");
            return;
        }
        DNDS_check_throw_info(!trajectory && std::isfinite(linear) && linear >= 0 && std::isfinite(angular) && angular >= 0,
                              "ambiguous motion provider or invalid speed bounds");
        auto program = std::make_shared<RigidProgram>(center, exprtk);
        auto provider = std::make_shared<PrescribedTrajectory>();
        // Stable across ranks and restarts. The checkpoint also retains the
        // complete expression text, reference center and speed bounds.
        const auto identity = nlohmann::ordered_json{{"format", 1}, {"center", center}, {"exprtk", exprtk}}.dump();
        uint64_t hash = 14695981039346656037ULL;
        for (unsigned char byte : identity)
            hash = (hash ^ byte) * 1099511628211ULL;
        provider->revision = hash ? hash : 1;
        provider->sample = [program](real t)
        { return program->Sample(t); };
        provider->travelUpper = [linear, angular](real a, real b, real r)
        { return (b - a) * (linear + r * angular); };
        trajectory = std::move(provider);
        (void)RigidMotion(*this, dimension).Sample(0);
    }
}
