#pragma once
#include "Cauchy/Motion/RigidMotion.hpp"
#include "Geom/Cartesian/SourceMotion.hpp"

namespace DNDS::Cauchy
{
    /// Bound the actual material source around the prescribed rotation
    /// center. Its extent can be larger than the physical wall radius.
    inline Geom::Cartesian::SourcePose MaterialMotion(const RigidMotionSettings &settings, int dim,
                                                      real begin, real end, real radius)
    {
        const RigidMotion provider(settings, dim);
        const auto pose = Geom::ElementsGeometry::RigidPose::FromQuaternion(
            provider.Sample(begin).orientation, provider.At(begin).pose.translation);
        const real upper = std::nextafter(radius + Geom::tPointConstMap(settings.center.data()).norm(),
                                          std::numeric_limits<real>::infinity());
        return {pose, end > begin ? provider.TravelUpper(begin, end, upper) : 0};
    }
}
