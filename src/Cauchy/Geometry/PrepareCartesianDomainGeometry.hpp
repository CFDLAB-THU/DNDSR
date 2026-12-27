#pragma once

#include "PreparedDomainGeometry.hpp"
#include "Cauchy/Config/CartesianMeshSettings.hpp"
#include "DNDS/Diagnostics/SetupProgress.hpp"

namespace DNDS::Cauchy
{
    /// Matching CPU setup collective. Analytical sizing and solid geometry
    /// are distinct inputs. Bare-BC selections are closed represented bodies;
    /// contact/error-band leaves remain active and only certified whole-solid
    /// leaves become holes. Returned ownership does not imply that every
    /// solver, output or time-integration profile is already implemented.
    PreparedDomainGeometry PrepareCartesianDomainGeometry(
        int dimension, const CartesianMeshSettings &settings,
        std::shared_ptr<Runtime::CommunicationContext> communication,
        Diagnostics::SetupProgress progress = {}, const Geom::Cartesian::SourceMotion &motion = {}, real minimumPassiveCap = 0);
}
