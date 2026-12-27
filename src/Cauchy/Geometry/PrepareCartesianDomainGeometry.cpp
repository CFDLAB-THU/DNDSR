#include "PrepareCartesianDomainGeometry.hpp"
#include "Geom/Cartesian/StaticMesh.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <cstdlib>

namespace DNDS::Cauchy
{
    namespace
    {
        template <int dim>
        PreparedDomainGeometry Prepare(const CartesianMeshSettings &settings,
                                       const std::shared_ptr<Runtime::CommunicationContext> &context,
                                       Diagnostics::SetupProgress progress, const Geom::Cartesian::SourceMotion &motion, real minimumPassiveCap)
        {
            auto source = Geom::Cartesian::BuildStaticMesh<dim>(settings, context, progress,
                                                                std::getenv("DNDS_CAUCHY_PROFILE_CARTESIAN_SETUP") != nullptr, motion, minimumPassiveCap);
            std::optional<PreparedDomainGeometry> result;
            context->LocalStage([&]
                                { result.emplace(std::move(source.space), std::move(source.solid), nullptr, nullptr, std::move(source.wall), std::move(source.passive)); });
            return std::move(*result);
        }
    }

    PreparedDomainGeometry PrepareCartesianDomainGeometry(int dimension, const CartesianMeshSettings &settings,
                                                          std::shared_ptr<Runtime::CommunicationContext> communication, Diagnostics::SetupProgress progress, const Geom::Cartesian::SourceMotion &motion, real minimumPassiveCap)
    {
        DNDS_check_throw_info(communication, "Cartesian domain ingress requires an explicit communication context");
        Geom::Setup::AgreeControl(communication, std::array<uint64_t, 1>{uint64_t(dimension)});
        DNDS_check_throw_info(dimension == 2 || dimension == 3, "invalid Cartesian dimension");
        return dimension == 2 ? Prepare<2>(settings, communication, progress, motion, minimumPassiveCap) : Prepare<3>(settings, communication, progress, motion, minimumPassiveCap);
    }
}
