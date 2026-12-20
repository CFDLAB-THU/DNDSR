#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"

namespace DNDS::CFV
{
    FiniteVolumePlan FiniteVolumePlan::Redistribute(DerivedDataTransfer &transfer, DerivedDataPolicy policy) const
    {
        Validate();
        DNDS_check_throw_info(policy != DerivedDataPolicy::Unknown && IsCartesian() == transfer.IsCartesian(),
                              "FV redistribution geometry kind or policy differs");
        if (IsCartesian())
            return transfer.VisitCartesian([&](const auto &geometry) -> FiniteVolumePlan
                                           {
                constexpr int dim = std::decay_t<decltype(geometry)>::dimension;
                const auto *source = std::get_if<Detail::CartesianFiniteVolumeData<dim>>(&_data->payload);
                transfer.Cells().Context()->LocalStage([&]
                {
                    DNDS_check_throw_info(source && source->space.Cells().SameOrder(geometry.sourceSpace.Cells()) &&
                        source->space.Mesh().Publication() == geometry.sourceSpace.Mesh().Publication() &&
                        source->solid.Publication() == geometry.sourceSolid.Publication(),
                        "Cartesian FV redistribution source geometry or activity differs");
                });
                transfer.Record("CFV/Cartesian/metrics", 0, false, "arithmetic geometry with destination topology and shared rules");
                return ConstructMetrics(geometry.destinationSpace, geometry.destinationSolid, _data->options); });
        DNDS_check_throw_info(transfer.Mesh().SourceMesh() == _data->Unstructured().mesh,
                              "FV migration source differs");
        return ConstructMetricsImpl(transfer.Mesh().DestinationMesh(), _data->options,
                                    policy == DerivedDataPolicy::Rebuild ? nullptr : this, &transfer);
    }
}
