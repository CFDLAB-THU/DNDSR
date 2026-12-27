#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/CartesianMetricPreparation.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"

namespace DNDS::CFV
{
    FiniteVolumeMetricOptions Detail::CartesianMetricPreparation::RecutOptions(const FiniteVolumePlan &plan,
                                                                               DerivedDataTransfer &transfer)
    {
        plan.Validate();
        DNDS_check_throw_info(plan.IsCartesian() && transfer.IsCartesian(), "Cartesian redistribution requires a tree");
        return transfer.VisitCartesian([&](const auto &geometry)
                                       {
            constexpr int dim = std::decay_t<decltype(geometry)>::dimension;
            const auto *source = std::get_if<Detail::CartesianFiniteVolumeData<dim>>(&plan._data->payload);
            DNDS_check_throw_info(source, "Cartesian FV redistribution source dimension differs");
            const auto &leaves = source->projected.LeafSpace();
            DNDS_check_throw_info(leaves.Cells().SameOrder(geometry.sourceSpace.Cells()) &&
                                      leaves.Mesh().Publication() == geometry.sourceSpace.Mesh().Publication() &&
                                      source->solid.Publication() == geometry.sourceSolid.Publication() &&
                                      geometry.sourceNumbering && plan.Cells().NumOwned() == geometry.sourceNumbering->Cells().NumOwned(),
                                  "Cartesian FV redistribution source geometry or activity differs");
            auto options = plan._data->options;
            DNDS_check_throw_info(options.cartesianNumbering && geometry.destinationNumbering &&
                                      options.cartesianNumbering->Leaves().SameOrder(geometry.sourceNumbering->Leaves()),
                                  "Cartesian FV redistribution source numbering differs");
            for (index leaf = 0; leaf < geometry.sourceNumbering->Leaves().NumLocal(); ++leaf)
                DNDS_check_throw_info(options.cartesianNumbering->LeafToCell(leaf) == geometry.sourceNumbering->LeafToCell(leaf),
                                      "Cartesian FV redistribution source support differs");
            transfer.Record("CFV/Cartesian/metrics", 0, false, "arithmetic geometry with destination topology and shared rules");
            options.cartesianNumbering = geometry.destinationNumbering;
            return options; });
    }

    FiniteVolumePlan FiniteVolumePlan::Redistribute(DerivedDataTransfer &transfer, DerivedDataPolicy policy) const
    {
        Validate();
        DNDS_check_throw_info(policy != DerivedDataPolicy::Unknown && IsCartesian() == transfer.IsCartesian(),
                              "FV redistribution geometry kind or policy differs");
        if (IsCartesian())
            return transfer.VisitCartesian([&](const auto &geometry) -> FiniteVolumePlan
                                           {
                FiniteVolumeMetricOptions options;
                transfer.Cells().Context()->LocalStage([&]
                                                       { options = Detail::CartesianMetricPreparation::RecutOptions(*this, transfer); });
                return ConstructMetrics(geometry.destinationSpace, geometry.destinationSolid, std::move(options)); });
        DNDS_check_throw_info(transfer.Mesh().SourceMesh() == _data->Unstructured().mesh,
                              "FV migration source differs");
        return ConstructMetricsImpl(transfer.Mesh().DestinationMesh(), _data->options,
                                    policy == DerivedDataPolicy::Rebuild ? OptionalRef<const FiniteVolumePlan>{} : std::cref(*this), std::ref(transfer));
    }
}
