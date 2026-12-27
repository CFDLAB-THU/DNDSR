#include "CFV/Detail/CartesianReconstruction.hpp"

namespace DNDS::CFV::Detail
{
    void PrepareCartesianLaunchDescriptor(const FiniteVolumePlan &metrics, CartesianReconstructionData &payload,
                                          Runtime::ExecutionContext context)
    {
        const auto geometry = metrics.AcquireRead(context);
        const auto boundaries = payload.boundaryFaces.Read(context);
        std::optional<ImmersedRows::Read> immersed;
        if (payload.immersed)
            immersed.emplace(*payload.immersed, context);
        const auto radial = payload.radialParameters.Read(context);
        const auto weights = payload.radialBoundaryWeights.Read(context);
        const auto workers = payload.sorWorkers.Read(context);
        const auto positions = payload.sorPositions.Read(context);
        std::optional<CartesianSweepStorage::Read> sweep;
        if (payload.sweeps)
            sweep.emplace(payload.sweeps->AcquireRead(context));
        geometry.VisitTyped([&](const auto &metric)
                            {
            using Metric = std::decay_t<decltype(metric)>;
            if constexpr (!std::is_same_v<Metric, FiniteVolumeHostView>)
            {
                constexpr int dim = std::is_same_v<Metric, CartesianFiniteVolumeView<2>> ? 2 : 3;
                const auto bank = std::get<CartesianReconstructionBank<dim>>(payload.bank).AcquireRead(context);
                CartesianReconstructionLaunchView<dim> view;
                view.geometry = metric;
                view.bank = bank.View();
                if (sweep) view.sweep = sweep->View();
                view.boundaryFaces = Geom::ReadGeometryRows<1>(boundaries);
                view.radialParameters = Geom::ReadGeometryRows<1>(radial);
                view.radialBoundaryWeights = Geom::ReadGeometryRows<4>(weights);
                if (immersed) view.immersed = immersed->View();
                const auto ranges = Geom::ReadGeometryRows<1>(workers);
                const auto order = Geom::ReadGeometryRows<1>(positions);
                view.workers = {ranges.data, ranges.RowCount()};
                view.coreFirstPosition = {order.data, order.RowCount()};
                view.coreCount = payload.sorCoreCount;
                Runtime::Array<CartesianReconstructionLaunchView<dim>> host(Runtime::RowLayout::Dense(1, 1));
                { auto write = host.Write(); write.template View<Runtime::FixedRows<1, 1>>()(0, 0) = view; }
                payload.launchDescriptor = context.device == Runtime::Device::Host() ? host : host.To(context.device, context);
            } });
    }
}
