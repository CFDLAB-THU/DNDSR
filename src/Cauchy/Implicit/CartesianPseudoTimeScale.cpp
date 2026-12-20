#include "Cauchy/Implicit/CartesianPseudoTimeScale.hpp"
#include "Cauchy/Implicit/CartesianPseudoTimeScaleKernels.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Setup/RecordBatch.hpp"

namespace DNDS::Cauchy
{
    Runtime::Array<real> BuildCartesianPseudoTimeScale(
        const CFV::FiniteVolumePlan &geometry, Runtime::ExecutionContext context)
    {
        namespace R = Runtime;
        using Operation = Detail::PseudoTimeScaleOperation;
        geometry.Validate();
        DNDS_check_throw_info(geometry.IsCartesian() && geometry.Device() == context.device,
                              "Cartesian pseudo-time scale requires matching geometry and placement");
        const int passes = geometry.CellSmoothScaleIterations();
        DNDS_check_throw_info(passes >= 0, "negative pseudo-time smoothing passes");
        Geom::Setup::AgreeControl(geometry.Communication(), std::array<uint64_t, 1>{uint64_t(passes)});
        R::Array<real> factors(R::RowLayout::Dense(passes ? geometry.NumCell() : 0, 1), context.device);
        factors.SetName("nonlinear/Cartesian/pseudoTimeScale", DNDS_ALLOCATION_SITE());
        if (!passes)
            return factors;
        auto first = geometry.BuildField(1), second = geometry.BuildField(1);
        const auto firstHalo = geometry.BindHalo(first), secondHalo = geometry.BindHalo(second);
        const auto retained = geometry.AcquireRead(context);
        const auto run = [&](Operation operation, const CFV::FVField *input, R::Array<real> &output)
        {
            std::optional<R::Array<real>::ReadLease> owned, ghost;
            if (input)
            {
                owned.emplace(input->Owned().Read(context));
                ghost.emplace(input->Ghost().Read(context));
            }
            auto write = output.Write(context);
            retained.VisitTyped([&](const auto &metric)
                                {
                using View = std::decay_t<decltype(metric)>;
                if constexpr (!std::is_same_v<View, CFV::FiniteVolumeHostView>)
                {
                    constexpr int dim = std::is_same_v<View, CFV::CartesianFiniteVolumeView<2>> ? 2 : 3;
                    Detail::CartesianPseudoTimeScaleView<dim> request;
                    request.geometry = metric;
                    request.output = write.View();
                    request.operation = operation;
                    if (input) request.input = {owned->View(), ghost->View()};
                    if (context.device == R::Device::Host())
                        OMP::ForSetupRows(0, geometry.NumCell(), [&](index cell) { request.Run(cell); });
                    else
                    {
#ifdef DNDS_USE_CUDA
                        Detail::LaunchCartesianPseudoTimeScale(context, request);
#else
                        DNDS_check_throw_info(false, "CUDA pseudo-time smoothing is unavailable in this build");
#endif
                    }
                } });
            const auto complete = R::Completion::Record(context);
            if (owned)
                owned->Complete(complete);
            if (ghost)
                ghost->Complete(complete);
            write.Complete(complete);
            complete.Wait();
        };
        run(Operation::Initialize, nullptr, first.Owned());
        for (int pass = 0; pass < passes; ++pass)
        {
            auto &input = pass % 2 ? second : first;
            auto &output = pass % 2 ? first : second;
            (pass % 2 ? secondHalo : firstHalo).Begin(context).Wait();
            run(Operation::Filter, &input, output.Owned());
        }
        run(Operation::Normalize, passes % 2 ? &second : &first, factors);
        return factors;
    }
}
