#include "Cauchy/Implicit/ScalarPressureControl.hpp"
#include "Cauchy/Implicit/ACMPressureGauge.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    ScalarPressureControl::ScalarPressureControl(const FiniteVolume &fv)
        : geometry(fv.Metrics()), reductions(fv.Reductions()) {}
    void ScalarPressureControl::RequirePressureDomain(const R::ExecutionStream &stream)
    {
        if (!globalActiveCells)
        {
            // Immutable publication metadata, including on CUDA: no activity
            // array transfer or per-cell scan is needed for this admission.
            const auto read = geometry.AcquireRead(stream.Context());
            const index local = read.VisitTyped([&](const auto &view) -> index
                                                {
                if constexpr (std::is_same_v<std::decay_t<decltype(view)>, CFV::FiniteVolumeHostView>)
                    return geometry.NumCell();
                else
                    return view.activeFaces.owned.RowCount(); });
            globalActiveCells = reductions.Value<R::Reduction::Sum>(local);
        }
        DNDS_check_throw_info(*globalActiveCells > 0, "pressure gauge requires a nonempty global active domain");
    }

    real ScalarPressureControl::Mean(const NonlinearOperators &operators, R::EagerEngine &engine,
                                     const R::ExecutionStream &stream, const EquationDofs &state)
    {
        if (!pressureSlot)
            pressureSlot = std::make_shared<NonlinearNormSum>(2, reductions, MPIInfo(geometry.Communicator()).size, stream, stream);
        auto read = operators.SubmitLocalPressure({engine, stream}, state, pressureSlot->Partial());
        pressureSlot->Submit(engine, stream);
        pressureSlot->Publish();
        const auto sum = read();
        DNDS_check_throw_info(sum[1] > 0 && std::isfinite(sum[1]) && std::isfinite(sum[0] / sum[1]),
                              "invalid global pressure gauge integral");
        return sum[0] / sum[1];
    }
    void ScalarPressureControl::Project(const NonlinearOperators &operators, R::EagerEngine &engine,
                                        const R::ExecutionStream &stream, EquationDofs &candidate,
                                        real target, std::shared_ptr<NonlinearNormSum> queued)
    {
        DNDS_check_throw_info(std::isfinite(target), "pressure target must be finite");
        if (queued)
        {
            // The device consumer cannot inspect a global volume on the
            // host. Admit the immutable support once before the first write.
            RequirePressureDomain(stream);
            (void)operators.SubmitLocalPressure({engine, stream}, candidate, queued->Partial());
            queued->Submit(engine, stream);
            operators.SubmitPressureShift({engine, stream}, candidate, target, queued->Consume(engine, stream));
            return;
        }
        const auto offset = target - Mean(operators, engine, stream, candidate);
        NonlinearOperatorDetail::SubmitPressureOffset(engine, stream, candidate, offset, geometry);
    }
}
