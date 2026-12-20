#include "Cauchy/Implicit/ACMPressureGauge.hpp"
#include "Cauchy/State/EquationArrayOperands.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Cauchy/Discretization/CellKernelViews.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Implicit/CUDA/NonlinearKernels.hpp"
#endif

namespace DNDS::Cauchy::NonlinearOperatorDetail
{
    namespace
    {
        void SubmitOffset(Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream,
                          EquationDofs &state, real offset, std::shared_ptr<CFV::FiniteVolumeRead> geometry)
        {
            namespace R = Runtime;
            state.Validate();
            DNDS_check_throw_info(state.Schema().AccumulationKind() == PhysicalAccumulationKind::ConstantDensityVelocityPressure &&
                                      std::isfinite(offset) && engine.Owns(stream) && stream.Context().device == state.Device(),
                                  "pressure offset requires an ACM state, finite offset and matching execution lane");
            const auto flow = state.LocateBlock("flow");
            auto &rows = state.PhysicalField(flow.physicalField).Owned();
            if (state.Device() != R::Device::Host())
            {
#ifdef DNDS_USE_CUDA
                DNDS_check_throw_info(state.Device().space == R::MemorySpace::CUDA && state.CoupledField().Owned().Layout().Kind() == R::RowLayoutKind::Table,
                                      "CUDA pressure offset requires a combined AoS ACM state");
#else
                DNDS_check_throw_info(false, "device pressure offset requires CUDA");
#endif
            }
            if (!offset || !rows.RowCount())
                return;
            R::SubmitArrays(engine, stream, [column = flow.firstComponent + 3, offset, geometry = std::move(geometry)](R::ExecutionContext ctx, auto field)
                            {
                            const auto apply = [&](auto cells)
                            {
                                if (ctx.device == R::Device::Host())
                                    OMP::ForRows(0, field.RowCount(), [&](index i)
                                                 { if (cells.IsActive(i)) field(i, column) += offset; });
#ifdef DNDS_USE_CUDA
                                else
                                    CUDA::ShiftPressure(ctx, cells, EquationArrayOperands::Table(field), offset);
#endif
                            };
                            if (geometry) geometry->VisitCells(apply);
                            else apply(CellKernelDetail::SelectedRows{{}, field.RowCount()}); }, R::ReadWriteAs<R::UniformTableRows>(rows));
        }
    }
    void SubmitPressureOffset(Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream,
                              EquationDofs &state, real offset)
    {
        SubmitOffset(engine, stream, state, offset, {});
    }
    void SubmitPressureOffset(Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream,
                              EquationDofs &state, real offset, const CFV::FiniteVolumePlan &metrics)
    {
        DNDS_check_throw_info(state.Space().Same(metrics.Space()) && state.Device() == metrics.Device(),
                              "pressure-offset numerical domain differs");
        auto geometry = std::make_shared<CFV::FiniteVolumeRead>(metrics.AcquireRead(stream.Context()));
        SubmitOffset(engine, stream, state, offset, std::move(geometry));
    }
}
