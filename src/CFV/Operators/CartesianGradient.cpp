#include "DNDS/Runtime/Execution/LocalCompute.hpp"
#include "CFV/Detail/CartesianGradientKernels.hpp"
#include "CFV/Detail/CharacteristicKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        template <int dim>
        struct Read
        {
            std::shared_ptr<const CartesianGradientData> owner;
            FiniteVolumeRead geometry;
            R::Array<uint32_t>::ReadLease signatures;
            R::Array<real>::ReadLease weights;
            R::Array<LocalIndex>::ReadLease boundaries;
            R::Array<int32_t>::ReadLease policies;
            std::optional<ImmersedRows::Read> immersed;
            CartesianGradientView<dim> view;
            Read(std::shared_ptr<const CartesianGradientData> data, const FiniteVolumePlan &metrics, R::ExecutionContext context)
                : owner(std::move(data)), geometry(metrics.AcquireRead(context)),
                  signatures(owner->signatures.Read(context)), weights(owner->weights.Read(context)),
                  boundaries(owner->boundaryFaces.Read(context)), policies(owner->boundaryPolicies.Read(context))
            {
                geometry.VisitTyped([&](const auto &metric)
                                    {
                    if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, CartesianFiniteVolumeView<dim>>)
                    {
                        view.mesh = metric.mesh;
                        view.activeFaces = metric.activeFaces;
                    } });
                DNDS_check_throw_info(view.mesh.publicationIdentity == owner->publicationIdentity &&
                                          view.activeFaces.publicationIdentity == owner->activityIdentity,
                                      "Cartesian gradient geometry publication differs");
                if (owner->immersed)
                {
                    immersed.emplace(*owner->immersed, context);
                    view.immersed = immersed->View();
                }
                view.signatures = Geom::ReadGeometryRows<CartesianGradientView<dim>::KeyWidth>(signatures);
                view.weights = Geom::ReadGeometryRows<3 * CartesianGradientView<dim>::Capacity>(weights);
                view.boundaryFaces = Geom::ReadGeometryRows<3>(boundaries);
                view.boundaryPolicies = Geom::ReadGeometryRows<2>(policies);
                view.inverseAxes = owner->inverseAxes;
                view.identityAxes = owner->identityAxes;
                view.axisymmetric = owner->axisymmetric;
                view.method = owner->method;
                view.leastSquares = owner->leastSquares;
                view.relativeCutoff = owner->relativeCutoff;
            }
            void Complete(R::ExecutionContext context)
            {
                const auto done = R::Completion::Record(context);
                geometry.Complete(done);
                signatures.Complete(done);
                weights.Complete(done);
                boundaries.Complete(done);
                policies.Complete(done);
                if (immersed)
                    immersed->Complete(done);
            }
        };
        template <int dim>
        void SubmitEvaluation(std::shared_ptr<const CartesianGradientData> data, const FiniteVolumePlan &metrics,
                              const CellRegionRows &selected, R::EagerEngine &engine, const R::ExecutionStream &stream,
                              const FVField &mean, const R::Array<real> &boundary, FVField &raw, OptionalRef<FVField> limited,
                              const GradientWorkspace &work, ReconstructionRegion region)
        {
            auto read = std::make_shared<Read<dim>>(std::move(data), metrics, stream.Context());
            auto execute = [read, shape = selected.shape, barth = bool(limited)](R::ExecutionContext context,
                                                                                 auto rows, auto starts, auto owned, auto ghost, auto boundaryValues, auto output, auto bounded)
            {
                const LocalRowSelection selection{shape, rows};
                const GradientVectorRanges vectors{{starts.data, starts.RowCount()}};
                const GradientField meanView{owned, ghost};
                if (context.device == R::Device::Host())
                    OMP::ForRows(0, selection.RowCount(), [&](index row) noexcept
                                 { CartesianGradientCell(read->view, vectors, meanView, boundaryValues, output, bounded, barth, selection.RowAt(row)); });
#ifdef DNDS_USE_CUDA
                else
                    LaunchCartesianGradient(context, read->view, selection, vectors, meanView, boundaryValues, output, bounded, barth);
#endif
                read->Complete(context);
            };
            if (limited)
                R::SubmitArrays(engine, stream, execute, R::ReadAs<R::FixedRows<1>>(selected.indices), R::ReadAs<R::FixedRows<1>>(work.periodicVectorStarts),
                                R::ReadAs<R::UniformTableRows>(mean.Owned()), R::ReadAs<R::UniformTableRows>(region == ReconstructionRegion::Core ? work.empty : mean.Ghost()),
                                R::ReadAs<R::UniformTableRows>(boundary), R::ReadWriteAs<R::UniformTableRows>(raw.Owned()),
                                R::ReadWriteAs<R::UniformTableRows>(limited->Owned()));
            else
                R::SubmitArrays(engine, stream, [execute](R::ExecutionContext context, auto rows, auto starts, auto owned, auto ghost, auto values, auto output)
                                { execute(context, rows, starts, owned, ghost, values, output, GradientOutput{}); }, R::ReadAs<R::FixedRows<1>>(selected.indices), R::ReadAs<R::FixedRows<1>>(work.periodicVectorStarts), R::ReadAs<R::UniformTableRows>(mean.Owned()), R::ReadAs<R::UniformTableRows>(region == ReconstructionRegion::Core ? work.empty : mean.Ghost()), R::ReadAs<R::UniformTableRows>(boundary), R::ReadWriteAs<R::UniformTableRows>(raw.Owned()));
        }
        template <int dim>
        void SubmitConversion(std::shared_ptr<const CartesianGradientData> data, const FiniteVolumePlan &metrics,
                              const R::LocalCompute &compute, const FVField &input, FVField &output,
                              index modes, bool toCoefficients, bool ghost, index first, index count)
        {
            auto read = std::make_shared<Read<dim>>(std::move(data), metrics, compute.Context());
            auto &destination = ghost ? output.Ghost() : output.Owned();
            const auto operand = R::ReadWriteAs<R::UniformTableRows>(destination);
            compute.SubmitArrays([read, firstCell = ghost ? metrics.NumCell() : 0, modes, toCoefficients, first, count](R::ExecutionContext context, auto source, auto destination)
                                 {
                    if (context.device == R::Device::Host())
                        OMP::ForRows(0, destination.RowCount(), [&](index row) noexcept
                        { CartesianGradientConversionRow(read->view, source, destination, row, firstCell, modes, toCoefficients, first, count); });
#ifdef DNDS_USE_CUDA
                    else LaunchCartesianGradientConversion(context, read->view, source, destination, firstCell, modes, toCoefficients, first, count);
#endif
                    read->Complete(context); }, R::ReadAs<R::UniformTableRows>(ghost ? input.Ghost() : input.Owned()), operand);
        }
        template <int dim>
        void SubmitLimiter(std::shared_ptr<const CartesianGradientData> data, const FiniteVolumePlan &metrics,
                           const CellRegionRows &selected, R::EagerEngine &engine, const R::ExecutionStream &stream,
                           const FVField &input, FVField &output, GradientWorkspace &work, GradientFaceCharacteristicTransformRef transform,
                           ReconstructionRegion region, LimiterIndicatorRef indicator, real threshold, real centerWeight)
        {
            auto read = std::make_shared<Read<dim>>(std::move(data), metrics, stream.Context());
            const index first = transform ? transform->get().first : 0, count = transform ? transform->get().count : 0;
            R::SubmitArrays(engine, stream, [read, shape = selected.shape, first, count, threshold, centerWeight, activated = bool(indicator)](R::ExecutionContext context, auto rows, auto starts, auto owned, auto ghost, auto forward, auto inverse, auto activation, auto output, auto scratch, auto status)
                            {
                    const LocalRowSelection selection{shape, rows};
                    const GradientVectorRanges vectors{{starts.data, starts.RowCount()}};
                    const GradientLimiterValues values{{owned, ghost}, forward, inverse, activation, first, count, threshold, centerWeight, activated};
                    if (context.device == R::Device::Host())
                    {
                        if (activated)
                            OMP::ForSetupRows(0, activation.RowCount(), [&](index row)
                            { if (read->view.IsActive(row)) DNDS_check_throw_info(std::isfinite(activation(row, 0)), "gradient limiter indicator must be finite"); });
                        const index slots = std::min(scratch.RowCount(), selection.RowCount());
                        OMP::ForRows(0, slots, [&](index slot) noexcept
                        {
                            const auto row = scratch[slot];
                            for (index workRow = slot; workRow < selection.RowCount(); workRow += slots)
                                if (const auto cell = selection.RowAt(workRow); read->view.IsActive(cell))
                                    Math::LimitGradientCell(read->view, vectors, values, output, cell, {row.data(), row.size()});
                        });
                    }
#ifdef DNDS_USE_CUDA
                    else LaunchCartesianGradientLimiter(context, read->view, selection, vectors, values, output, scratch, status, false);
#endif
                    read->Complete(context); }, R::ReadAs<R::FixedRows<1>>(selected.indices), R::ReadAs<R::FixedRows<1>>(work.periodicVectorStarts), R::ReadAs<R::UniformTableRows>(input.Owned()), R::ReadAs<R::UniformTableRows>(region == ReconstructionRegion::Core ? work.empty : input.Ghost()), R::ReadAs<R::UniformTableRows>(count ? transform->get().forward : work.empty), R::ReadAs<R::UniformTableRows>(count ? transform->get().inverse : work.empty), R::ReadAs<R::UniformTableRows>(indicator ? indicator->get() : work.empty), R::ReadWriteAs<R::UniformTableRows>(output.Owned()), R::WriteAs<R::UniformTableRows>(work.limiterScratch), R::ReadWrite(work.deviceStatus));
        }
    }
    void SubmitCartesianGradient(std::shared_ptr<const CartesianGradientData> data, const FiniteVolumePlan &metrics,
                                 const CellRegionRows &selected, R::EagerEngine &engine, const R::ExecutionStream &stream,
                                 const FVField &mean, const R::Array<real> &boundary, FVField &raw, OptionalRef<FVField> limited,
                                 const GradientWorkspace &work, ReconstructionRegion region)
    {
        if (metrics.Dimension() == 2)
            SubmitEvaluation<2>(std::move(data), metrics, selected, engine, stream, mean, boundary, raw, limited, work, region);
        else
            SubmitEvaluation<3>(std::move(data), metrics, selected, engine, stream, mean, boundary, raw, limited, work, region);
    }
    void SubmitCartesianGradientConversion(std::shared_ptr<const CartesianGradientData> data, const FiniteVolumePlan &metrics,
                                           const R::LocalCompute &compute, const FVField &input, FVField &output,
                                           index modes, bool toCoefficients, bool ghost, index first, index count)
    {
        if (metrics.Dimension() == 2)
            SubmitConversion<2>(std::move(data), metrics, compute, input, output, modes, toCoefficients, ghost, first, count);
        else
            SubmitConversion<3>(std::move(data), metrics, compute, input, output, modes, toCoefficients, ghost, first, count);
    }
    void SubmitCartesianGradientLimiter(std::shared_ptr<const CartesianGradientData> data, const FiniteVolumePlan &metrics,
                                        const CellRegionRows &selected, R::EagerEngine &engine, const R::ExecutionStream &stream,
                                        const FVField &input, FVField &output, GradientWorkspace &work, GradientFaceCharacteristicTransformRef transform,
                                        ReconstructionRegion region, LimiterIndicatorRef indicator, real threshold, real centerWeight)
    {
        if (metrics.Dimension() == 2)
            SubmitLimiter<2>(std::move(data), metrics, selected, engine, stream, input, output, work, transform, region, indicator, threshold, centerWeight);
        else
            SubmitLimiter<3>(std::move(data), metrics, selected, engine, stream, input, output, work, transform, region, indicator, threshold, centerWeight);
    }
    void SubmitCartesianGradientValidateCharacteristics(std::shared_ptr<const CartesianGradientData> data, const FiniteVolumePlan &metrics,
                                                        R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                        const GradientFaceCharacteristicTransform &transform, GradientWorkspace &work)
    {
        auto geometry = std::make_shared<FiniteVolumeRead>(metrics.AcquireRead(stream.Context()));
        geometry->VisitTyped([&](const auto &metric)
                             {
            if constexpr (!std::is_same_v<std::decay_t<decltype(metric)>, FiniteVolumeHostView>)
                R::SubmitArrays(engine, stream,
                    [geometry
#ifdef DNDS_USE_CUDA
                     , faces = metric.activeFaces.faces, first = transform.first, count = transform.count
#endif
                    ]
                    (R::ExecutionContext context, auto policy, auto left, auto right, auto status)
                    {
#ifdef DNDS_USE_CUDA
                        LaunchValidateCharacteristics(context, {left, right, first, count}, CartesianCharacteristicFacesView<2>{faces, policy}, status);
#else
                        DNDS_check_throw_info(false, "queued CUDA characteristic validation unavailable");
#endif
                        geometry->Complete(R::Completion::Record(context));
                    }, R::ReadAs<R::FixedRows<2, 2>>(data->boundaryPolicies), R::Read(transform.forward), R::Read(transform.inverse), R::ReadWrite(work.deviceStatus)); });
    }
}
