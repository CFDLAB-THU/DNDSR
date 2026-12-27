#include "CFV/Detail/CartesianReconstruction.hpp"
#include "CFV/Detail/CartesianLinearKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Core/NumericalStatus.hpp"

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        void Field(const std::shared_ptr<const ReconstructionData> &data, const FVField &field, index width)
        {
            data->metrics.ValidateField(field, width);
            DNDS_check_throw_info(field.Device() == data->metrics.Device() && !field.Owned().Layout().IsVariable() &&
                                      !field.Ghost().Layout().IsVariable(),
                                  "Cartesian linear field placement or layout mismatch");
        }
        void Disjoint(const R::Array<real> &output, const R::Array<real> &input)
        {
            // Empty arrays have no overlapping byte range but still identify
            // the same operand and acquire a write version on submission.
            DNDS_check_throw_info(output.Identity() != input.Identity() &&
                                      !Algebra::Detail::Overlaps(output.Storage(), input.Storage()),
                                  "Cartesian linear output aliases an input");
        }
        template <int dim>
        struct Read
        {
            std::shared_ptr<const ReconstructionData> owner;
            FiniteVolumeRead geometry;
            typename CartesianReconstructionBank<dim>::Read bank;
            R::Array<CartesianRadialReconstructionParameters>::ReadLease radialParameters;
            R::Array<real>::ReadLease radialBoundaryWeights;
            typename R::Array<CartesianReconstructionLaunchView<dim>>::ReadLease launchDescriptor;
            std::optional<R::Array<LocalIndex>::ReadLease> boundaryFaces;
            CartesianLinearView<dim> view;
            Read(std::shared_ptr<const ReconstructionData> data, R::ExecutionContext context, bool rhs)
                : owner(std::move(data)), geometry(owner->metrics.AcquireRead(context)),
                  bank(std::get<CartesianReconstructionBank<dim>>(owner->Cartesian()->bank).AcquireRead(context)),
                  radialParameters(owner->Cartesian()->radialParameters.Read(context)),
                  radialBoundaryWeights(owner->Cartesian()->radialBoundaryWeights.Read(context)),
                  launchDescriptor(std::get<R::Array<CartesianReconstructionLaunchView<dim>>>(owner->Cartesian()->launchDescriptor).Read(context))
            {
                geometry.VisitTyped([&](const auto &metric)
                                    { if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, CartesianFiniteVolumeView<dim>>) view.geometry = metric; });
                std::get<CartesianReconstructionBank<dim>>(owner->Cartesian()->bank).ValidateFor(CartesianNumericalTopologyView<dim>{view.geometry.mesh, view.geometry.activeFaces});
                view.bank = bank.View();
                view.launchDescriptor = Geom::ReadGeometryRows<1>(launchDescriptor);
                view.radialParameters = Geom::ReadGeometryRows<1>(radialParameters);
                view.radialBoundaryWeights = Geom::ReadGeometryRows<4>(radialBoundaryWeights);
                view.nq = owner->Cartesian()->nq;
                if (rhs)
                {
                    boundaryFaces.emplace(owner->Cartesian()->boundaryFaces.Read(context));
                    view.boundaryFaces = Geom::ReadGeometryRows<1>(*boundaryFaces);
                }
            }
            void Complete(R::ExecutionContext context)
            {
                const auto done = R::Completion::Record(context);
                geometry.Complete(done);
                bank.Complete(done);
                radialParameters.Complete(done);
                radialBoundaryWeights.Complete(done);
                launchDescriptor.Complete(done);
                if (boundaryFaces)
                    boundaryFaces->Complete(done);
            }
        };
        template <CartesianLinearOperation operation, int dim>
        void Submit(const std::shared_ptr<const ReconstructionData> &data, R::EagerEngine &engine, const R::ExecutionStream &stream,
                    const FVField &input, FVField &output, OptionalRef<const FVField> rhs, OptionalRef<const ReconstructionBoundaryValues> boundary,
                    R::Array<int> &status, index components)
        {
            auto retained = std::make_shared<Read<dim>>(data, stream.Context(), operation == CartesianLinearOperation::RightHandSide);
            auto view = retained->view;
            view.components = components;
            using Operand = R::ArrayOperand<real, false>;
            std::vector<Operand> reads{R::Read(input.Owned())};
            const auto add = [&](const R::Array<real> &array)
            { const index slot = reads.size(); reads.push_back(R::Read(array)); return slot; };
            index ghostSlot = -1, rhsSlot = -1, boundarySlot = -1;
            if constexpr (operation != CartesianLinearOperation::Inverse)
                ghostSlot = add(input.Ghost());
            if constexpr (operation == CartesianLinearOperation::Residual)
                rhsSlot = add(rhs->Owned());
            if constexpr (operation == CartesianLinearOperation::RightHandSide)
                boundarySlot = add(boundary->values);
            std::vector<R::ArrayOperand<real, true>> writes{R::Write(output.Owned())};
            R::SubmitArrayBatch(engine, stream, [retained, view, ghostSlot, rhsSlot, boundarySlot](R::ExecutionContext context, auto inputs, auto outputs, auto result) mutable
                                {
                    view.input = {inputs[0], ghostSlot < 0 ? R::ArrayView<const real>{} : inputs[ghostSlot]};
                    if (rhsSlot >= 0) view.rhs = inputs[rhsSlot];
                    if (boundarySlot >= 0) view.boundary = inputs[boundarySlot];
                    view.output = outputs[0];
                    if (context.device == R::Device::Host())
                    {
                        const auto success = OMP::ForRowsStatus(0, view.geometry.mesh.ownedCells, [&](index cell) -> NumericalStatus
                        { return view.template Evaluate<operation>(cell) ? NumericalStatus{} : NumericalStatus{NumericalError::InvalidInput, 0, cell}; });
                        result(0, 0) = success ? 0 : 1;
                    }
                    else LaunchCartesianLinear(context, view, operation, result);
                    retained->Complete(context); }, std::move(reads), std::move(writes), std::make_tuple(R::Write(status)));
        }
        template <int dim>
        void Dispatch(const std::shared_ptr<const ReconstructionData> &data, CartesianLinearOperation operation,
                      R::EagerEngine &engine, const R::ExecutionStream &stream, const FVField &input, FVField &output,
                      OptionalRef<const FVField> rhs, OptionalRef<const ReconstructionBoundaryValues> boundary, R::Array<int> &status, index components)
        {
            switch (operation)
            {
            case CartesianLinearOperation::Apply:
                Submit<CartesianLinearOperation::Apply, dim>(data, engine, stream, input, output, rhs, boundary, status, components);
                break;
            case CartesianLinearOperation::RightHandSide:
                Submit<CartesianLinearOperation::RightHandSide, dim>(data, engine, stream, input, output, rhs, boundary, status, components);
                break;
            case CartesianLinearOperation::Residual:
                Submit<CartesianLinearOperation::Residual, dim>(data, engine, stream, input, output, rhs, boundary, status, components);
                break;
            case CartesianLinearOperation::Inverse:
                Submit<CartesianLinearOperation::Inverse, dim>(data, engine, stream, input, output, rhs, boundary, status, components);
                break;
            }
        }
    }
    void CartesianLinear(const std::shared_ptr<const ReconstructionData> &data, CartesianLinearOperation operation,
                         const FVField &input, FVField &output, OptionalRef<const FVField> rhs,
                         OptionalRef<const ReconstructionBoundaryValues> boundary, const std::vector<index> &vectors)
    {
        data->metrics.Validate();
        DNDS_check_throw_info(operation == CartesianLinearOperation::Apply || operation == CartesianLinearOperation::RightHandSide ||
                                  operation == CartesianLinearOperation::Residual || operation == CartesianLinearOperation::Inverse,
                              "unknown Cartesian linear operation");
        const bool forcing = operation == CartesianLinearOperation::RightHandSide;
        DNDS_check_throw_info(input.Width() > 0 && (forcing || input.Width() % data->n == 0), "Cartesian linear field width is not a mode multiple");
        const index components = forcing ? input.Width() : input.Width() / data->n;
        DNDS_check_throw_info(components <= INT_MAX / data->n, "Cartesian linear component count exceeds supported field width");
        ValidateVectorBlocks(components, vectors); // No frame rotation for this nonperiodic profile.
        Field(data, input, forcing ? components : components * data->n);
        Field(data, output, components * data->n);
        Disjoint(output.Owned(), input.Owned());
        // Distinct coefficient storage is the public contract, even when the
        // selected operation needs no ghost read reservation.
        Disjoint(output.Owned(), input.Ghost());
        if (operation == CartesianLinearOperation::Residual)
        {
            DNDS_check_throw_info(rhs, "Cartesian residual requires an owned RHS");
            Field(data, *rhs, components * data->n);
            Disjoint(output.Owned(), rhs->Owned());
        }
        if (forcing)
        {
            DNDS_check_throw_info(boundary && boundary->plan == data->identity && boundary->values.GetDevice() == data->metrics.Device() &&
                                      !boundary->values.Layout().IsVariable() && boundary->values.RowCount() == data->Cartesian()->boundaryFaces.RowCount() * data->Cartesian()->nq &&
                                      boundary->values.Layout().Width() == components,
                                  "Cartesian linear boundary shape, placement or plan mismatch");
            Disjoint(output.Owned(), boundary->values);
        }
        const auto device = data->metrics.Device();
        R::Array<int> status(R::RowLayout::Dense(1, 1), device);
        R::EagerEngine engine;
        const auto stream = device == R::Device::Host() ? engine.CreateCPUStream()
                                                        : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
        if (data->metrics.Dimension() == 2)
            Dispatch<2>(data, operation, engine, stream, input, output, rhs, boundary, status, components);
        else
            Dispatch<3>(data, operation, engine, stream, input, output, rhs, boundary, status, components);
        engine.Synchronize();
        const auto inspected = status.To(R::Device::Host(), {device, nullptr});
        const auto read = inspected.Read();
        DNDS_check_throw_info(read.View()(0, 0) == 0, "Cartesian linear operation produced a nonfinite result; discard its output");
    }
    HardEigen::SVDInverseDiagnostics CartesianInverseDiagnostics(const std::shared_ptr<const ReconstructionData> &data, index cell)
    {
        const auto source = data->metrics.Device() == R::Device::Host() ? data : data->Cartesian()->hostSource;
        DNDS_check_throw_info(source && source->capabilities.inverseDiagnostics,
                              "Cartesian per-cell inverse diagnostics require retained host payloads");
        DNDS_check_throw_info(cell >= 0 && cell < source->metrics.NumCell(), "inverse diagnostic cell is not owned");
        auto geometry = source->metrics.AcquireRead();
        HardEigen::SVDInverseDiagnostics result;
        geometry.VisitTyped([&](const auto &metric)
                            {
            using View = std::decay_t<decltype(metric)>;
            if constexpr (!std::is_same_v<View, FiniteVolumeHostView>)
            {
                constexpr int dim = std::is_same_v<View, CartesianFiniteVolumeView<2>> ? 2 : 3;
                const auto read = std::get<CartesianReconstructionBank<dim>>(source->Cartesian()->bank).AcquireRead();
                const auto &bank = read.View();
                DNDS_check_throw_info(metric.IsActive(cell), "inverse diagnostic cell is a hole");
                if (metric.axisymmetric)
                {
                    const auto recipe = source->Cartesian()->radialParameters.Read();
                    const auto palette = source->Cartesian()->radialBoundaryWeights.Read();
                    CartesianRadialReconstructionRow<dim> row;
                    DNDS_check_throw_info(row.PrepareCell(metric, bank, recipe.View()(0, 0), Geom::ReadGeometryRows<4>(palette), cell, true),
                        "radial Cartesian inverse diagnostics did not converge");
                    const auto &diagnostics = row.diagnostics;
                    result = {diagnostics.modes, diagnostics.rank, diagnostics.relativeCutoff,
                        diagnostics.rawCondition, diagnostics.retainedCondition};
                }
                else result = bank.Diagnostics(bank.Select(metric.NumericalTopology(), cell));
            } });
        return result;
    }
#ifndef DNDS_USE_CUDA
    void LaunchCartesianLinear(R::ExecutionContext, CartesianLinearView<2>, CartesianLinearOperation, R::ArrayView<int>)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA linear operation unavailable");
    }
    void LaunchCartesianLinear(R::ExecutionContext, CartesianLinearView<3>, CartesianLinearOperation, R::ArrayView<int>)
    {
        DNDS_check_throw_info(false, "Cartesian CUDA linear operation unavailable");
    }
#endif
}
