#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeSourceKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"

namespace DNDS::Cauchy
{
    void FiniteVolume::Workspace::SubmitDeviceVolumeSource(
        R::EagerEngine &engine, const R::ExecutionStream &stream,
        const EquationDofs &state, EquationDofs &result, real time, CFV::ReconstructionRegion region,
        OptionalRef<EquationDofs> lowOrder, OptionalRef<R::Array<real>> sourceDerivative)
    {
#ifdef DNDS_USE_CUDA
        state.RequireSchema(owner->equation.Schema());
        DNDS_check_throw_info(owner->metrics.Device().space == R::MemorySpace::CUDA &&
                                  engine.Owns(stream) && stream.Context().device == owner->metrics.Device() &&
                                  state.Device() == owner->metrics.Device() && state.Space().Same(owner->metrics.Space()) &&
                                  state.PhysicalFieldNumber() == 1 && std::isfinite(time),
                              "device source requires combined fields and matching stream/placement");
        struct Inputs
        {
            std::shared_ptr<const Data> owner;
            FiniteVolumeStencilStorage::ReadAccess stencil;
            VolumeSourceGeometryRead geometry;
            std::optional<WallDistanceRead> walls;
            std::optional<R::Array<real>::ReadLease> lengths;
            Inputs(std::shared_ptr<const Data> data, const CFV::CellPolynomialSampling *sampling)
                : owner(std::move(data)), stencil(owner->stencil.Read({owner->metrics.Device(), nullptr})),
                  geometry(owner->metrics, sampling, owner->settings.numerics.RHSIntegrationOrder(),
                           owner->quadrature.constitutive, {owner->metrics.Device(), nullptr})
            {
                if (owner->equation.HasRANS())
                {
                    DNDS_check_throw_info(owner->metrics.WallDistance(), "RANS source requires prepared wall distance");
                    walls.emplace(owner->metrics.WallDistance()->AcquireRead({owner->metrics.Device(), nullptr}));
                    if (!owner->metrics.IsCartesian())
                        lengths.emplace(owner->metrics.CellMaxLenScale().Read({owner->metrics.Device(), nullptr}));
                }
            }
        };
        const auto pin = std::make_shared<Inputs>(owner, sourceSampling);
        const auto rows = pin->stencil.VisitTyped([&](const auto &view)
                                                  { return view.RHSRows(region, false, owner->metrics.NumCell()); });
        const auto frame = owner->motion.At(time).KernelParameters();
        if (frame.moving)
        {
            auto &output = result.CoupledField().Owned();
            const int firstMomentum = owner->equation.IsACM() ? 0 : 1;
            if (lowOrder)
                R::SubmitArrays(engine, stream, [pin, frame, firstMomentum, rows](R::ExecutionContext context, auto means, auto output, auto low, auto metric)
                                { CUDA::AddRotationSource(context, metric, frame, means, output, low, true, rows, firstMomentum); }, R::ReadAs<R::TableRows>(state.CoupledField().Owned()), R::ReadWriteAs<R::TableRows>(output), R::ReadWriteAs<R::TableRows>(lowOrder->CoupledField().Owned()), R::ReadAs<R::FixedRows<1>>(owner->metrics.CellVolumes()));
            else
                R::SubmitArrays(engine, stream, [pin, frame, firstMomentum, rows](R::ExecutionContext context, auto means, auto output, auto metric)
                                { CUDA::AddRotationSource(context, metric, frame, means, output, output, false, rows, firstMomentum); }, R::ReadAs<R::TableRows>(state.CoupledField().Owned()), R::ReadWriteAs<R::TableRows>(output), R::ReadAs<R::FixedRows<1>>(owner->metrics.CellVolumes()));
        }
        if (!owner->quadrature.source)
            return;
        DNDS_check_throw_info(!owner->quadrature.constitutive || owner->equation.HasRANS(),
                              "device constitutive volume source requires RANS");
        if (sourceSampling)
            sourceSampling->Validate();
        DNDS_check_throw_info(preparationStatus && preparationStatus->pending, "device source requires an active preparation status segment");
        const int dimension = owner->metrics.Dimension(), components = int(state.ComponentNumber());
        const auto &empty = owner->deviceEmpty;
        const auto &gradient = owner->equation.HasRANS() && !sourceSampling ? directGradients.front().Owned() : empty;
        using Input = R::ArrayOperand<real, false, R::TableRows>;
        using Output = R::ArrayOperand<real, true, R::UniformTableRows>;
        std::vector<Output> outputs{R::ReadWriteAs<R::UniformTableRows>(result.CoupledField().Owned())};
        std::optional<size_t> lowSlot, derivativeSlot;
        if (lowOrder)
        {
            lowSlot = outputs.size();
            outputs.push_back(R::ReadWriteAs<R::UniformTableRows>(lowOrder->CoupledField().Owned()));
        }
        if (sourceDerivative)
        {
            derivativeSlot = outputs.size();
            outputs.push_back(R::WriteAs<R::UniformTableRows>(*sourceDerivative));
        }
        // The captured pin retains immutable RANS-only reads through the same
        // retirement as the geometry and walls. Force-only work has no length
        // operand; a width-zero placeholder is not a scalar metric field.
        R::SubmitArrayBatch(engine, stream, [pin, dimension, components, rows, lowSlot, derivativeSlot](R::ExecutionContext context, auto inputs, auto outputs, auto status)
                            { pin->geometry.VisitTyped([&](const auto &geometry)
                                                       {
                    CUDA::SourceRequestT<std::decay_t<decltype(geometry)>> request;
                    request.geometry = geometry;
                    request.constitutive = pin->owner->quadrature.constitutive;
                    request.forcing = pin->owner->settings.bodyForcing.KernelParameters();
                    if (pin->owner->equation.IsACM())
                        request.acm = R::MetadataArrayView(pin->owner->deviceACMPhysics, context.device);
                    else
                        request.parameters = R::MetadataArrayView(pin->owner->devicePhysics, context.device);
                    request.means = inputs[0];
                    request.coefficients = inputs[1];
                    request.cellInputs = true;
                    for (int d = 0; d < dimension; ++d)
                        request.gradients[d] = {inputs[2], dimension, d};
                    if (pin->lengths)
                        request.lengths = pin->lengths->template View<R::FixedRows<1>>();
                    if (pin->walls)
                        request.wallPoints = pin->walls->View().cells;
                    request.output = outputs[0];
                    if (lowSlot) request.lowOutput = outputs[*lowSlot];
                    if (derivativeSlot) request.preparedDerivative = outputs[*derivativeSlot];
                    request.status = status;
                    request.components = components;
                    request.dimension = dimension;
                    CUDA::AddVolumeSources(context, request, rows); }); }, std::vector<Input>{R::ReadAs<R::TableRows>(state.CoupledField().Owned()), R::ReadAs<R::TableRows>(sourceSampling ? FluxCoefficients().CoupledField().Owned() : empty), R::ReadAs<R::TableRows>(gradient)}, std::move(outputs), std::make_tuple(R::WriteAs<R::FixedRows<1>>(preparationStatus->meanOwned)));
        // The core and dependent submissions fill disjoint owned slots. The
        // intermediate direct-gradient publication writes only ghost status.
        if (region != CFV::ReconstructionRegion::Core)
            AppendPreparationStatus(engine, stream, preparationStatus->meanOwned);
#else
        DNDS_check_throw_info(false, "CUDA volume sources are not built");
#endif
    }
}
