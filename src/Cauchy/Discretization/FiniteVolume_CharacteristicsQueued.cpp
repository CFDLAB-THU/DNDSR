#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeReconstructionKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeCharacteristicKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeGradientKernels.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"

namespace DNDS::Cauchy
{
    struct FiniteVolume::Workspace::CharacteristicDeviceStorage
    {
        R::Array<NumericalStatus> status, partial, result, empty;
        R::Array<int> flags;
        R::Array<index> countPartial, count;
    };

    void FiniteVolume::Workspace::BuildCharacteristicStorage()
    {
        characteristicEmpty = R::Array<real>(R::RowLayout::Dense(0, 1), owner->metrics.Device());
        characteristicFlagsEmpty = R::Array<int>(R::RowLayout::Dense(0, 1), owner->metrics.Device());
        characteristicStatusEmpty = R::Array<NumericalStatus>(R::RowLayout::Dense(0, 1), owner->metrics.Device());
#ifdef DNDS_USE_CUDA
        if (inlineGradientCharacteristics)
        {
            const auto device = owner->metrics.Device();
            const index core = owner->settings.execution.overlap ? index(owner->partition.Core().size()) : 0;
            const index rows = CUDA::GradientPositivitySummaryRows(core) + CUDA::GradientPositivitySummaryRows(owner->metrics.NumCell() - core);
            inlineCharacteristicStorage.emplace(InlineCharacteristicStorage{
                R::Array<NumericalStatus>(R::RowLayout::Dense(rows, 1), device),
                R::Array<NumericalStatus>(R::RowLayout::Dense(CUDA::StateReductionScratchRows(rows), 1), device),
                R::Array<NumericalStatus>(R::RowLayout::Dense(1, 1), device),
                R::Array<NumericalStatus>(R::RowLayout::Dense(0, 1), device),
                R::Array<int>(R::RowLayout::Dense(rows, 1), device),
                R::Array<index>(R::RowLayout::Dense(std::max<index>(1, std::min<index>(256, (rows + 127) / 128)), 1), device),
                R::Array<index>(R::RowLayout::Dense(1, 1), device)});
            inlineCharacteristicStorage->status.SetName("Cauchy/gradient/inlineCharacteristicStatusPartials", DNDS_ALLOCATION_SITE());
            inlineCharacteristicStorage->flags.SetName("Cauchy/gradient/inlineCharacteristicFallbackPartials", DNDS_ALLOCATION_SITE());
        }
#endif
        if ((!flowCharacteristic && !gradientFlowCharacteristic && !gradientFlowCompact) || owner->metrics.Device() == R::Device::Host())
            return;
#ifdef DNDS_USE_CUDA
        const auto device = owner->metrics.Device();
        const index faces = owner->metrics.NumFaceProc();
        characteristicDevice = std::make_shared<CharacteristicDeviceStorage>();
        auto &storage = *characteristicDevice;
        storage.status = R::Array<NumericalStatus>(R::RowLayout::Dense(faces, 1), device);
        storage.partial = R::Array<NumericalStatus>(R::RowLayout::Dense(CUDA::StateReductionScratchRows(faces), 1), device);
        storage.result = R::Array<NumericalStatus>(R::RowLayout::Dense(1, 1), device);
        storage.empty = R::Array<NumericalStatus>(R::RowLayout::Dense(0, 1), device);
        storage.flags = R::Array<int>(R::RowLayout::Dense(faces, 1), device);
        storage.countPartial = R::Array<index>(R::RowLayout::Dense(std::max<index>(1, std::min<index>(256, (faces + 127) / 128)), 1), device);
        storage.count = R::Array<index>(R::RowLayout::Dense(1, 1), device);
        storage.status.SetName("Cauchy/characteristicStatus", DNDS_ALLOCATION_SITE());
        storage.partial.SetName("Cauchy/characteristicStatusPartials", DNDS_ALLOCATION_SITE());
        storage.result.SetName("Cauchy/characteristicStatusResult", DNDS_ALLOCATION_SITE());
        storage.flags.SetName("Cauchy/characteristicFallbackFlags", DNDS_ALLOCATION_SITE());
        storage.countPartial.SetName("Cauchy/characteristicFallbackPartials", DNDS_ALLOCATION_SITE());
        storage.count.SetName("Cauchy/characteristicFallbackCount", DNDS_ALLOCATION_SITE());
#else
        DNDS_check_throw_info(false, "CUDA characteristics are not built");
#endif
    }

    std::shared_ptr<FiniteVolume::Workspace::CharacteristicSubmission>
    FiniteVolume::Workspace::FinalizeInlineCharacteristics(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
        DNDS_check_throw_info(inlineCharacteristicStorage, "inline characteristic summaries missing");
        auto record = std::make_shared<CharacteristicSubmission>();
#ifdef DNDS_USE_CUDA
        auto &storage = *inlineCharacteristicStorage;
        R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto rows, auto empty, auto partial, auto result)
                        { CUDA::ReduceNumericalStatus(context, rows, empty, partial, result); }, R::ReadAs<R::FixedRows<1>>(storage.status), R::ReadAs<R::FixedRows<1>>(storage.empty), R::WriteAs<R::FixedRows<1>>(storage.partial), R::WriteAs<R::FixedRows<1>>(storage.result));
        R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto flags, auto partial, auto count)
                        { CUDA::ReduceCharacteristicFallbacks(context, flags, partial, count); }, R::ReadAs<R::FixedRows<1>>(storage.flags), R::WriteAs<R::FixedRows<1>>(storage.countPartial), R::WriteAs<R::FixedRows<1>>(storage.count));
        AppendPreparationStatus(engine, stream, storage.result);
        record->inlineCount = storage.count;
        record->resultEpoch = storage.count.MutationEpoch();
#endif
        return record;
    }

    std::shared_ptr<FiniteVolume::Workspace::CharacteristicSubmission>
    FiniteVolume::Workspace::SubmitCharacteristics(
        R::EagerEngine &engine, const R::ExecutionStream &stream, const EquationDofs &state,
        OptionalRef<const AuxiliaryValues> auxiliary)
    {
        FiniteVolume(owner).ValidateWorkspace(state, *this);
        DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == owner->metrics.Device(),
                              "characteristic stream or placement differs");
        DNDS_check_throw_info(flowCharacteristic || gradientFlowCharacteristic || gradientFlowCompact,
                              "characteristic submission needs a dense or compact target");
        const auto flow = state.LocateBlock("flow");
        auto &forward = flowCharacteristic ? flowCharacteristic->forward : gradientFlowCharacteristic ? gradientFlowCharacteristic->forward
                                                                                                      : characteristicEmpty;
        auto &inverse = flowCharacteristic ? flowCharacteristic->inverse : gradientFlowCharacteristic ? gradientFlowCharacteristic->inverse
                                                                                                      : characteristicEmpty;
        auto &compact = gradientFlowCompact ? *gradientFlowCompact : characteristicEmpty;
        const index first = flow.firstComponent, count = 5;
        DNDS_check_throw_info(flow.componentNumber == 5 && flow.firstComponent == first && count == 5 &&
                                  flow.physicalField == flowCharacteristicField,
                              "characteristic component range differs from flow5");
        for (const auto *array : {&forward, &inverse})
            DNDS_check_throw_info(!array->RowCount() || (array->GetDevice() == owner->metrics.Device() && array->Layout().Kind() == R::RowLayoutKind::Table &&
                                                         array->RowCount() == owner->metrics.NumFaceProc() && array->Layout().Width() == 25),
                                  "characteristic output shape or placement differs");
        auto record = std::make_shared<CharacteristicSubmission>();
        if (owner->metrics.Device() != R::Device::Host())
        {
#ifdef DNDS_USE_CUDA
            DNDS_check_throw_info(characteristicDevice && !owner->equation.HasMixture() && first == 0 && state.PhysicalFieldNumber() == 1,
                                  "CUDA characteristics require combined perfect-gas flow5/SA/2EQ");
            struct Inputs
            {
                FiniteVolumeStencilStorage::ReadAccess stencil;
                explicit Inputs(const Data &data)
                    : stencil(data.stencil.Read({data.metrics.Device(), nullptr})) {}
            };
            const auto pin = std::make_shared<Inputs>(*owner);
            auto &storage = *characteristicDevice;
            const auto &field = state.CoupledField();
            R::SubmitArrays(engine, stream, [pin, gas = owner->equation.Gas(), checkInverse = owner->settings.numerics.characteristicFallbackCheck](R::ExecutionContext context, auto owned, auto ghost, auto left, auto right, auto status, auto flags)
                            { pin->stencil.VisitKernelDescriptor([&](auto descriptor)
                                                                 {
                              using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
                              CUDA::PrepareFaceCharacteristicMatrices(context,
                                                                      CUDA::CharacteristicGeometryT<Stencil>{descriptor},
                                                                      {owned, ghost}, gas, left, right, status, flags, checkInverse); }); }, R::ReadAs<R::TableRows>(field.Owned()), R::ReadAs<R::TableRows>(field.Ghost()), R::WriteAs<R::TableRows>(forward), R::WriteAs<R::TableRows>(inverse), R::WriteAs<R::FixedRows<1>>(storage.status), R::WriteAs<R::FixedRows<1>>(storage.flags));
            R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto rows, auto empty, auto partial, auto result)
                            { CUDA::ReduceNumericalStatus(context, rows, empty, partial, result); }, R::ReadAs<R::FixedRows<1>>(storage.status), R::ReadAs<R::FixedRows<1>>(storage.empty), R::WriteAs<R::FixedRows<1>>(storage.partial), R::WriteAs<R::FixedRows<1>>(storage.result));
            R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto flags, auto partial, auto result)
                            { CUDA::ReduceCharacteristicFallbacks(context, flags, partial, result); }, R::ReadAs<R::FixedRows<1>>(storage.flags), R::WriteAs<R::FixedRows<1>>(storage.countPartial), R::WriteAs<R::FixedRows<1>>(storage.count));
            record->device = characteristicDevice;
            record->resultEpoch = storage.result.MutationEpoch();
            if (owner->settings.numerics.characteristicDiagnostics)
            {
                if (flowCharacteristic)
                    owner->reconstruction->SubmitValidateFaceTransform(engine, stream, *flowCharacteristic, *fields[flowCharacteristicField].reconstruction);
                else if (gradientFlowCharacteristic)
                    owner->gradient.SubmitValidateFaceTransform(engine, stream, *gradientFlowCharacteristic, *fields[flowCharacteristicField].gradientExecution);
            }
#else
            DNDS_check_throw_info(false, "CUDA characteristics are not built");
#endif
            return record;
        }
        struct Inputs
        {
            std::shared_ptr<const Data> owner;
            EquationDofs state;
            FiniteVolumeStencilStorage::ReadAccess stencil;
            std::optional<PerfectGas> gas;
            std::optional<DerivedFields> derivedOwned, derivedGhost;
            std::array<int, 5> columns{};
            index ownedSlot = -1, ghostSlot = -1, thermalSlot = -1, thermalGhostSlot = -1;
            explicit Inputs(std::shared_ptr<const Data> data, const EquationDofs &values)
                : owner(std::move(data)), state(values.NumericAlias()), stencil(owner->stencil.Read()) {}
        };
        auto pin = std::make_shared<Inputs>(owner, state);
        std::vector<R::ArrayOperand<real, false, R::UniformTableRows>> inputs;
        const auto add = [&](const R::Array<real> &array)
        {
            const index slot = index(inputs.size());
            inputs.push_back(R::ReadAs<R::UniformTableRows>(array));
            return slot;
        };
        // Retain every mean field: cached mixture properties depend on the
        // species allocation too, even though only momentum is transformed.
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
        {
            const index owned = add(state.PhysicalField(iField).Owned());
            const index ghost = add(state.PhysicalField(iField).Ghost());
            if (iField == flow.physicalField)
                pin->ownedSlot = owned, pin->ghostSlot = ghost;
        }
        if (!owner->equation.HasMixture())
            pin->gas.emplace(owner->equation.Gas());
        else
        {
            DNDS_check_throw_info(auxiliary, "mixture characteristics need explicit cached thermodynamics");
            if (auxiliary->meanThermodynamics)
                pin->thermalSlot = add(*auxiliary->meanThermodynamics);
            else
            {
                DNDS_check_throw_info(auxiliary->derivedOwned && auxiliary->derivedGhost,
                                      "mixture characteristic cache requires both row parts");
                pin->derivedOwned = auxiliary->derivedOwned;
                pin->derivedGhost = auxiliary->derivedGhost;
                const std::array<DerivedQuantity, 5> quantities{DerivedQuantity::Pressure, DerivedQuantity::SoundSpeed,
                                                                DerivedQuantity::DiffusionBound, DerivedQuantity::TotalEnthalpy, DerivedQuantity::PressureInternalEnergyDerivative};
                for (index i = 0; i < 5; ++i)
                {
                    pin->columns[i] = pin->derivedOwned->Column(quantities[i]);
                    DNDS_check_throw_info(pin->columns[i] == pin->derivedGhost->Column(quantities[i]),
                                          "derived characteristic column projections differ");
                }
                pin->thermalSlot = add(pin->derivedOwned->Values());
                pin->thermalGhostSlot = add(pin->derivedGhost->Values());
            }
        }
        std::vector<R::ArrayOperand<real, true, R::UniformTableRows>> outputs{
            R::ReadWriteAs<R::UniformTableRows>(forward), R::ReadWriteAs<R::UniformTableRows>(inverse),
            R::ReadWriteAs<R::UniformTableRows>(compact)};
        R::SubmitArrayBatch(engine, stream, [pin, record, first](R::ExecutionContext context, auto inputs, auto outputs)
                            {
            std::optional<MeanThermodynamicView> thermal;
            if (pin->derivedOwned)
            {
                DNDS_check_throw_info(pin->derivedOwned->Current(pin->state, pin->owner->equation) &&
                                          pin->derivedGhost->Current(pin->state, pin->owner->equation),
                                      "queued characteristic cache is stale");
                thermal.emplace(RHSFieldView{inputs[pin->thermalSlot], inputs[pin->thermalGhostSlot]}, pin->columns, 5);
            }
            else if (pin->thermalSlot >= 0)
                thermal.emplace(inputs[pin->thermalSlot]);
            const RHSFieldView means{inputs[pin->ownedSlot], inputs[pin->ghostSlot]};
            const auto table = [](const auto &view)
            {
                return R::ArrayView<real, R::AccessBoundsChecks, R::TableRows>{view.data, view.offsets, view.rows,
                    view.width, view.stride, view.sizes, view.kind, view.device};
            };
            const auto left = table(outputs[0]), right = table(outputs[1]);
            R::ValidateViewDevices(context.device, means, left, right);
            if (thermal) thermal->values.ValidateDevice(context.device);
            pin->stencil.VisitTyped([&](const auto &stencil)
            { record->fallbacks = RequireNumericalSuccess(CPU::PrepareFaceCharacteristicMatrices(
                stencil, means, first, left, right, pin->gas, thermal, table(outputs[2]),
                pin->owner->settings.numerics.characteristicFallbackCheck), "queued characteristics"); });
            if (pin->owner->settings.numerics.characteristicDiagnostics && left.RowCount())
                RequireNumericalSuccess(CPU::ValidateFaceCharacteristicMatrices(left.ConstView(), right.ConstView()),
                                        "characteristic inverse diagnostic");
            record->completed.store(true, std::memory_order_release); }, std::move(inputs), std::move(outputs));
        return record;
    }

    void FiniteVolume::Workspace::PublishCharacteristics(const std::shared_ptr<CharacteristicSubmission> &record)
    {
        DNDS_check_throw_info(record && !record->published, "characteristic result missing or already published");
        if (record->inlineCount)
        {
            DNDS_check_throw_info(record->inlineCount->Storage().IsIdle() && record->inlineCount->MutationEpoch() == record->resultEpoch,
                                  "inline characteristic count is not ready");
            const auto count = record->inlineCount->To(R::Device::Host());
            record->fallbacks = count.Read().View()(0, 0);
        }
        else if (record->device)
        {
            const auto &storage = *record->device;
            DNDS_check_throw_info(storage.result.Storage().IsIdle() && storage.count.Storage().IsIdle() &&
                                      storage.result.MutationEpoch() == record->resultEpoch,
                                  "characteristic result incomplete or reused before publication");
            const auto status = storage.result.To(R::Device::Host());
            RequireNumericalSuccess(status.Read().View()(0, 0), "queued characteristics");
            const auto count = storage.count.To(R::Device::Host());
            record->fallbacks = count.Read().View()(0, 0);
            if (owner->settings.numerics.characteristicDiagnostics)
            {
                if (flowCharacteristic)
                    owner->reconstruction->CheckStatus(*fields[flowCharacteristicField].reconstruction);
                else if (gradientFlowCharacteristic)
                    owner->gradient.CheckStatus(*fields[flowCharacteristicField].gradientExecution);
            }
        }
        else
            DNDS_check_throw_info(record->completed.load(std::memory_order_acquire), "characteristic CPU operation incomplete");
        characteristicFallbacks = record->fallbacks;
        record->published = true;
    }
}
