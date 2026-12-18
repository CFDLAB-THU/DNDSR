#include "Cauchy/Multigrid/PolynomialMultigridOperations.hpp"
#include "Cauchy/Multigrid/CPU/PolynomialMultigridKernels.hpp"
#include "DNDS/Algebra/DofAlgebra.hpp"
#include "DNDS/Algebra/ComponentSelection.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Multigrid/CUDA/PolynomialMultigridKernels.hpp"
#endif

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        void SameStorageLayout(const EquationDofs &a, const EquationDofs &b)
        {
            a.Validate();
            b.Validate();
            a.RequireSchema(b.Schema());
            DNDS_check_throw_info(a.Device() == b.Device() && a.Space().OwnedRows() == b.Space().OwnedRows() &&
                                      a.PhysicalFieldNumber() == b.PhysicalFieldNumber(),
                                  "pMG identity transfer row/device/grouping mismatch");
            for (index iBlock = 0; iBlock < a.BlockNumber(); ++iBlock)
            {
                const auto x = a.LocateBlock(iBlock), y = b.LocateBlock(iBlock);
                DNDS_check_throw_info(x.physicalField == y.physicalField && x.firstComponent == y.firstComponent &&
                                          x.componentNumber == y.componentNumber,
                                      "pMG identity transfer logical binding mismatch");
            }
        }
        R::MetadataBuffer<uint8_t> ColumnMask(const EquationDofs &state, index iField, const std::vector<index> &components)
        {
            const Algebra::ComponentSelection selection(state.ComponentNumber(), components);
            std::vector<uint8_t> values(state.PhysicalField(iField).Width(), 2);
            index offset = 0;
            for (index iBlock = 0; iBlock < state.BlockNumber(); ++iBlock)
            {
                const auto binding = state.LocateBlock(iBlock);
                if (binding.physicalField == iField)
                    for (index j = 0; j < binding.componentNumber; ++j)
                        values[binding.firstComponent + j] = uint8_t(selection.Includes(offset + j));
                offset += binding.componentNumber;
            }
            return R::MetadataBuffer<uint8_t>(std::move(values));
        }
#ifdef DNDS_USE_CUDA
        CUDA::FASSelection DeviceMask(const R::MetadataBuffer<uint8_t> &mask)
        {
            DNDS_check_throw_info(mask.size() >= 4 && mask.size() <= 7, "unsupported device FAS mask width");
            CUDA::FASSelection result;
            for (index j = 0; j < mask.size(); ++j)
                result.active[j] = mask.HostView()[j];
            return result;
        }
#endif
    }
    struct PolynomialMultigridOperations::Data
    {
        R::ExecutionStream stream;
        std::optional<CFV::FiniteVolumePlan> geometry;
        std::optional<CFV::FiniteVolumeRead> read;
        std::vector<Algebra::DofSpace> spaces;
        const void *activityIdentity = nullptr;
        R::Array<index> partial, result;
        explicit Data(R::ExecutionStream lane) : stream(std::move(lane)) {}
        Data(R::ExecutionStream lane, CFV::FiniteVolumePlan metrics)
            : stream(std::move(lane)), geometry(std::move(metrics))
        {
            geometry->Validate();
            DNDS_check_throw_info(geometry->Device() == stream.Context().device, "pMG geometry placement differs from its compute lane");
            read.emplace(geometry->AcquireRead({geometry->Device(), nullptr}));
            activityIdentity = Activity(*read);
            spaces.push_back(geometry->Space().NumericAlias());
        }
        static const void *Activity(const CFV::FiniteVolumeRead &scope)
        {
            return scope.VisitTyped([](const auto &metric) -> const void *
                                    {
                if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, CFV::FiniteVolumeHostView>) return nullptr;
                else return metric.activeFaces.publicationIdentity; });
        }
        void Bind(const CFV::FiniteVolumePlan &level)
        {
            DNDS_check_throw_info(geometry, "pMG level admission requires a bound geometry");
            level.Validate();
            DNDS_check_throw_info(level.Device() == geometry->Device() && level.IsCartesian() == geometry->IsCartesian() &&
                                      level.Cells().SameOrder(geometry->Cells()),
                                  "pMG level geometry changed cell identity, order or placement");
            const auto levelRead = level.AcquireRead({level.Device(), nullptr});
            DNDS_check_throw_info(Activity(levelRead) == activityIdentity, "pMG level changed the solid activity publication");
            for (const auto &space : spaces)
                if (space.Same(level.Space()))
                    return;
            spaces.push_back(level.Space().NumericAlias());
        }
        template <class F>
        decltype(auto) VisitCells(index rows, F &&fn) const
        {
            if (read)
                return read->VisitCells(std::forward<F>(fn));
            return fn(CellKernelDetail::SelectedRows{{}, rows});
        }
        void Check(const EquationDofs &state) const
        {
            state.Validate();
            DNDS_check_throw_info(state.Device() == stream.Context().device, "pMG algebra placement differs from its compute lane");
            if (geometry)
                DNDS_check_throw_info(std::any_of(spaces.begin(), spaces.end(), [&](const auto &space)
                                                  { return space.Same(state.Space()); }),
                                      "pMG field belongs to an unregistered level space");
            if (state.Device() != R::Device::Host())
                DNDS_check_throw_info(state.CoupledField().Owned().Layout().Kind() == R::RowLayoutKind::Table &&
                                          state.ComponentNumber() >= 4 && state.ComponentNumber() <= 7,
                                      "CUDA pMG requires a combined AoS equation with 4 to 7 components");
        }
    };
    PolynomialMultigridOperations::PolynomialMultigridOperations(R::ExecutionStream lane)
        : QueuedEquationOperations(lane), _data(std::make_shared<Data>(std::move(lane))) {}
    PolynomialMultigridOperations::PolynomialMultigridOperations(R::ExecutionStream lane, CFV::FiniteVolumePlan metrics)
        : QueuedEquationOperations(lane), _data(std::make_shared<Data>(std::move(lane), std::move(metrics))) {}
    void PolynomialMultigridOperations::BindLevel(const CFV::FiniteVolumePlan &level) const
    {
        DNDS_check_throw_info(_data, "pMG level admission requires an explicit compute lane");
        _data->Bind(level);
    }
    void PolynomialMultigridOperations::Copy(EquationDofs &out, const EquationDofs &input) const
    {
        if (_data && _data->geometry)
        {
            _data->Check(out);
            _data->Check(input);
        }
        QueuedEquationOperations::Copy(out, input);
    }
    void PolynomialMultigridOperations::LinearCombination(EquationDofs &out, real a, const EquationDofs &x, real b, const EquationDofs &y) const
    {
        if (!_data || !_data->geometry)
        {
            QueuedEquationOperations::LinearCombination(out, a, x, b, y);
            return;
        }
        _data->Check(out);
        _data->Check(x);
        _data->Check(y);
        out.RequireCompatible(x);
        out.RequireCompatible(y);
        SameStorageLayout(out, x);
        SameStorageLayout(out, y);
        RequireDistinct(out, x);
        RequireDistinct(out, y);
        DNDS_check_throw_info(std::isfinite(a) && std::isfinite(b), "nonfinite pMG combination coefficient");
        auto engine = _data->stream.LockEngine();
        for (index field = 0; field < out.PhysicalFieldNumber(); ++field)
        {
            const auto mask = ColumnMask(out, field, {});
            R::SubmitArrays(engine, _data->stream, [retained = _data, mask, a, b](R::ExecutionContext context, auto left, auto right, auto output)
                            { retained->VisitCells(output.RowCount(), [&](auto cells)
                                                   {
                                                       if (context.device == R::Device::Host())
                                                           CPU::CombineFASRows<false>(cells, output, left, right, mask.HostView(), a, b);
#ifdef DNDS_USE_CUDA
                                                       else
                                                           CUDA::CombineFASRows(context, cells, output, left, right, DeviceMask(mask), a, b, false);
#else
                                                       else
                                                           DNDS_check_throw_info(false, "CUDA pMG is not compiled");
#endif
                                                   }); }, R::ReadAs<R::UniformTableRows>(x.PhysicalField(field).Owned()), R::ReadAs<R::UniformTableRows>(y.PhysicalField(field).Owned()), R::ReadWriteAs<R::UniformTableRows>(out.PhysicalField(field).Owned()));
        }
    }
    void PolynomialMultigridOperations::Axpy(EquationDofs &out, real a, const EquationDofs &input) const
    {
        if (!_data || !_data->geometry)
        {
            QueuedEquationOperations::Axpy(out, a, input);
            return;
        }
        _data->Check(out);
        _data->Check(input);
        out.RequireCompatible(input);
        SameStorageLayout(out, input);
        RequireDistinct(out, input);
        DNDS_check_throw_info(std::isfinite(a), "nonfinite pMG addition coefficient");
        auto engine = _data->stream.LockEngine();
        for (index field = 0; field < out.PhysicalFieldNumber(); ++field)
        {
            const auto mask = ColumnMask(out, field, {});
            R::SubmitArrays(engine, _data->stream, [retained = _data, mask, a](R::ExecutionContext context, auto source, auto output)
                            { retained->VisitCells(output.RowCount(), [&](auto cells)
                                                   {
                                                       if (context.device == R::Device::Host())
                                                           CPU::CombineFASRows<true>(cells, output, source, decltype(source){}, mask.HostView(), a, 0);
#ifdef DNDS_USE_CUDA
                                                       else
                                                           CUDA::CombineFASRows(context, cells, output, source, {}, DeviceMask(mask), a, 0, true);
#else
                                                       else
                                                           DNDS_check_throw_info(false, "CUDA pMG is not compiled");
#endif
                                                   }); }, R::ReadAs<R::UniformTableRows>(input.PhysicalField(field).Owned()), R::ReadWriteAs<R::UniformTableRows>(out.PhysicalField(field).Owned()));
        }
    }
    void PolynomialMultigridOperations::CopyIdentityRows(const EquationDofs &input, EquationDofs &output) const
    {
        DNDS_check_throw_info(_data, "pMG transfer requires an explicit compute lane");
        _data->Check(input);
        _data->Check(output);
        SameStorageLayout(input, output);
        RequireDistinct(input, output);
        auto engine = _data->stream.LockEngine();
        for (index iField = 0; iField < input.PhysicalFieldNumber(); ++iField)
        {
            const auto &source = input.PhysicalField(iField).Owned();
            auto &target = output.PhysicalField(iField).Owned();
            DNDS_check_throw_info(source.Layout().Width() == target.Layout().Width(), "pMG identity transfer physical width differs");
            R::SubmitArrays(engine, _data->stream, [](R::ExecutionContext context, auto x, auto y)
                            { Algebra::ApplyRowViews(context, Algebra::PointwiseOperation::Copy, y.DynamicView(), x.DynamicView(), {}, 0, 0); }, R::ReadAs<R::UniformTableRows>(source), R::WriteAs<R::UniformTableRows>(target));
        }
    }
    void PolynomialMultigridOperations::CopyActiveIdentityRows(const EquationDofs &input, EquationDofs &output) const
    {
        DNDS_check_throw_info(_data, "pMG transfer requires an explicit compute lane");
        _data->Check(input);
        _data->Check(output);
        SameStorageLayout(input, output);
        RequireDistinct(input, output);
        auto engine = _data->stream.LockEngine();
        for (index field = 0; field < input.PhysicalFieldNumber(); ++field)
        {
            const auto &source = input.PhysicalField(field).Owned();
            auto &target = output.PhysicalField(field).Owned();
            DNDS_check_throw_info(source.Layout().Width() == target.Layout().Width(), "pMG active identity transfer physical width differs");
            R::SubmitArrays(engine, _data->stream, [retained = _data](R::ExecutionContext context, auto from, auto to)
                            { retained->VisitCells(to.RowCount(), [&](auto cells)
                                                   {
                                                       if (context.device == R::Device::Host())
                                                           CPU::CopyActiveFASRows(cells, from, to);
#ifdef DNDS_USE_CUDA
                                                       else
                                                           CUDA::CopyActiveFASRows(context, cells, from, to);
#else
                                                       else
                                                           DNDS_check_throw_info(false, "CUDA pMG is not compiled");
#endif
                                                   }); }, R::ReadAs<R::UniformTableRows>(source), R::WriteAs<R::UniformTableRows>(target));
        }
    }
    void PolynomialMultigridOperations::ProjectCorrection(EquationDofs &state, const std::vector<index> &components) const
    {
        DNDS_check_throw_info(_data, "pMG projection requires an explicit compute lane");
        _data->Check(state);
        auto engine = _data->stream.LockEngine();
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
        {
            const auto mask = ColumnMask(state, iField, components);
            R::SubmitArrays(engine, _data->stream, [retained = _data, mask](R::ExecutionContext context, auto values)
                            { retained->VisitCells(values.RowCount(), [&](auto cells)
                                                   {
                if (context.device == R::Device::Host()) CPU::UpdateSelectedRows<false>(cells, values, values.ConstView(), mask.HostView());
                else
                {
#ifdef DNDS_USE_CUDA
                    CUDA::UpdateSelectedRows(context, cells, values, {}, DeviceMask(mask), false);
#else
                    DNDS_check_throw_info(false, "CUDA pMG is not compiled");
#endif
                } }); }, R::ReadWriteAs<R::UniformTableRows>(state.PhysicalField(iField).Owned()));
        }
    }
    void PolynomialMultigridOperations::AddSelected(EquationDofs &state, const EquationDofs &correction, const std::vector<index> &components) const
    {
        if (components.empty())
        {
            Axpy(state, 1, correction);
            return;
        }
        DNDS_check_throw_info(_data, "pMG update requires an explicit compute lane");
        _data->Check(state);
        _data->Check(correction);
        state.RequireCompatible(correction);
        SameStorageLayout(state, correction);
        RequireDistinct(state, correction);
        auto engine = _data->stream.LockEngine();
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
        {
            const auto mask = ColumnMask(state, iField, components);
            R::SubmitArrays(engine, _data->stream, [retained = _data, mask](R::ExecutionContext context, auto delta, auto values)
                            { retained->VisitCells(values.RowCount(), [&](auto cells)
                                                   {
                if (context.device == R::Device::Host()) CPU::UpdateSelectedRows<true>(cells, values, delta, mask.HostView());
                else
                {
#ifdef DNDS_USE_CUDA
                    CUDA::UpdateSelectedRows(context, cells, values, delta, DeviceMask(mask), true);
#else
                    DNDS_check_throw_info(false, "CUDA pMG is not compiled");
#endif
                } }); }, R::ReadAs<R::UniformTableRows>(correction.PhysicalField(iField).Owned()), R::ReadWriteAs<R::UniformTableRows>(state.PhysicalField(iField).Owned()));
        }
    }
    void PolynomialMultigridOperations::CheckFrozen(const EquationDofs &state, const EquationDofs &saved, const std::vector<index> &components) const
    {
        DNDS_check_throw_info(_data, "pMG frozen check requires an explicit compute lane");
        _data->Check(state);
        _data->Check(saved);
        state.RequireCompatible(saved);
        SameStorageLayout(state, saved);
        auto engine = _data->stream.LockEngine();
        if (state.Device() == R::Device::Host())
        {
            const auto badRow = std::make_shared<index>(-1);
            for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
            {
                const auto mask = ColumnMask(state, iField, components);
                R::SubmitArrays(engine, _data->stream, [retained = _data, mask, badRow](R::ExecutionContext, auto a, auto b)
                                {
                    const index found = retained->VisitCells(a.RowCount(), [&](auto cells) { return CPU::FirstChangedFrozenRow(cells, a, b, mask.HostView()); });
                    if (found >= 0 && (*badRow < 0 || found < *badRow)) *badRow = found; }, R::ReadAs<R::UniformTableRows>(state.PhysicalField(iField).Owned()), R::ReadAs<R::UniformTableRows>(saved.PhysicalField(iField).Owned()));
            }
            engine.Synchronize();
            DNDS_check_throw_info(*badRow < 0, "FAS callback changed a frozen component");
        }
        else
        {
#ifdef DNDS_USE_CUDA
            const auto context = _data->stream.Context();
            const index scratchRows = CUDA::FrozenCheckScratchRows(index(state.Space().OwnedRows()));
            if (_data->partial.RowCount() != scratchRows || _data->result.RowCount() != 1)
            {
                engine.Synchronize();
                _data->partial = R::Array<index>(R::RowLayout::Dense(scratchRows, 1), context.device);
                _data->result = R::Array<index>(R::RowLayout::Dense(1, 1), context.device);
                _data->partial.SetName("pMG/frozen/partials", DNDS_ALLOCATION_SITE());
                _data->result.SetName("pMG/frozen/firstChanged", DNDS_ALLOCATION_SITE());
            }
            const auto mask = ColumnMask(state, 0, components);
            R::SubmitArrays(engine, _data->stream, [retained = _data, mask](R::ExecutionContext context, auto a, auto b, auto partial, auto result)
                            { retained->VisitCells(a.RowCount(), [&](auto cells)
                                                   { CUDA::CheckFrozenRows(context, cells, a, b, DeviceMask(mask), partial, result); }); }, R::ReadAs<R::UniformTableRows>(state.CoupledField().Owned()), R::ReadAs<R::UniformTableRows>(saved.CoupledField().Owned()), R::WriteAs<R::FixedRows<1>>(_data->partial), R::WriteAs<R::FixedRows<1>>(_data->result));
            engine.Synchronize();
            const auto host = _data->result.To(R::Device::Host(), context);
            const auto read = host.Read();
            DNDS_check_throw_info(read.View()(0, 0) < 0, "FAS callback changed a frozen component");
#else
            DNDS_check_throw_info(false, "CUDA pMG is not compiled");
#endif
        }
    }
}
