#include "Cauchy/Discretization/FiniteVolumePositivityInternal.hpp"
#include "Cauchy/Core/LocalNumericalStatus.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"

namespace DNDS::Cauchy
{
    FiniteVolume::PositivityWorkspace::PositivityWorkspace(std::shared_ptr<const Data> owner,
                                                           const EquationDofs &prototype,
                                                           std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
                                                           bool bindGlobalStatistics)
        : state(std::make_shared<State>(std::move(owner), prototype, std::move(workers), bindGlobalStatistics)) {}

    std::pair<index, real> FiniteVolume::PositivityWorkspace::LocalStatistics() const
    {
        auto &data = *state;
        if (!data.device)
            DNDS_check_throw_info(data.hostCompletion.Storage().IsIdle(), "modal PP statistics require the enclosing completed schedule");
        if (data.device && data.pending)
        {
            DNDS_check_throw_info(data.device->status.Storage().IsIdle() && data.device->count.Storage().IsIdle() &&
                                      data.device->minimum.Storage().IsIdle(),
                                  "modal PP summary is still queued");
            const auto status = data.device->status.To(R::Device::Host());
            CheckLocalNumericalStatus(status.Read().View()(0, 0), "queued modal PP final stored-state acceptance");
            const auto count = data.device->count.To(R::Device::Host());
            const auto minimum = data.device->minimum.To(R::Device::Host());
            data.limited = count.Read().View()(0, 0);
            data.minimum = minimum.Read().View()(0, 0);
            data.pending = false;
        }
        return {data.limited, data.minimum};
    }

    std::pair<index, real> FiniteVolume::PositivityWorkspace::GlobalStatistics() const
    try
    {
        auto &data = *state;
        if (data.device && data.device->producer)
        {
            if (data.pending)
                (void)LocalStatistics();
            const auto &storage = *data.device;
            DNDS_check_throw_info(storage.countSum && storage.minimumValue, "modal PP global statistics were not prepared");
            const auto &lane = *storage.producer;
            auto engine = lane.LockEngine();
            storage.countSum->Submit(engine, lane);
            storage.minimumValue->Submit(engine, lane).WaitHost();
            const auto count = storage.total.To(R::Device::Host());
            const auto minimum = storage.lowest.To(R::Device::Host());
            return {count.Read().View()(0, 0), minimum.Read().View()(0, 0)};
        }
        const auto local = LocalStatistics();
        return {data.owner->reductions.Value<R::Reduction::Sum>(local.first),
                data.owner->reductions.Value<R::Reduction::Min>(local.second)};
    }
    catch (...)
    {
        // This standalone controller may already have peers in a reduction.
        MPI::AbortIfSolverFailure("modal positivity statistics failed");
        throw;
    }

    void FiniteVolume::PositivityWorkspace::Apply(const EquationDofs &input, const EquationDofs &unlimited,
                                                  EquationDofs &flux, bool refresh)
    {
        auto &data = *state;
        DNDS_check_throw_info(data.owner->metrics.Device() == R::Device::Host(), "synchronous modal PP requires host fields");
        input.RequireCompatible(data.prototype);
        unlimited.RequireCompatible(flux);
        EquationDofOperations::RequireDistinct(input, flux);
        const auto meanScope = input.ReadOwned();
        const auto means = meanScope.ComponentLayout();
        bool same = true;
        for (index iField = 0; iField < flux.PhysicalFieldNumber(); ++iField)
            same = same && flux.PhysicalField(iField).Owned().SharedStorage() == unlimited.PhysicalField(iField).Owned().SharedStorage();
        std::optional<EquationDofs::ReadScope> initialScope;
        std::optional<Algebra::DofComponentLayout<const real>> initial;
        if (refresh && !same)
        {
            EquationDofOperations::RequireDistinct(unlimited, flux);
            initialScope.emplace(unlimited.ReadOwned());
            initial.emplace(initialScope->ComponentLayout());
        }
        auto outputScope = flux.WriteOwned();
        const auto coefficients = outputScope.ComponentLayout();
        auto completion = data.hostCompletion.Write();
        const auto result = std::visit([&](const auto &geometry)
                                       {
        CPU::ModalPositivityRequestT<std::decay_t<decltype(geometry)>> request{geometry, data.policy, means.View(), initial ? initial->View() : Algebra::DofComponentView<const real>{}, coefficients.View(), {}, {}, bool(initial)};
        return RequireNumericalSuccess(CPU::LimitPositiveModalCoefficients(request,
                                                                                        {data.cpuWorkers.data(), index(data.cpuWorkers.size())}),
                                                    "cell-local modal PP"); }, data.geometry);
        data.limited = result.limited;
        data.minimum = result.minimum;
        completion.View()(0, 0) = result.limited;
    }
}
