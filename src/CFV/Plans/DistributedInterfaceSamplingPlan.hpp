#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Plans/PolynomialSamplingPlan.hpp"
#include "Geom/Interface/DistributedDonorPointRoute.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include "DNDS/Core/IndexBounds.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"

namespace DNDS::CFV
{
    enum class DonorReconstruction
    {
        Constant,
        Gradient,
        Variational
    };
    /// Managed donor bundle. Constant reads means, Gradient reads a physical
    /// component*dimension gradient, and Variational reads modal coefficients.
    /// The named constructors prevent confusing two identically typed fields.
    struct DonorInputs
    {
        FVField mean;
        std::optional<FVField> reconstructed;
        DonorReconstruction kind = DonorReconstruction::Constant;
        explicit DonorInputs(const FVField &u) : mean(u) {}
        DonorInputs(const FVField &u, const FVField &rec)
            : mean(u), reconstructed(rec), kind(DonorReconstruction::Variational) {}
        static DonorInputs Gradient(const FVField &u, const FVField &gradient)
        {
            DonorInputs result(u);
            result.reconstructed = gradient;
            result.kind = DonorReconstruction::Gradient;
            return result;
        }
    };

    /// Explicit reusable donor-side output. Private to one active evaluation;
    /// no hidden mutable solver state belongs to the sampling plan.
    struct DistributedSamplingWorkspace
    {
        Runtime::Array<real> donorValues;
        std::shared_ptr<const void> plan;
    };

    /// Collective preparation routes selected query coordinates to the actual
    /// donor-cell owners. Evaluation uses those owners' means/polynomials and
    /// returns samples in receiver query order via canonical direct transfers.
    /// Values remain in the donor reference/component frame. Equation adapters
    /// handle vector/tensor frame conversion; there is no conservative flux.
    /// Collective setup/evaluation uses the correspondence map's immutable
    /// preflight policy. Off-mode local rejection aborts before more MPI; all
    /// ranks still enter count, routing and payload protocols in matching order.
    class DistributedInterfaceSamplingPlan
    {
        struct Data
        {
            std::optional<FiniteVolumePlan> metrics;
            Geom::DistributedDonorPointRoute map;
            Runtime::Array<index> donorCells;
            Runtime::Array<LocalIndex> cells;
            Runtime::Array<real> points;
            Runtime::RowTransferPlan returnRoute;
            std::optional<PolynomialSamplingPlan> sampling;
            Data(std::optional<FiniteVolumePlan> finiteVolume,
                 std::optional<VariationalReconstructionPlan> rec,
                 Geom::DistributedDonorPointRoute correspondence,
                 Runtime::Array<index> donorRows, Runtime::Array<LocalIndex> rows, Runtime::Array<real> locations, Runtime::RowTransferPlan route,
                 Runtime::ExecutionContext execution)
                : metrics(std::move(finiteVolume)),
                  map(std::move(correspondence)), donorCells(std::move(donorRows)), cells(std::move(rows)),
                  points(std::move(locations)), returnRoute(std::move(route))
            {
                if (rec)
                    sampling.emplace(*metrics, *rec, cells, points, false,
                                     rec->Device() == Runtime::Device::Host() && metrics->Device() == Runtime::Device::Host() ? Runtime::ExecutionContext::Host() : execution);
                if (execution.device != Runtime::Device::Host())
                {
                    if (metrics && metrics->Device() != execution.device)
                        metrics = metrics->Placed(execution.device, execution);
                    if (sampling)
                        sampling = sampling->Placed(execution.device, execution);
                    donorCells = donorCells.To(execution.device, execution);
#if DNDS_CFV_LOCAL_IDX_WIDTH == 64
                    cells = donorCells;
#else
                    cells = cells.To(execution.device, execution);
#endif
                    points = points.To(execution.device, execution);
                }
                DNDS_check_throw_info(!metrics || metrics->Device() == execution.device, "sampling plan placement differs from its donor metrics");
            }
        };
        std::shared_ptr<const Data> _data;
        explicit DistributedInterfaceSamplingPlan(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        DistributedInterfaceSamplingPlan(VariationalReconstructionPlan reconstruction, Geom::DistributedInterfacePointMap map)
            : DistributedInterfaceSamplingPlan(
                  std::nullopt, std::make_optional(std::move(reconstruction)),
                  std::move(map)) {}
        /// Optional donor-domain profile on a larger coupling communicator.
        /// Nonmembers carry routes/queries only, never a dummy mesh or field.
        DistributedInterfaceSamplingPlan(std::optional<VariationalReconstructionPlan> reconstruction, Geom::DistributedInterfacePointMap map)
            : DistributedInterfaceSamplingPlan(std::nullopt,
                                               std::move(reconstruction),
                                               std::move(map)) {}
        DistributedInterfaceSamplingPlan(VariationalReconstructionPlan reconstruction, Geom::DistributedDonorPointRoute map)
            : DistributedInterfaceSamplingPlan(std::nullopt, std::make_optional(std::move(reconstruction)), std::move(map)) {}
        DistributedInterfaceSamplingPlan(std::optional<VariationalReconstructionPlan> reconstruction, Geom::DistributedDonorPointRoute map)
            : DistributedInterfaceSamplingPlan(std::nullopt, std::move(reconstruction), std::move(map)) {}
        /// Metrics-only construction supports P0 and physical-gradient P1.
        /// A local donor rank supplies metrics even when it has no VR plan;
        /// nonmembers supply neither while retaining the collective route.
        DistributedInterfaceSamplingPlan(
            std::optional<FiniteVolumePlan> metrics,
            std::optional<VariationalReconstructionPlan> reconstruction,
            Geom::DistributedInterfacePointMap map,
            Runtime::ExecutionContext execution = Runtime::ExecutionContext::Host())
            : DistributedInterfaceSamplingPlan(std::move(metrics), std::move(reconstruction),
                                               Geom::DistributedDonorPointRoute::FromSurface(std::move(map)), execution) {}
        /// Common geometry route: volume queries need no fabricated boundary
        /// patch. Coordinate frames and time identity belong to the retained
        /// route; reconstruction still evaluates in its reference mesh frame.
        DistributedInterfaceSamplingPlan(
            std::optional<FiniteVolumePlan> metrics,
            std::optional<VariationalReconstructionPlan> reconstruction,
            Geom::DistributedDonorPointRoute map,
            Runtime::ExecutionContext execution = Runtime::ExecutionContext::Host())
        {
            const auto context = map.Context();
            context->LocalStage([&]
                                { _data = Local(std::move(metrics), std::move(reconstruction), std::move(map), execution)._data; });
        }

        /// Prepare one local sampling kernel for a route which is already
        /// published. The owning controller admits the whole batch together.
        static DistributedInterfaceSamplingPlan Local(
            std::optional<FiniteVolumePlan> metrics,
            std::optional<VariationalReconstructionPlan> reconstruction,
            Geom::DistributedDonorPointRoute map,
            Runtime::ExecutionContext execution = Runtime::ExecutionContext::Host())
        {
            // Do not derive Metrics() in the delegating-constructor argument
            // list: C++17 may move `reconstruction` before evaluating another
            // argument. Resolve it here while the optional still owns its plan.
            std::optional<FiniteVolumeRead> geometryPin;
            if (!metrics && reconstruction)
                metrics.emplace(reconstruction->Metrics());
            map.Validate();
            DNDS_check_throw_info(!map.HostOnly() || execution.device == Runtime::Device::Host(),
                                  "donor route explicitly requires CPU evaluation");
            DNDS_check_throw_info(bool(metrics) == map.HasLocalDonor(),
                                  "sampling donor-domain participation differs from the geometric map");
            if (metrics)
            {
                metrics->Validate();
                geometryPin.emplace(metrics->AcquireRead(metrics->Device() == Runtime::Device::Host() ? Runtime::ExecutionContext::Host() : execution));
                const auto *numbering = metrics->IsCartesian() ? &metrics->CartesianNumbering() : nullptr;
                DNDS_check_throw_info(
                    map.DonorCells().SameOrder(numbering ? numbering->Leaves() : metrics->Cells()),
                    "distributed interface and reconstruction mesh/order differ");
                DNDS_check_throw_info(!numbering || numbering->Cells().SameOrder(metrics->Cells()),
                                      "distributed interface compact donor space differs from metrics");
                if (reconstruction)
                {
                    reconstruction->Validate();
                    DNDS_check_throw_info(
                        reconstruction->Space().Same(metrics->Space()),
                        "interface VR and finite-volume metrics differ");
                }
            }
            // Extract shared immutable buffers before moving map: C++17
            // does not order arguments to the Data constructor.
            const auto &sourceCells = map.DonorQueryCells();
            auto donorCells = sourceCells;
            const auto *numbering = metrics && metrics->IsCartesian() ? &metrics->CartesianNumbering() : nullptr;
            if (numbering && !numbering->IsIdentity())
            {
                donorCells = Runtime::Array<index>(Runtime::RowLayout::Dense(sourceCells.RowCount(), 1));
                const auto source = sourceCells.Read();
                auto destination = donorCells.Write();
                for (index row = 0; row < sourceCells.RowCount(); ++row)
                {
                    const index leaf = source.View()(row, 0);
                    DNDS_check_throw_info(leaf >= 0 && leaf < numbering->Leaves().NumOwned(),
                                          "interface donor leaf is not locally owned");
                    const index cell = numbering->LeafToCell(leaf);
                    DNDS_check_throw_info(cell >= 0 && cell < numbering->Cells().NumOwned(),
                                          "interface donor leaf has no active numerical row");
                    destination.View()(row, 0) = cell;
                }
            }
#if DNDS_CFV_LOCAL_IDX_WIDTH == 64
            auto cells = donorCells;
#else
            // Narrow only after translating the routed owner-local leaf.
            Runtime::Array<LocalIndex> cells(Runtime::RowLayout::Dense(sourceCells.RowCount(), 1));
            {
                const auto source = donorCells.Read();
                auto destination = cells.Write();
                for (index row = 0; row < cells.RowCount(); ++row)
                    destination.View()(row, 0) = IndexBounds::Cast<LocalIndex>(
                        source.View()(row, 0), "CFV interface donor cell");
            }
#endif
            auto points = map.DonorQueryPoints();
            auto returnRoute = map.ReturnRoute();
            return DistributedInterfaceSamplingPlan(std::make_shared<Data>(
                std::move(metrics), std::move(reconstruction), std::move(map),
                std::move(donorCells), std::move(cells), std::move(points), std::move(returnRoute), execution));
        }
        index Size() const { return _data->map.Size(); }
        Geom::DonorRouteIdentity GeometryIdentity() const { return _data->map.Identity(); }
        void ValidateGeometryFor(const std::shared_ptr<const void> &publication, Geom::DonorRouteIdentity identity) const
        {
            _data->map.ValidateFor(publication, identity);
            Validate();
        }
        Runtime::Device Device() const { return _data->cells.GetDevice(); }
        /// Owner-local numerical rows, in geometric route order, for auxiliary
        /// field and admissibility evaluation on the same execution device.
        const Runtime::Array<index> &DonorCells() const { return _data->donorCells; }
        /// Explicit immutable setup placement; routing and identity are shared.
        /// Retains only the sampling cache, not a VR matrix/workspace owner.
        DistributedInterfaceSamplingPlan Placed(Runtime::Device, Runtime::ExecutionContext) const;
        /// Shared coupling owner for frontend input agreement, not a new namespace.
        std::shared_ptr<Runtime::CommunicationContext> Communication() const { return _data->returnRoute.Context(); }
        const Runtime::RowTransferPlan &ReturnRoute() const { return _data->returnRoute; }
        void Validate() const
        {
            _data->map.Validate();
            if (_data->metrics)
                _data->metrics->Validate();
            if (_data->sampling)
                _data->sampling->Validate();
        }
        DistributedSamplingWorkspace BuildWorkspace(index components) const
        {
            Validate();
            DNDS_check_throw_info(components > 0, "sampling component count must be positive");
            return {Runtime::Array<real>(Runtime::RowLayout::Dense(_data->cells.RowCount(), components), Device()), _data};
        }
        /// Rank-local computation only. Callers may bind the result transfer
        /// persistently with BindResult and schedule it explicitly afterward.
        /// Source halos must be ready under the current polynomial evaluator
        /// lease contract. Every rank validates local geometry before transfer.
        void EvaluateDonors(const FVField &mean, const FVField &coefficients, DistributedSamplingWorkspace &workspace) const
        {
            EvaluateDonors(DonorInputs(mean, coefficients), workspace);
        }
        /// An empty bundle denotes nonmembership; owned field handles retain
        /// both inputs throughout synchronous evaluation.
        void EvaluateDonors(const std::optional<DonorInputs> &input,
                            DistributedSamplingWorkspace &workspace) const;
        /// Queued rank-local evaluation on inline/worker/CUDA. Inputs and
        /// queries are retained by submitted operations. No MPI or host wait;
        /// the caller orders the transfer after this producer's completion.
        void EvaluateDonors(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                            const std::optional<DonorInputs> &, DistributedSamplingWorkspace &) const;
        /// Collective setup. Reuse this binding for repeated fixed-buffer
        /// sampling; wait for donors before Begin and before reading receivers.
        Runtime::TransferBinding BindResult(const DistributedSamplingWorkspace &workspace,
                                            Runtime::Array<real> &values, Runtime::TransferMode mode = Runtime::TransferMode::Persistent,
                                            int tag = 0) const
        {
            _data->returnRoute.Context()->LocalStage([&]
                                                     {
                Validate();
                DNDS_check_throw_info(workspace.plan == _data && values.RowCount() == Size() &&
                                          values.GetDevice() == Device() && workspace.donorValues.GetDevice() == Device() && values.Layout().Kind() == Runtime::RowLayoutKind::Table,
                                      "sampling output/workspace mismatch or placement differs"); });
            Runtime::PayloadPlan payload(_data->returnRoute, workspace.donorValues.Layout(), values.Layout(), Runtime::ElementSchema::Arithmetic<real>());
            return payload.Bind(workspace.donorValues, values, Runtime::TransferTransport::Direct,
                                {mode, _data->returnRoute.Context(), tag});
        }
        /// Shared-context variant. The semantic channel is agreed collectively;
        /// each persistent binding receives its own retained tag reservation.
        /// This avoids duplicating the coupling communicator while preserving
        /// isolation between connection/field protocols.
        Runtime::TransferBinding BindResult(
            const DistributedSamplingWorkspace &workspace,
            Runtime::Array<real> &values, Runtime::TransferMode mode,
            std::string channel) const
        {
            _data->returnRoute.Context()->LocalStage([&]
                                                     {
                Validate();
                DNDS_check_throw_info(workspace.plan == _data &&
                                          values.RowCount() == Size() &&
                                          values.GetDevice() == Device() && workspace.donorValues.GetDevice() == Device() &&
                                          values.Layout().Kind() == Runtime::RowLayoutKind::Table &&
                                          !channel.empty(),
                                      "sampling output/workspace or channel is invalid"); });
            Runtime::PayloadPlan payload(
                _data->returnRoute, workspace.donorValues.Layout(),
                values.Layout(), Runtime::ElementSchema::Arithmetic<real>());
            Runtime::TransferOptions options;
            options.mode = mode;
            options.channel = std::move(channel);
            return payload.Bind(workspace.donorValues, values,
                                Runtime::TransferTransport::Direct,
                                std::move(options));
        }
        /// Collective synchronous convenience. Preparation failures agree before
        /// payload communication. The caller owns workspace/output lifetimes and
        /// arranges new maps/plans after motion, deformation or redistribution.
        void Evaluate(const FVField &mean, const FVField &coefficients, DistributedSamplingWorkspace &workspace,
                      Runtime::Array<real> &values) const
        {
            EvaluateCoupled(DonorInputs(mean, coefficients), workspace, values);
        }
        /// Coupling-participant convenience. Pass an empty bundle when this rank
        /// has no donor-domain reconstruction; every rank still enters MPI.
        void EvaluateCoupled(const std::optional<DonorInputs> &input, DistributedSamplingWorkspace &workspace,
                             Runtime::Array<real> &values) const
        {
            _data->returnRoute.Context()->LocalStage([&]
                                                     { EvaluateDonors(input, workspace); });
            auto binding = BindResult(workspace, values, Runtime::TransferMode::Transient);
            binding.Begin({Device(), nullptr}).Wait();
        }
    };
}
