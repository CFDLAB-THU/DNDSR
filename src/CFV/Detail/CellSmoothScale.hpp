#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "CFV/Detail/CartesianMetricPreparation.hpp"

namespace DNDS::CFV::Detail
{
    /// Local marking only. The caller publishes the ghost flags on its
    /// cell route before wall-distance interpolation can read this pair.
    Runtime::ArrayPair<uint8_t> MarkFirstLayer(Geom::UnstructuredMesh &mesh, const std::function<bool(int)> &isWallZone);

    /// Unpublished unstructured metrics owned exclusively by setup.
    /// Keep the mutable data private until halos, factors and wall samples are ready.
    /// Reused or migrated plans already contain their factors.
    class CellSmoothScalePreparation final
    {
        friend class CartesianMetricPreparation;
        friend class DNDS::CFV::FiniteVolumePlan;
        struct Batch;
        ssp<Geom::UnstructuredMesh> _mesh;
        FiniteVolumeMetricOptions _options;
        OptionalRef<DerivedDataTransfer> _transition;
        OptionalRef<const FiniteVolumePlan> _import;
        OptionalRef<real> _seconds = nullptr;
        std::shared_ptr<FiniteVolumeData> _data;
        bool _ready = false;
        void AfterImport(OptionalRef<ParentColumns> columns);

    public:
        /// Describe the local input only. No communicator action or metric
        /// evaluation occurs until Finalize admits all participating groups.
        CellSmoothScalePreparation(ssp<Geom::UnstructuredMesh> mesh, FiniteVolumeMetricOptions options,
                                   OptionalRef<real> seconds = nullptr);
        /// Rebuild locally or register the accepted source rows for import.
        /// Members agree before entering the destination provider. The transfer
        /// and optional timing accumulator must live through Finalize.
        CellSmoothScalePreparation(const FiniteVolumePlan &source, DerivedDataTransfer &transfer,
                                   OptionalRef<real> seconds = nullptr, bool importOwned = false);
        CellSmoothScalePreparation(CellSmoothScalePreparation &&) = default;
        CellSmoothScalePreparation &operator=(CellSmoothScalePreparation &&) = default;

        /// All control ranks enter with the same ordered slots. Nonmembers
        /// leave a slot empty. Members with zero cells still supply a plan.
        /// Returns false on every rank if there were no candidates anywhere.
        static bool Finalize(const Runtime::CommunicationContext &control, Runtime::EagerEngine &engine,
                             const Runtime::ExecutionStream &communication,
                             std::vector<std::optional<CellSmoothScalePreparation>> &slots);
        FiniteVolumePlan Release() &&;

        /// One policy and one numerical route admission cover both mesh
        /// kinds. Each control rank supplies the same slot ordering. A slot
        /// may contain one source or be absent on this rank. An entirely
        /// unused input family may be empty. Timers and sources are borrowed
        /// until completion. Results are returned only after the last halo.
        static std::vector<std::optional<FiniteVolumePlan>> BuildMixed(
            const Runtime::CommunicationContext &control, Runtime::EagerEngine &engine,
            const Runtime::ExecutionStream &communication,
            std::vector<std::optional<CellSmoothScalePreparation>> slots,
            std::vector<std::optional<CartesianMetricPreparation::Input>> trees);

        /// Host setup before a rank execution owner exists. Only a batch
        /// requiring halo payloads acquires a temporary control and stream.
        static std::vector<std::optional<FiniteVolumePlan>> BuildMixed(
            const MPIInfo &control, std::vector<std::optional<CellSmoothScalePreparation>> slots,
            std::vector<std::optional<CartesianMetricPreparation::Input>> trees);
    };
}
