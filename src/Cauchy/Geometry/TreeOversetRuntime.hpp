#pragma once

#include "StaticTreeOverset.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "CFV/Transition/CellAverageTransfer.hpp"

namespace DNDS::Cauchy
{
    /// Collective accepted-boundary request. Size sources are local to the
    /// calling coupling rank and normally tighten the configured field.
    struct OversetUpdateRequest
    {
        std::optional<Geom::TreeOverset::BackgroundSizeUpdate> size;
        std::optional<Geom::TreeOverset::PartitionPolicy> partition;
        bool reconstruct = true;
        bool allowConstantFallback = true;
        /// Changed supports start with zero modes. On a bijection preserve
        /// the material warm guess and compatible limiter history.
        bool preserveWarmStart = true;
        /// Supply a second reconstruction/limiter pass using refreshed traces.
        bool refreshReconstruction = false;
        /// One simultaneous block Jacobi sweep on a cold VR publication.
        bool localRowSeed = false;
        /// Exercise the same startup gate with BDF1 for studies.
        bool verifyInitialRate = false;
        /// Explicit native override for a complete independent provider.
        bool replaceSizing = false;
    };

    /// Material regions follow the accepted clock. Empty preserves the
    /// static or externally supplied background.
    std::optional<CartesianMeshSettings> PosedBackgroundSizing(const SimulationConfig &, real time);
    std::optional<Geom::TreeOverset::BackgroundSizeUpdate> ResolveOversetSizing(
        const SimulationConfig &, real time, uint64_t version, const OversetUpdateRequest & = {}, bool legacy = false);

    using OversetSources = std::vector<std::optional<PreparedDomainGeometry>>;
    using OversetTransfer = std::variant<CFV::CellAverageTransferPlan<2>, CFV::CellAverageTransferPlan<3>>;

    /// One owner for the Geom manager and accepted active publication.
    /// Assembly always uses the same projection and directed interface path.
    /// The callback prepares unpublished numerical state before the last
    /// Geom vote. The caller then publishes by noexcept swaps.
    class TreeOversetRuntime
    {
    public:
        using PrepareConsumer = std::function<void(const std::vector<index> &, const OversetTransfer &,
                                                   OversetSources &&, std::vector<VolumeConnection> &&)>;
        virtual ~TreeOversetRuntime() = default;
        virtual real EndTime() const = 0;
        virtual Json Checkpoint(const SimulationConfig &, real time) const = 0;
        virtual std::vector<VolumeConnection> Routes(const SimulationConfig &, const DomainPlacement &, real time) const = 0;
        virtual void Update(const SimulationConfig &, const DomainPlacement &, const OversetUpdateRequest &,
                            OversetDiagnostics &, real acceptedTime, const PrepareConsumer &) = 0;
    };
}
