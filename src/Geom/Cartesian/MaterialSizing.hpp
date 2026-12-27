#pragma once
#include "DistributedSizeField.hpp"
#include "SourceMotion.hpp"
#include "CartesianMeshSettings.hpp"

namespace DNDS::Geom::Cartesian
{
    struct MaterialSizeInput
    {
        UnstructuredMesh &mesh;
        std::string metric;
        int passes = 0;
        const EntityField<real> *supplied = nullptr;
    };

    /// One synchronous neighbor sweep for all unfinished meshes. The
    /// controller reuses its halo binding until the active slot set changes.
    std::vector<ssp<EntityField<real>>> PrepareMaterialSizes(
        const ssp<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<MaterialSizeInput>> &inputs);

    /// Pure local extraction. The controller agrees on any failed source
    /// before using the combined support in a distributed query.
    void AppendLocalSizeContributions(std::vector<SizeContribution> &owned, UnstructuredMesh &mesh,
                                      const MeshSizeSource &source);

    /// Same material field for passive sources and fitted foreground meshes.
    /// A supplied scalar replaces the metric before smoothing.
    ssp<EntityField<real>> PrepareMaterialSize(UnstructuredMesh &mesh, const std::string &metric,
                                               int averageMinPasses, const EntityField<real> *supplied = nullptr);

    void ConfigureConstruction(SizeUpdateSettings &target, const CartesianInput::CartesianMeshSettings &input);

    /// Rank-zero trace of globally agreed decisions, enabled by the
    /// Cartesian setup profile. No collective or solver-side logging policy.
    void ReportConstruction(const char *phase, const CartesianInput::CartesianMeshSettings &input,
                            const SizeUpdateCounters &counters, int rank);

    class PreparedMeshSizing
    {
        struct Entry
        {
            CartesianInput::CartesianMeshSourceSettings settings;
            ssp<UnstructuredMesh> mesh;
            ssp<const UnstructuredMeshState> state;
            ssp<EntityField<real>> sizes;
            real radius = 0;
        };
        std::vector<Entry> _entries;
        std::string _revision;
        PreparedMeshSizing() = default;
        struct Member;

    public:
        PreparedMeshSizing(int dim, const CartesianInput::CartesianMeshSettings &settings,
                           const ssp<Runtime::CommunicationContext> &context);
        struct Input
        {
            int dimension;
            const CartesianInput::CartesianMeshSettings &settings;
            ssp<Runtime::CommunicationContext> context;
        };

        /// Flatten source lists into canonical (tree,source) order. Ghost
        /// assembly, synchronous smoothing and revision summaries span
        /// all memberships, including ranks without local sources.
        static std::vector<ssp<PreparedMeshSizing>> PrepareBatch(
            const ssp<Runtime::CommunicationContext> &control, const std::vector<std::optional<Input>> &inputs);
        const std::string &Revision() const { return _revision; }
        /// Resolve externally supplied pose callbacks before entering
        /// the checked material geometry operator.
        std::vector<SourcePose> ResolvePoses(const SourceMotion &motion) const;
        std::vector<SizeContribution> PosedContributions(const std::vector<SourcePose> &poses) const;
        std::vector<SizeContribution> LocalContributions(const SourceMotion &motion = {}) const;
        std::vector<SizeContribution> Contributions(const SourceMotion &motion = {}) const;
    };
}
