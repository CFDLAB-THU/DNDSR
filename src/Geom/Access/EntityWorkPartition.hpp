#pragma once

#include "Geom/Access/PublishedAdjacency.hpp"
#include <functional>

namespace DNDS::Geom
{
    /// Rank-local classification of owned output rows by explicit adjacency
    /// paths or complete explicit input rows. Construction never fetches remote
    /// connectivity or infers the operator's dependency stencil.
    /// Every path's terminal input must exist in its canonical mapping; missing
    /// intermediate adjacency rows are errors. Adjacency-path boundary sentinels
    /// are skipped. Completeness of supplied published adjacency rows is a producer
    /// contract, not inferred from row length. This does not certify kernel I/O,
    /// BC readiness or whether an owned row is an active MPI send source.
    class EntityWorkPartition
    {
        struct Data
        {
            EntitySpace outputs;
            Runtime::VersionStamp stamp;
            std::vector<EntitySpace> inputs;
            std::shared_ptr<const void> retainedState;
            std::function<void()> validateRetained;
            std::vector<index> core, dependent;
            Data(EntitySpace space, Runtime::VersionStamp version)
                : outputs(std::move(space)), stamp(std::move(version)) {}
        };
        std::shared_ptr<const Data> _data;
        explicit EntityWorkPartition(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        /// Complete local input indices for each owned output, in this input
        /// family's retained order. Duplicate inputs are allowed and idempotent.
        /// Boundary/absent sentinels are not inputs and must be removed upstream.
        struct DependencyRows
        {
            EntitySpace inputs;
            std::vector<std::vector<index>> rows;
        };

        /// Classify actual operator dependencies without requiring an
        /// UnstructuredMesh. Each input family must share the output mesh domain;
        /// sibling families may have different kinds and ownership. Every row
        /// must include all inputs read by that operator, including wider closure
        /// when required. Face neighbors alone do not certify a node-star kernel.
        ///
        /// This is rank-local CPU setup, including empty ranks, with no MPI or
        /// remote fetch. The caller coordinates setup failures if needed. It
        /// retains immutable dependency state and supplies a local validator for
        /// its publication/generations. Dependency rows are consumed only here;
        /// retained storage is O(owned outputs + input families), excluding the
        /// caller-owned publication. Empty dependencies make every output core.
        static EntityWorkPartition Build(EntitySpace outputs, const std::vector<DependencyRows> &dependencies,
                                         std::shared_ptr<const void> retainedState, std::function<void()> validateRetained)
        {
            outputs.Validate();
            DNDS_check_throw_info(retainedState && validateRetained,
                                  "explicit work partition requires retained dependency state and validation");
            validateRetained();
            auto result = std::make_shared<Data>(outputs, outputs.Stamp());
            result->retainedState = std::move(retainedState);
            result->validateRetained = std::move(validateRetained);
            result->inputs.reserve(dependencies.size());
            for (const auto &dependency : dependencies)
            {
                dependency.inputs.Validate();
                DNDS_check_throw_info(dependency.inputs.MeshIdentity() == outputs.MeshIdentity(),
                                      "work partition input belongs to another mesh domain");
                DNDS_check_throw_info(dependency.rows.size() == size_t(outputs.NumOwned()),
                                      "work partition requires one dependency row per owned output");
                result->inputs.push_back(dependency.inputs);
            }
            result->core.reserve(size_t(outputs.NumOwned()));
            result->dependent.reserve(size_t(outputs.NumOwned() / 10));
            for (index row = 0; row < outputs.NumOwned(); ++row)
            {
                bool core = true;
                for (const auto &dependency : dependencies)
                    for (const auto input : dependency.rows[size_t(row)])
                    {
                        DNDS_check_throw_info(input >= 0 && input < dependency.inputs.NumLocal(),
                                              "work partition input is outside its retained local mapping");
                        if (input >= dependency.inputs.NumOwned())
                            core = false;
                    }
                (core ? result->core : result->dependent).push_back(row);
            }
            EntityWorkPartition partition(std::move(result));
            partition.Validate();
            return partition;
        }

        /// All paths start at outputKind. Empty dependency lists mean every
        /// output is core. An individual path must contain at least one hop.
        /// Generation checks occur at acquisition/Validate, not in a hot loop.
        static EntityWorkPartition Build(UnstructuredMesh &mesh, EntityKind outputKind,
                                         const std::vector<std::vector<AdjacencyDescriptor>> &paths)
        {
            auto lease = mesh.versions.Read();
            auto result = std::make_shared<Data>(mesh.Entities(outputKind),
                                                 mesh.versions.Stamp(Runtime::Change::Topology | Runtime::Change::Distribution |
                                                                     Runtime::Change::Layout | Runtime::Change::Interface));
            using Read = std::shared_ptr<MeshAdjacencyRead>;
            std::vector<std::vector<Read>> dependencies;
            for (const auto &path : paths)
            {
                DNDS_check_throw_info(!path.empty(), "work partition dependency path is empty");
                auto source = result->outputs;
                std::vector<Read> reads;
                for (const auto &descriptor : path)
                {
                    auto read = std::make_shared<MeshAdjacencyRead>(ReadPublishedAdjacency(mesh, descriptor));
                    DNDS_check_throw_info(read->Source().SameOrder(source), "work partition dependency source order differs");
                    source = read->Target();
                    reads.push_back(std::move(read));
                }
                dependencies.push_back(std::move(reads));
            }
            result->core.reserve(size_t(result->outputs.NumOwned()));
            result->dependent.reserve(size_t(result->outputs.NumOwned() / 10));
            std::vector<index> frontier, next;
            for (index iRow = 0; iRow < result->outputs.NumOwned(); ++iRow)
            {
                bool core = true;
                for (const auto &path : dependencies)
                {
                    frontier.assign(1, iRow);
                    for (index iHop = 0; iHop < index(path.size()); ++iHop)
                    {
                        const auto &read = *path[iHop];
                        next.clear();
                        for (auto source : frontier)
                        {
                            DNDS_check_throw_info(source >= 0 && source < read.RowCount(),
                                                  "work partition is missing an intermediate adjacency row");
                            for (index slot = 0; slot < read.RowSize(source); ++slot)
                            {
                                const auto entry = read.ReadEntry(source, size_t(slot));
                                if (entry.absent)
                                    continue;
                                DNDS_check_throw_info(!entry.unavailable, "work partition requires complete input ghost mapping");
                                const auto local = read.Target().GlobalToLocal(entry.global);
                                DNDS_check_throw_info(local, "work partition input is absent from target mapping");
                                next.push_back(*local);
                                if (iHop + 1 == path.size() && *local >= read.Target().NumOwned())
                                    core = false;
                            }
                        }
                        std::sort(next.begin(), next.end());
                        next.erase(std::unique(next.begin(), next.end()), next.end());
                        frontier.swap(next);
                    }
                }
                (core ? result->core : result->dependent).push_back(iRow);
            }
            return EntityWorkPartition(std::move(result));
        }

        /// Standard conservative cell split matching the node-star halo policy.
        static EntityWorkPartition CellNodeCell(UnstructuredMesh &mesh)
        {
            return Build(mesh, EntityKind::Cell, {{Adj::Cell2Cell}});
        }
        void Validate() const
        {
            DNDS_check_throw_info(_data, "work partition was moved");
            _data->stamp.Validate();
            _data->outputs.Validate();
            for (const auto &input : _data->inputs)
                input.Validate();
            if (_data->validateRetained)
                _data->validateRetained();
        }
        /// Same counts are insufficient: consumers must use the retained order.
        void ValidateFor(const EntitySpace &outputs) const
        {
            Validate();
            DNDS_check_throw_info(_data->outputs.SameOrder(outputs), "work partition output order differs");
        }
        const EntitySpace &Outputs() const { return _data->outputs; }
        /// Borrow lists only after Validate, and retain normal mesh/input leases
        /// through execution. A cached partition does not block mesh mutation.
        const std::vector<index> &Core() const { return _data->core; }
        const std::vector<index> &HaloDependent() const { return _data->dependent; }
    };
}
