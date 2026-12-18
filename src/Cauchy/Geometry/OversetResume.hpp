#pragma once

#include "Cauchy/Config/SimulationConfig.hpp"
#include "Geom/TreeOverset/Assembly.hpp"
#include "Geom/TreeOverset/PartitionPolicy.hpp"

namespace DNDS::Cauchy
{
    /// Transient checkpoint shards. These are consumed during setup only,
    /// before rebuilding active faces or constructing numerical operators.
    struct OversetResume
    {
        struct Shard
        {
            Runtime::Array<index> ids, flags;
        };
        Json header;
        std::vector<std::optional<Shard>> domains;

        template <int dim>
        typename Geom::TreeOverset::Assembly<dim>::AcceptedMask Join(
            const std::vector<index> &ids, const Geom::TreeOverset::SpatialOverlay<dim> &overlay,
            bool age) const;
    };

    Json OversetPartitionRecord(const Geom::TreeOverset::PartitionPolicy &policy);
    Geom::TreeOverset::PartitionPolicy ReadOversetPartition(const Json &record);
}
