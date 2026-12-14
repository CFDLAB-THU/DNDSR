#include "OversetResume.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"

namespace DNDS::Cauchy
{
    namespace O = Geom::TreeOverset;
    namespace R = Runtime;

    Json OversetPartitionRecord(const O::PartitionPolicy &p)
    {
        return {{"loadEnabled", p.loadEnabled}, {"localityEnabled", p.localityEnabled}, {"hardLoad", p.hardLoad}, {"hardLocality", p.hardLocality}, {"loadTolerance", p.loadTolerance}, {"localityTolerance", p.localityTolerance}, {"triggerFraction", p.triggerFraction}, {"minimumRelativeBenefit", p.minimumRelativeBenefit}, {"cadence", p.cadence}, {"cooldown", p.cooldown}, {"maximumMovedEntities", p.maximumMovedEntities}};
    }

    O::PartitionPolicy ReadOversetPartition(const Json &j)
    {
        O::PartitionPolicy p;
        j.at("loadEnabled").get_to(p.loadEnabled);
        j.at("localityEnabled").get_to(p.localityEnabled);
        j.at("hardLoad").get_to(p.hardLoad);
        j.at("hardLocality").get_to(p.hardLocality);
        j.at("loadTolerance").get_to(p.loadTolerance);
        j.at("localityTolerance").get_to(p.localityTolerance);
        j.at("triggerFraction").get_to(p.triggerFraction);
        j.at("minimumRelativeBenefit").get_to(p.minimumRelativeBenefit);
        j.at("cadence").get_to(p.cadence);
        j.at("cooldown").get_to(p.cooldown);
        j.at("maximumMovedEntities").get_to(p.maximumMovedEntities);
        p.Validate();
        return p;
    }

    template <int dim>
    typename O::Assembly<dim>::AcceptedMask OversetResume::Join(
        const std::vector<index> &ids, const O::SpatialOverlay<dim> &overlay, bool age) const
    {
        const auto &tree = overlay.Tree();
        const auto &context = tree.Context();
        const auto &owned = overlay.Owned();
        typename O::Assembly<dim>::AcceptedMask result;
        result.foreground.resize(owned.size());
        result.background.resize(tree.OwnedCount());
        if (age)
            result.age.resize(tree.OwnedCount());
        std::vector<std::vector<size_t>> slots(ids.size() - 1);
        for (size_t i = 0; i < owned.size(); ++i)
            if (owned[i].role != O::MaterialRole::Solid)
                slots.at(owned[i].body).push_back(i);
        const Geom::DyadicTree::SfcCodec<dim> morton(tree.Topology().Height(), Geom::DyadicTree::SfcOrdering::Morton);
        for (size_t d = 0; d < ids.size(); ++d)
        {
            const auto &shard = domains.at(ids[d]);
            const bool bg = d + 1 == ids.size();
            const index n = bg ? tree.OwnedCount() : index(slots[d].size());
            R::Array<index> targets(R::RowLayout::Dense(n, 1)), received(R::RowLayout::Dense(n, 2));
            context->LocalStage([&]
                                {
                auto write=targets.Write();
                for (index row=0;row<n;++row)
                    write.View()(row,0)=bg ? index(morton.Interval(tree.OwnedNode(row)).begin)
                                          : owned[slots[d][row]].persistentId; });
            const R::Array<index> sourceIds = shard ? shard->ids : R::Array<index>(R::RowLayout::Dense(0, 1));
            const R::Array<index> flags = shard ? shard->flags : R::Array<index>(R::RowLayout::Dense(0, 2));
            const auto route = R::BuildRowTransferById(context, sourceIds, targets, true);
            R::PayloadPlan(route, flags.Layout(), received.Layout(), R::ElementSchema::For<index>())
                .Bind(flags, received, R::TransferTransport::Direct, {R::TransferMode::Transient, context, 0})
                .Begin()
                .Wait();
            context->LocalStage([&]
                                {
                const auto read=received.Read();
                for (index row=0;row<n;++row)
                {
                    const auto value=read.View()(row,0);
                    DNDS_check_throw_info(value==0 || value==1,"invalid restored activity value");
                    if (bg)
                    {
                        result.background[row]=uint8_t(value);
                        if (age) result.age[row]=uint32_t(read.View()(row,1));
                    }
                    else result.foreground[slots[d][row]]=uint8_t(value);
                } });
        }
        return result;
    }

    template O::Assembly<2>::AcceptedMask OversetResume::Join(const std::vector<index> &, const O::SpatialOverlay<2> &, bool) const;
    template O::Assembly<3>::AcceptedMask OversetResume::Join(const std::vector<index> &, const O::SpatialOverlay<3> &, bool) const;
}
