#include "OversetResume.hpp"
#include "Geom/Setup/IdRowBatch.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"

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
        const MPIInfo control(context->Communicator());
        typename O::Assembly<dim>::AcceptedMask result;
        std::vector<std::vector<size_t>> slots;
        std::vector<Shard> targets;
        Shard empty;
        const auto source = [&](size_t d) -> const Shard &
        {
            const auto &shard = domains.at(ids[d]);
            return shard ? *shard : empty;
        };

        // The material overlay owns one namespace, including ranks with no
        // archive shard. Keep the domain slot distinct from the full ID.
        std::vector<std::optional<Geom::Setup::IdRowInput>> inputs;
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(!ids.empty(), "overset replay requires a background slot");
            std::vector<bool> seen(domains.size());
            for (auto id : ids)
            {
                DNDS_check_throw_info(id >= 0 && size_t(id) < domains.size() && !seen[id],
                                      "invalid or repeated overset replay domain");
                seen[id] = true;
            }
            slots.resize(ids.size() - 1);
            for (size_t i = 0; i < owned.size(); ++i)
                if (owned[i].role != O::MaterialRole::Solid)
                    slots.at(owned[i].body).push_back(i);

            const Geom::DyadicTree::SfcCodec<dim> morton(tree.Topology().Height(), Geom::DyadicTree::SfcOrdering::Morton);
            empty = {R::Array<index>(R::RowLayout::Dense(0, 1)), R::Array<index>(R::RowLayout::Dense(0, 2))};
            targets.resize(ids.size());
            inputs.resize(ids.size());
            for (size_t d = 0; d < ids.size(); ++d)
            {
                const bool bg = d + 1 == ids.size();
                const index n = bg ? tree.OwnedCount() : index(slots[d].size());
                auto &target = targets[d];
                target.ids = R::Array<index>(R::RowLayout::Dense(n, 1));
                target.flags = R::Array<index>(R::RowLayout::Dense(n, 2));
                auto write = target.ids.Write();
                const auto view = write.View<R::FixedRows<1, 1>>();
                for (index row = 0; row < n; ++row)
                    view(row, 0) = bg ? index(morton.Interval(tree.OwnedNode(row)).begin)
                                      : owned[slots[d][row]].persistentId;
                inputs[d].emplace(Geom::Setup::IdRowInput{context, source(d).ids, target.ids, true});
            } });

        const auto routes = Geom::Setup::BuildIdRows(control, context, inputs);
        R::FixedBindingBatch::Requests requests;
        MPI::LocalStage(control, [&]
                        {
            auto &fields = requests.emplace_back();
            fields.reserve(routes.size());
            for (size_t d = 0; d < routes.size(); ++d)
            {
                R::TransferOptions options;
                options.channel = "overset-restore/" + std::to_string(ids[d]) + (age ? "/age" : "/mask");
                fields.emplace_back(routes[d].value(), source(d).flags, targets[d].flags,
                                    R::TransferTransport::Direct, std::move(options));
            } });
        auto bindings = R::FixedBindingBatch::Prepare(control, requests);
        auto pending = R::TransferGroup(context, std::move(bindings.front())).Begin();
        for (auto &operation : pending)
            operation.Wait();

        // Assembly checks the configured lifetime and physical certificate.
        // Reject malformed archive values before narrowing to the mask types.
        MPI::LocalStage(control, [&]
                        {
            result.foreground.resize(owned.size());
            result.background.resize(tree.OwnedCount());
            if (age)
                result.age.resize(tree.OwnedCount());
            for (size_t d = 0; d < targets.size(); ++d)
            {
                const bool bg = d + 1 == targets.size();
                const auto read = targets[d].flags.Read();
                const auto values = read.View<R::FixedRows<2, 2>>();
                for (index row = 0; row < targets[d].flags.RowCount(); ++row)
                {
                    const auto value = values(row, 0);
                    DNDS_check_throw_info(value == 0 || value == 1, "invalid restored activity value");
                    if (bg)
                    {
                        result.background[row] = uint8_t(value);
                        if (age)
                        {
                            const auto elapsed = values(row, 1);
                            DNDS_check_throw_info(elapsed >= 0 && elapsed <= UINT32_MAX && bool(elapsed) == bool(value),
                                                  "invalid restored background lifetime");
                            result.age[row] = uint32_t(elapsed);
                        }
                    }
                    else
                        result.foreground[slots[d][row]] = uint8_t(value);
                }
            } });
        return result;
    }

    template O::Assembly<2>::AcceptedMask OversetResume::Join(const std::vector<index> &, const O::SpatialOverlay<2> &, bool) const;
    template O::Assembly<3>::AcceptedMask OversetResume::Join(const std::vector<index> &, const O::SpatialOverlay<3> &, bool) const;
}
