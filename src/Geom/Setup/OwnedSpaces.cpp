#include "OwnedSpaces.hpp"
#include "Geom/Setup/MeshCounts.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom
{
    namespace
    {
        constexpr auto families = size_t(EntityKind::NUM_KINDS);
        struct FamilySizes : Setup::MeshMember
        {
            const OwnedSpaces::Inventory &input;
            explicit FamilySizes(const OwnedSpaces::Inventory &in) : MeshMember(in.mpi), input(in) {}

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                DNDS_check_throw_info(!input.rows.empty(), "missing entity families");
                std::string description;
                for (const auto &[kind, count] : input.rows)
                {
                    DNDS_check_throw_info(size_t(kind) < families && count >= 0, "invalid entity family or count");
                    description += "/" + std::to_string(int(kind));
                }
                return description;
            }
        };
    }

    OwnedSpaces::RankRows OwnedSpaces::CaptureRows(const EntitySpace &space)
    {
        DNDS_check_throw_info(space._global, "missing captured entity numbering");
        // A detached image may outlive the source mesh and its communicator.
        // Its immutable lengths were checked when the space was constructed.
        return {space._mpi.rank, space._global->RLengths()};
    }

    DNDS_LOCAL_OPERATOR const std::vector<index> &OwnedSpaces::RankRows::WriterRows(int writerRank, int writerSize) const
    {
        DNDS_check_throw_info(rank == writerRank && lengths.size() == size_t(writerSize),
                              "native archive writer differs from the captured ownership");
        return lengths;
    }

    std::vector<std::map<EntityKind, EntitySpace>> OwnedSpaces::BuildFamilies(
        const MPIInfo &control, const std::vector<std::optional<Inventory>> &inputs)
    {
        Setup::MeshGroup<FamilySizes> batch(control, {}, inputs);
        const Setup::MeshCounts<families> counts(batch, [](const FamilySizes &lane)
                                                 {
            std::array<index, families> local{};
            for (const auto &[kind, rows] : lane.input.rows)
                local[size_t(kind)] = rows;
            return local; });
        std::vector<std::map<EntityKind, EntitySpace>> spaces;
        MPI::LocalStage(control, [&]
                        {
            spaces.resize(inputs.size());
            for (const FamilySizes &lane : batch.members)
            {
                const auto &mpi = lane.mpi;
                const auto identity = std::make_shared<const uint8_t>(0);
                Runtime::VersionTracker versions;
                for (const auto &[kind, owned] : lane.input.rows)
                {
                    auto global = std::make_shared<GlobalOffsetsMapping>();
                    auto &offsets = global->ROffsets();
                    auto &lengths = global->RLengths();
                    offsets.resize(size_t(mpi.size) + 1);
                    lengths.resize(mpi.size);
                    for (int r = 0; r < mpi.size; ++r)
                    {
                        lengths[r] = counts.Peer(lane, r)[size_t(kind)];
                        offsets[r + 1] = CheckedSize::Add(offsets[r], lengths[r]);
                    }
                    auto ghost = std::make_shared<OffsetAscendIndexMapping>(offsets[mpi.rank], owned, OffsetAscendIndexMapping::OwnedOnly{mpi.size});
                    EntitySpace space(kind, mpi, owned, 0, identity, versions.Stamp(), std::move(global), std::move(ghost), versions);
                    space._publishedMaps = true;
                    spaces[lane.slot].emplace(kind, std::move(space));
                }
            } });
        return spaces;
    }

    std::vector<std::optional<OwnedSpaces>> OwnedSpaces::Build(
        const MPIInfo &control, const std::vector<std::optional<Counts>> &inputs)
    {
        std::vector<std::optional<Inventory>> inventory;
        std::vector<std::optional<OwnedSpaces>> result;
        MPI::LocalStage(control, [&]
                        {
            inventory.resize(inputs.size());
            result.resize(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i)
                if (const auto &in = inputs[i])
                    inventory[i].emplace(Inventory{in->mpi, {{EntityKind::Node, in->nodes}, {EntityKind::Cell, in->cells}, {EntityKind::Bnd, in->boundaries}}}); });
        auto spaces = BuildFamilies(control, inventory);
        MPI::LocalStage(control, [&]
                        {
            for (size_t i = 0; i < inputs.size(); ++i)
                if (inputs[i])
                    result[i].emplace(OwnedSpaces{std::move(spaces[i].at(EntityKind::Node)), std::move(spaces[i].at(EntityKind::Cell)),
                                                  std::move(spaces[i].at(EntityKind::Bnd))}); });
        return result;
    }
}
