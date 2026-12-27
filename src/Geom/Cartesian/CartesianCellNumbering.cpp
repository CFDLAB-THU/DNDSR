#include "CartesianCellNumbering.hpp"
#include "Geom/Access/GeometryRows.hpp"
#include "Geom/TreeOverset/ActiveCellFaces.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionRows.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <algorithm>

namespace DNDS::Geom::Cartesian
{
    struct CartesianCellNumbering::State
    {
        EntitySpace leaves, cells;
        std::vector<index> cellToLeaf, leafToCell;
        explicit State(const EntitySpace &source) : leaves(source), cells(source) {}
    };

    CartesianCellNumbering::Input::Input(const TreeOverset::ActiveCellFaces &active)
        : leaves(active.Cells()), faces(&active) {}

    /// The leaf halo is authoritative in both directions. Send an owner ID
    /// (or absence) along each existing push, then filter exactly the same
    /// peer subsequences at both ends. A second ghost request is unnecessary.
    struct CartesianCellNumbering::Member : Setup::MeshMember
    {
        const Input &input;
        std::shared_ptr<State> state;
        std::shared_ptr<GlobalOffsetsMapping> global;
        std::shared_ptr<OffsetAscendIndexMapping> ghost;
        index owned = 0;
        std::vector<index> sendOffsets, sendRows, incoming;
        std::tuple<std::vector<Setup::PartitionColumn<index>>> payloads;
        Runtime::Array<index> replies;

        explicit Member(const Input &source) : MeshMember(source.leaves._mpi), input(source),
                                               state(std::make_shared<State>(source.leaves))
        {
            const auto &leaves = state->leaves;
            leaves.Validate();
            DNDS_check_throw_info(leaves.Kind() == EntityKind::Cell, "Cartesian numbering requires a cell space");
            if (input.faces)
            {
                input.faces->Validate();
                DNDS_check_throw_info(input.faces->GetDevice() == Runtime::Device::Host(),
                                      "Cartesian numbering requires host activity");
                owned = input.faces->NumActiveOwned();
            }
            else
            {
                DNDS_check_throw_info(input.support && input.support->size() == size_t(leaves.NumOwned()),
                                      "Cartesian support must cover each owned leaf");
                for (auto value : *input.support)
                {
                    DNDS_check_throw_info(value <= 1, "Cartesian support flags must be Boolean");
                    owned += value;
                }
            }
        }

        std::string Describe() const { return input.faces ? "active faces" : "support"; }

        DNDS_LOCAL_OPERATOR void Prepare(const std::vector<index> &counts, size_t stride)
        {
            const auto &leaves = state->leaves;
            global = std::make_shared<GlobalOffsetsMapping>();
            auto &offsets = global->ROffsets();
            auto &lengths = global->RLengths();
            offsets.push_back(0);
            for (int peer : controlRanks)
            {
                const auto count = counts.at(size_t(peer) * stride + slot);
                lengths.push_back(count);
                offsets.push_back(CheckedSize::Add(offsets.back(), count));
            }
            if (global->globalSize() == leaves.NumGlobal())
                return;
            const auto first = offsets[mpi.rank];
            ghost = std::make_shared<OffsetAscendIndexMapping>(first, owned, OffsetAscendIndexMapping::OwnedOnly{mpi.size});
            state->leafToCell.assign(size_t(leaves.NumLocal()), UnInitIndex);
            state->cellToLeaf.reserve(size_t(owned + leaves.NumGhost()));
            const auto append = [&](index leaf)
            {
                state->leafToCell[size_t(leaf)] = index(state->cellToLeaf.size());
                state->cellToLeaf.push_back(leaf);
            };
            if (input.faces)
            {
                const auto read = input.faces->AcquireRead();
                const auto flags = read.HostView();
                for (index leaf = 0; leaf < leaves.NumOwned(); ++leaf)
                    if (flags.IsActive(leaf))
                        append(leaf);
            }
            else
                for (index leaf = 0; leaf < leaves.NumOwned(); ++leaf)
                    if ((*input.support)[size_t(leaf)])
                        append(leaf);
            DNDS_check_throw_info(index(state->cellToLeaf.size()) == owned, "Cartesian support changed during numbering");

            const auto &route = *leaves._ghostMap;
            sendOffsets.assign(route.pushIndexStarts.begin(), route.pushIndexStarts.end());
            incoming.assign(route.ghostStart.begin(), route.ghostStart.end());
            if (!sendOffsets.back() && !incoming.back())
                return;
            const auto base = leaves._global->ROffsets()[mpi.rank];
            sendRows.reserve(route.pushingIndexGlobal.size());
            // Pack only the requested owner rows. A rank without any local
            // receives may still be the sole supplier of another rank's halo.
            Runtime::Array<index> ids(Runtime::RowLayout::Dense(route.pushingIndexGlobal.size(), 1));
            auto write = ids.Write();
            const auto rows = write.View<Runtime::FixedRows<1, 1>>();
            for (int peer = 0; peer < mpi.size; ++peer)
            {
                for (index j = sendOffsets[peer]; j < sendOffsets[peer + 1]; ++j)
                {
                    sendRows.push_back(j);
                    const auto cell = state->leafToCell.at(size_t(route.pushingIndexGlobal[size_t(j)] - base));
                    rows(j, 0) = cell == UnInitIndex ? UnInitIndex : first + cell;
                    if (cell != UnInitIndex)
                        ghost->pushingIndexGlobal.push_back(first + cell);
                }
                ghost->pushIndexStarts[peer + 1] = CheckedSize::Cast<int>(ghost->pushingIndexGlobal.size());
                ghost->pushIndexSizes[peer] = ghost->pushIndexStarts[peer + 1] - ghost->pushIndexStarts[peer];
            }
            std::get<0>(payloads).push_back({ids, replies, sendOffsets, sendRows, incoming});
        }

        DNDS_LOCAL_OPERATOR void Publish(const std::vector<index> &, size_t)
        {
            if (!ghost)
                return;
            const auto &leaves = state->leaves;
            const auto &offsets = global->ROffsets();
            if (leaves.NumGhost())
            {
                DNDS_check_throw_info(index(replies.RowCount()) == leaves.NumGhost(), "Cartesian ID halo size changed");
                const auto read = replies.Read();
                const auto rows = ReadGeometryRows<1>(read);
                for (int peer = 0; peer < mpi.size; ++peer)
                {
                    for (index i = incoming[peer]; i < incoming[peer + 1]; ++i)
                    {
                        const auto id = rows(i, 0);
                        if (id == UnInitIndex)
                            continue;
                        DNDS_check_throw_info(id >= offsets[peer] && id < offsets[peer + 1] &&
                                                  (ghost->ghostIndex.empty() || ghost->ghostIndex.back() < id),
                                              "Cartesian compact ghost order or ownership changed");
                        const auto leaf = leaves.NumOwned() + i;
                        state->leafToCell[size_t(leaf)] = index(state->cellToLeaf.size());
                        state->cellToLeaf.push_back(leaf);
                        ghost->ghostIndex.push_back(id);
                    }
                    ghost->ghostStart[peer + 1] = CheckedSize::Cast<int>(ghost->ghostIndex.size());
                    ghost->ghostSizes[peer] = ghost->ghostStart[peer + 1] - ghost->ghostStart[peer];
                }
            }
            EntitySpace cells(EntityKind::Cell, mpi, owned, index(ghost->ghostIndex.size()), leaves._identity,
                              leaves._stamp, global, ghost, leaves._versions);
            cells._publishedMaps = true;
            cells._communication = leaves._communication;
            state->cells = std::move(cells);
        }
    };

    std::vector<std::optional<CartesianCellNumbering>> CartesianCellNumbering::BuildBatch(
        const MPIInfo &control, const std::vector<std::optional<Input>> &slots,
        std::shared_ptr<Runtime::CommunicationContext> context)
    {
        Setup::MeshGroup<Member> batch(control, std::move(context), slots);
        if (slots.empty())
            return {};
        std::vector<index> local, counts;
        std::vector<std::optional<CartesianCellNumbering>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(slots.size());
            local.resize(slots.size());
            counts.resize(CheckedSize::Multiply(slots.size(), size_t(control.size)));
            for (Member &member : batch.members)
            {
                local[member.slot] = member.owned;
                results[member.slot].emplace(CartesianCellNumbering(member.state));
            } });
        DNDS_check_throw_info(MPI::Allgather(local.data(), int(local.size()), DNDS_MPI_INDEX, counts.data(),
                                             int(local.size()), DNDS_MPI_INDEX, control.comm) == MPI_SUCCESS,
                              "Cartesian support counts failed");
        using Ids = Setup::MeshPhase<&Member::Prepare, Setup::PayloadRound<index>, &Member::Publish>;
        Setup::RunMeshPhases<Ids>(batch, counts, slots.size());
        return results;
    }

    CartesianCellNumbering CartesianCellNumbering::Build(const TreeOverset::ActiveCellFaces &faces)
    {
        const auto &leaves = faces.Cells();
        auto result = BuildBatch(leaves._mpi, {Input(faces)}, leaves.Communication());
        return std::move(*result.front());
    }

    CartesianCellNumbering CartesianCellNumbering::Build(const EntitySpace &leaves, const std::vector<uint8_t> &support)
    {
        auto result = BuildBatch(leaves._mpi, {Input(leaves, support)}, leaves.Communication());
        return std::move(*result.front());
    }

    const EntitySpace &CartesianCellNumbering::Cells() const { return _state->cells; }
    const EntitySpace &CartesianCellNumbering::Leaves() const { return _state->leaves; }
    bool CartesianCellNumbering::IsIdentity() const { return _state->cells.NumGlobal() == _state->leaves.NumGlobal(); }

    index CartesianCellNumbering::CellToLeaf(index cell) const
    {
        DNDS_check_throw_info(cell >= 0 && cell < Cells().NumLocal(), "Cartesian cell outside numerical support");
        return IsIdentity() ? cell : _state->cellToLeaf[size_t(cell)];
    }

    index CartesianCellNumbering::LeafToCell(index leaf) const
    {
        DNDS_check_throw_info(leaf >= 0 && leaf < Leaves().NumLocal(), "Cartesian leaf outside material closure");
        return IsIdentity() ? leaf : _state->leafToCell[size_t(leaf)];
    }
}
