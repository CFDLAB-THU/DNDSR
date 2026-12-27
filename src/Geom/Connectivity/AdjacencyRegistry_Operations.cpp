#include "DNDS/Core/Algorithm.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Connectivity/ConnectivityComposeRows.hpp"
#include <algorithm>
#include <limits>
#include <type_traits>

namespace DNDS::Geom
{
    static Runtime::Array<index> BuildNativeRows(const std::vector<std::vector<index>> &rows)
    {
        return Runtime::BuildArrayRows<index>(rows.size(), [&](size_t row)
                                              { return rows[row].size(); }, [&](size_t row, Runtime::RowSpan<index> target)
                                              {
            if (!rows[row].empty())
                std::copy(rows[row].begin(), rows[row].end(), target.data()); });
    }

    MeshAdjacency AdjacencyRegistry::ComposeFiltered(const MeshAdjacencyRead &AB, const MeshAdjacencyRead &BC,
                                                     const AdjacencyDescriptor &resultKind,
                                                     const std::function<bool(index, index, int)> &predicate,
                                                     const std::function<bool(index, index, const std::vector<index> &)> &matchExtra)
    {
        AB.Validate();
        BC.Validate();
        DNDS_check_throw_info(AB.Target().SameOrder(BC.Source()), "composition intermediate entity/map order mismatch");
        DNDS_check_throw_info(bool(predicate), "composition predicate is missing");
        resultKind.Validate();
        DNDS_check_throw_info(!resultKind.IsLegacy() && resultKind == AdjacencyDescriptor::Composition(AB.Kind(), BC.Kind(),
                                                                                                       resultKind.selection, resultKind.removeSelf, resultKind.semanticName, resultKind.semanticVersion, resultKind.periodic),
                              "composition output descriptor differs from its input definitions");
        DNDS_check_throw_info(!resultKind.removeSelf || AB.Source().SameOrder(BC.Target()),
                              "removeSelf requires identical source and final target spaces");
        DNDS_check_throw_info(resultKind.selection == RelationSelection::Any || resultKind.selection == RelationSelection::All ||
                                  resultKind.selection == RelationSelection::Custom || resultKind.selection == RelationSelection::Exact,
                              "composition requires an any/all/custom/exact selection");
        DNDS_check_throw_info(!matchExtra || resultKind.selection == RelationSelection::Custom || resultKind.selection == RelationSelection::Exact,
                              "additional matching requires a named custom/exact selection");
        DNDS_check_throw_info(resultKind.periodic != RelationPeriodicPolicy::FrameMatched || bool(matchExtra),
                              "frame-matched selection requires an explicit periodic matcher");
        DNDS_check_throw_info(resultKind.selection != RelationSelection::Exact || bool(matchExtra),
                              "exact selection requires an explicit incidence/frame matcher");
        auto unique = [](std::vector<index> entries)
        {
            DNDS::SortUniqueRemove(entries, UnInitIndex);
            return entries;
        };
        // Node support is revisited by every incident cell. Normalize each
        // retained row once instead of allocating/sorting it at every hop.
        // These caches scale with local owned/appended rows, never global size.
        std::vector<std::vector<index>> sourceRows(size_t(AB.NumOwned())), intermediateRows(size_t(BC.RowCount()));
        OMP::ForSetupRows(0, AB.NumOwned(), [&](index iRow)
                          { sourceRows[size_t(iRow)] = unique(AB.GlobalRow(iRow)); });
        OMP::ForSetupRows(0, BC.RowCount(), [&](index iRow)
                          { intermediateRows[size_t(iRow)] = unique(BC.GlobalRow(iRow)); });
        auto selected = [&](index a, index c, int count)
        {
            if (resultKind.removeSelf && a == c)
                return false;
            if (resultKind.selection == RelationSelection::Any)
                return count >= 1;
            if (resultKind.selection == RelationSelection::All)
            {
                const auto local = AB.Source().GlobalToLocalPinned(a);
                DNDS_check_throw_info(local, "composition source row is unavailable");
                return count == int(sourceRows[size_t(*local)].size());
            }
            return predicate(a, c, count);
        };
        std::vector<std::vector<index>> rows(size_t(AB.NumOwned()));
        ConnectivityRows::Compose(AB.NumOwned(), [&](index row) -> const std::vector<index> &
                                  { return sourceRows[size_t(row)]; }, [&](index row) -> const std::vector<index> &
                                  { return intermediateRows[size_t(row)]; }, [&](index global)
                                  {
                auto row = BC.Source().GlobalToLocalPinned(global);
                DNDS_check_throw_info(row && *row < BC.RowCount(), "composition intermediate row is unavailable; transfer it explicitly");
                return *row; }, [&](index row)
                                  { return AB.Source().LocalToGlobalPinned(row); }, selected, [&](index row, const std::vector<index> &entries)
                                  { rows[size_t(row)] = entries; }, matchExtra, !matchExtra && (resultKind.selection == RelationSelection::Any || resultKind.selection == RelationSelection::All));
        return MeshAdjacency(resultKind, AB.Source(), BC.Target(),
                             BuildNativeRows(rows));
    }

    MeshAdjacency AdjacencyRegistry::Compose(const MeshAdjacencyRead &AB, const MeshAdjacencyRead &BC, bool removeSelf)
    {
        DNDS_check_throw_info(!removeSelf || AB.Source().SameOrder(BC.Target()),
                              "removeSelf requires identical source and final target spaces");
        return ComposeFiltered(AB, BC, AdjacencyDescriptor::Composition(AB.Kind(), BC.Kind(), RelationSelection::Any, removeSelf),
                               SharedCountPredicate{1, removeSelf});
    }

    MeshAdjacency AdjacencyRegistry::ComposeAll(const MeshAdjacencyRead &AB, const MeshAdjacencyRead &BC, bool removeSelf)
    {
        return ComposeFiltered(AB, BC, AdjacencyDescriptor::Composition(AB.Kind(), BC.Kind(), RelationSelection::All, removeSelf),
                               SharedCountPredicate{1, removeSelf});
    }

    /// Local incidence inversion. The target owner receives only nonlocal
    /// contributions. Retained reads pin both numberings for the whole round.
    struct AdjacencyRegistry::Inversion : Setup::MeshMember
    {
        const MeshAdjacencyRead &cone;
        std::vector<std::vector<index>> support;
        std::vector<Setup::MeshRecord> outgoing, received;
        std::optional<MeshAdjacency> result;

        explicit Inversion(const InverseInput &input) : MeshMember(input.mpi), cone(input.cone) {}

        std::string Describe() const
        {
            cone.Validate();
            cone.CheckCommunicator(mpi.comm);
            return cone.Kind().Signature() + "/" + std::to_string(cone.Source().ChecksCollectivePreflight());
        }

        DNDS_LOCAL_OPERATOR void Prepare()
        {
            support.resize(size_t(cone.Target().NumOwned()));
            const auto &target = cone.Target();
            const auto first = target._global->ROffsets()[mpi.rank];
            for (index row = 0; row < cone.NumOwned(); ++row)
            {
                const auto source = cone.Source().LocalToGlobalPinned(row);
                for (size_t j = 0; j < cone.RowSize(row); ++j)
                {
                    const auto entry = cone.ReadEntry(row, j);
                    if (entry.absent)
                        continue;
                    if (entry.global >= first && entry.global - first < target.NumOwned())
                        support[size_t(entry.global - first)].push_back(source);
                    else
                    {
                        int rank = -1;
                        index local = -1;
                        DNDS_check_throw_info(target._global->search(entry.global, rank, local),
                                              "inverse target is outside its entity space");
                        outgoing.push_back({rank, local, source});
                    }
                }
            }
        }

        DNDS_LOCAL_OPERATOR void Finish()
        {
            const auto &offsets = cone.Source()._global->ROffsets();
            for (const auto &[peer, row, global] : received)
            {
                DNDS_check_throw_info(row >= 0 && size_t(row) < support.size() &&
                                          global >= offsets[peer] && global < offsets[peer + 1],
                                      "invalid inverse contribution");
                support[size_t(row)].push_back(global);
            }
            OMP::ForSetupRows(0, index(support.size()), [&](index row)
                              { DNDS::SortUnique(support[size_t(row)]); });
            result.emplace(cone.Kind().Inverted(), cone.Target(), cone.Source(), BuildNativeRows(support));
        }
    };

    std::vector<std::optional<MeshAdjacency>> AdjacencyRegistry::InverseBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<InverseInput>> &inputs)
    {
        Setup::MeshGroup<Inversion> batch(control, context, inputs);
        using Invert = Setup::MeshPhase<&Inversion::Prepare, Setup::MeshRecords<Inversion>, &Inversion::Finish>;
        Setup::RunMeshPhases<Invert>(batch);
        std::vector<std::optional<MeshAdjacency>> result;
        MPI::LocalStage(control, [&]
                        {
            result.resize(inputs.size());
            for (Inversion &lane : batch.members)
                result[lane.slot] = std::move(lane.result); });
        return result;
    }

    MeshAdjacency AdjacencyRegistry::Inverse(const MeshAdjacencyRead &cone, const MPIInfo &mpi)
    {
        auto rows = InverseBatch(mpi, cone.Source().Communication(), {InverseInput{cone, mpi}});
        return std::move(*rows.front());
    }
}
