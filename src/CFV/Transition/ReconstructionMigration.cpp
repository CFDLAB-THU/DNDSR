#include "CFV/Transition/ReconstructionMigration.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Detail/ReconstructionData.hpp"
#include "Geom/Quadratures/Quadrature.hpp"

namespace DNDS::CFV
{
    namespace R = Runtime;
    namespace
    {
        struct ChildRows
        {
            std::vector<index> prefix{0};
            std::vector<std::array<index, 2>> keys;
        };
        ChildRows Children(const FiniteVolumePlan &plan, bool boundary, int intOrder)
        {
            ChildRows result;
            const auto access = plan.AcquireMeshRead();
            const auto mesh = access.HostView();
            for (index cell = 0; cell < plan.NumCell(); ++cell)
            {
                const auto faces = mesh.CellFaces(cell);
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                {
                    const auto face = faces[slot];
                    const index id = plan.MeshOwner()->OriginalEntityId(Geom::EntityKind::Face, face);
                    if (!boundary)
                        result.keys.push_back({id, mesh.CellIsFaceBack(cell, face, slot) ? 0 : 1});
                    else if (mesh.CellFaceOther(cell, face, slot) == UnInitIndex)
                        // A sweep-only device publication need not retain the
                        // face quadrature prefix. The unchanged element/rule
                        // defines the same ordinal without uploading that table.
                        for (index q = 0, count = Geom::Elem::Quadrature(mesh.GetFaceElement(face), intOrder).GetNumPoints(); q < count; ++q)
                            result.keys.push_back({id, q});
                }
                result.prefix.push_back(IndexBounds::Cast<index>(result.keys.size(), "VR migrated child rows"));
            }
            return result;
        }
        struct ChildTransfer
        {
            ParentRangeTransfer route;
            std::vector<index> permutation;
            ChildTransfer(const R::RowTransferPlan &cells, const ChildRows &source, const ChildRows &destination)
                : route(cells, source.prefix), permutation(destination.keys.size())
            {
                R::Array<index> input(R::RowLayout::Dense(source.keys.size(), 2)), output(R::RowLayout::Dense(destination.keys.size(), 2));
                {
                    auto write = input.Write();
                    for (index i = 0; i < index(source.keys.size()); ++i)
                        for (int j = 0; j < 2; ++j)
                            write.View()(i, j) = source.keys[i][j];
                }
                route.Copy(input, output, 2);
                cells.Context()->LocalStage([&]
                                            {
                    DNDS_check_throw_info(route.DestinationOffsets() == destination.prefix, "VR child counts changed during redistribution");
                    const auto read = output.Read(); const auto keys = read.View();
                    for (size_t cell = 0; cell + 1 < destination.prefix.size(); ++cell)
                        for (index i = destination.prefix[cell]; i < destination.prefix[cell + 1]; ++i)
                        {
                            index match = -1;
                            for (index j = destination.prefix[cell]; j < destination.prefix[cell + 1]; ++j)
                                if (keys(j, 0) == destination.keys[i][0] && keys(j, 1) == destination.keys[i][1])
                                { match = j; break; }
                            DNDS_check_throw_info(match >= 0, "VR child frame has no preserved face correspondence");
                            for (index previous = destination.prefix[cell]; previous < i; ++previous)
                                DNDS_check_throw_info(permutation[previous] != match, "VR child face correspondence is not one-to-one");
                            permutation[i] = match;
                        } });
            }
            template <class T>
            R::Array<T> Move(const R::Array<T> &source) const
            {
                const auto width = source.Layout().Width();
                R::Array<T> result(source.Layout().WithRowCount(permutation.size()));
                route.Copy(source, result, width);
                // Permute each parent in place, using only one row of scratch.
                auto write = result.Write();
                const auto values = write.View();
                std::vector<T> scratch(static_cast<size_t>(width));
                std::vector<uint8_t> done(permutation.size(), 0);
                for (index start = 0; start < index(permutation.size()); ++start)
                {
                    if (done[start])
                        continue;
                    for (index j = 0; j < width; ++j)
                        scratch[j] = values(start, j);
                    index row = start;
                    while (permutation[row] != start)
                    {
                        const index next = permutation[row];
                        for (index j = 0; j < width; ++j)
                            values(row, j) = values(next, j);
                        done[row] = 1;
                        row = next;
                    }
                    for (index j = 0; j < width; ++j)
                        values(row, j) = scratch[j];
                    done[row] = 1;
                }
                return result;
            }
        };
    }
    VariationalReconstructionPlan VariationalReconstructionPlan::Redistribute(FiniteVolumePlan metrics,
                                                                              DerivedDataTransfer &transfer, DerivedDataPolicy policy, Diagnostics::SetupProgress progress, bool packRawMatricesOnHost) const
    {
        Validate();
        DNDS_check_throw_info(MigrationMetrics().IsCartesian() == transfer.IsCartesian() && metrics.IsCartesian() == transfer.IsCartesian(),
                              "VR redistribution geometry kind differs");
        if (transfer.IsCartesian())
        {
            transfer.Record("CFV/Cartesian/VR/operators", 0, false, "rebuild bounded shared template palette for destination incidence classes");
            return ConstructRecCoeff(std::move(metrics), Settings(), Capabilities(), std::move(progress), packRawMatricesOnHost);
        }
        // Face-coupled and quantized normalized maps need a separate
        // correspondence/export adapter. Rebuild explicitly instead
        // of reinterpreting a partition-dependent table with equal extents.
        const bool eligible = policy == DerivedDataPolicy::Migrate && CanExportMigrationTables() &&
                              !Settings().storage.faceCoupling && !transfer.Mesh().Recreated(Geom::EntityKind::Face);
        if (!eligible)
        {
            transfer.Record("CFV/VR/operators", 0, false, policy != DerivedDataPolicy::Migrate ? "operator rebuild policy" : !CanExportMigrationTables() ? "resident numeric export unavailable"
                                                                                                                                                         : "face-coupled or recreated face family");
            return ConstructRecCoeff(std::move(metrics), Settings(), Capabilities(), std::move(progress), packRawMatricesOnHost);
        }
        ChildRows oldIncidences, newIncidences, oldBoundaries, newBoundaries;
        transfer.Cells().Context()->LocalStage([&]
                                               {
            oldIncidences = Children(MigrationMetrics(), false, Settings().intOrder); newIncidences = Children(metrics, false, Settings().intOrder);
            oldBoundaries = Children(MigrationMetrics(), true, Settings().intOrder); newBoundaries = Children(metrics, true, Settings().intOrder); });
        const ChildTransfer incidences(transfer.Cells(), oldIncidences, newIncidences);
        const ChildTransfer boundaries(transfer.Cells(), oldBoundaries, newBoundaries);
        auto payload = std::make_unique<Detail::ReconstructionMigration>();
        if (_device && Capabilities().inverseDiagnostics)
            payload->aggregateDiagnostics = GetInverseDiagnostics();
        const auto cells = [&](const auto &array, const std::string &name, bool ghosts = false)
        {
            using T = typename std::decay_t<decltype(array)>::value_type;
            R::Array<T> result(array.Layout().WithRowCount(ghosts ? metrics.NumCellProc() : metrics.NumCell()));
            transfer.CopyCells(array, result, array.Layout().Width(), std::string("CFV/VR/") + name);
            if constexpr (std::is_same_v<T, real>)
                payload->values.emplace(name, std::move(result));
            else
                payload->floats.emplace(name, std::move(result));
        };
        const auto children = [&](const auto &array, const std::string &name, const ChildTransfer &route)
        {
            auto result = route.Move(array);
            using T = typename std::decay_t<decltype(result)>::value_type;
            transfer.Record(std::string("CFV/VR/") + name, IndexBounds::Multiply<uint64_t>(result.RowCount(), IndexBounds::Multiply<uint64_t>(result.Layout().Width(), sizeof(T), "VR row bytes"), "VR payload bytes"), true);
            if constexpr (std::is_same_v<T, real>)
                payload->values.emplace(name, std::move(result));
            else
                payload->floats.emplace(name, std::move(result));
        };
        const auto visit = [&](const auto &array, const std::string &name)
        {
            if (name == "moments" || name == "localMatrix" || name == "localInverse" || name == "localInverse32" || name == "inverseConditions")
                cells(array, name, name == "moments");
            else
                children(array, name, name == "boundaryInjection" || name == "rawBoundaryInjection" ? boundaries : incidences);
        };
        VisitMigrationTables(visit, visit);
        transfer.Record("CFV/VR/faceBasis", 0, false, "rebuild newly active face sides");
        return ConstructRecCoeffImpl(std::move(metrics), Settings(), Capabilities(), std::move(progress), packRawMatricesOnHost, std::move(payload));
    }
}
