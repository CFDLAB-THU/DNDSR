#include "CFV/Transition/ReconstructionMigration.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Detail/ParentColumns.hpp"
#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/ReconstructionPreparation.hpp"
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
        enum class Rows
        {
            Cell,
            Incidence,
            Boundary
        };

        Rows TableRows(const std::string &name)
        {
            if (name == "moments" || name == "localMatrix" || name == "localInverse" || name == "localInverse32" || name == "inverseConditions")
                return Rows::Cell;
            return name == "boundaryInjection" || name == "rawBoundaryInjection" ? Rows::Boundary : Rows::Incidence;
        }

        struct ChildTransfer
        {
            std::vector<index> sourceOffsets;
            ChildRows destination;
            R::Array<index> received;
            std::vector<index> permutation;

            void Register(Detail::ParentColumns &columns, const FiniteVolumePlan &from, const FiniteVolumePlan &to, bool boundary, int order)
            {
                auto source = Children(from, boundary, order);
                sourceOffsets = std::move(source.prefix);
                destination = Children(to, boundary, order);
                R::Array<index> input(R::RowLayout::Dense(source.keys.size(), 2));
                received = R::Array<index>(R::RowLayout::Dense(destination.keys.size(), 2));
                {
                    auto write = input.Write();
                    for (index i = 0; i < index(source.keys.size()); ++i)
                        for (int j = 0; j < 2; ++j)
                            write.View()(i, j) = source.keys[i][j];
                }
                columns.Add(input, received, 2, std::cref(sourceOffsets), std::cref(destination.prefix));
            }

            // ParentColumns verifies every routed length against the destination
            // prefix. Within that parent only a persistent face and side (or
            // quadrature ordinal) identify the destination row.
            void Match()
            {
                permutation.resize(destination.keys.size());
                const auto read = received.Read();
                const auto keys = read.View();
                std::vector<uint8_t> used(destination.keys.size(), 0);
                for (size_t cell = 0; cell + 1 < destination.prefix.size(); ++cell)
                {
                    const index first = destination.prefix[cell], end = destination.prefix[cell + 1];
                    for (index i = first; i < end; ++i)
                    {
                        index j = first;
                        while (j < end && (keys(j, 0) != destination.keys[i][0] || keys(j, 1) != destination.keys[i][1]))
                            ++j;
                        DNDS_check_throw_info(j < end, "VR child frame has no preserved face correspondence");
                        DNDS_check_throw_info(!used[j], "VR child face correspondence is not one-to-one");
                        used[j] = 1;
                        permutation[i] = j;
                    }
                }
            }

            template <class T>
            void Permute(R::Array<T> &result) const
            {
                const auto width = result.Layout().Width();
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
            }
        };
    }

    struct Detail::ReconstructionMigration::Frames
    {
        ChildTransfer incidences, boundaries;
        std::vector<std::pair<std::string, uint64_t>> records;
    };

    Detail::ReconstructionMigration::ReconstructionMigration() : frames(std::make_unique<Frames>()) {}
    Detail::ReconstructionMigration::~ReconstructionMigration() = default;

    std::unique_ptr<Detail::ReconstructionMigration> Detail::ReconstructionPreparation::PrepareMigration(
        const Input &input, ParentColumns &columns)
    {
        const auto &source = *input.migrationSource;
        source.Validate();
        const auto &from = source.MigrationMetrics();
        const auto &to = input.metrics;
        DNDS_check_throw_info(input.rebuild && !input.rebuild->IsCartesian() && !from.IsCartesian() && !to.IsCartesian() &&
                                  from.MeshOwner() == input.rebuild->Mesh().SourceMesh() && to.MeshOwner() == input.rebuild->Mesh().DestinationMesh(),
                              "VR migration requires the matching mesh transition");
        DNDS_check_throw_info(input.capabilities.Mask() == source.Capabilities().Mask() &&
                                  (&input.settings == &source.Settings() || nlohmann::ordered_json(input.settings) == nlohmann::ordered_json(source.Settings())),
                              "VR migration requires unchanged settings and capabilities");
        auto &transfer = *input.rebuild;
        const bool available = source.CanExportMigrationTables();
        if (!available || input.settings.storage.faceCoupling || transfer.Mesh().Recreated(Geom::EntityKind::Face))
        {
            transfer.Record("CFV/VR/operators", 0, false, available ? "face-coupled or recreated face family" : "resident numeric export unavailable");
            return {};
        }

        columns.Assign(transfer.Cells());
        auto payload = std::make_unique<ReconstructionMigration>();
        auto &frames = *payload->frames;
        frames.incidences.Register(columns, from, to, false, input.settings.intOrder);
        frames.boundaries.Register(columns, from, to, true, input.settings.intOrder);
        const auto visit = [&](const auto &array, const std::string &name)
        {
            using T = typename std::decay_t<decltype(array)>::value_type;
            auto &tables = [&]() -> auto &
            { if constexpr (std::is_same_v<T, real>) return payload->values; else return payload->floats; }();
            const index width = array.Layout().Width();
            const auto rows = TableRows(name);
            const auto &child = rows == Rows::Boundary ? frames.boundaries : frames.incidences;
            const index owned = rows == Rows::Cell ? to.NumCell() : child.destination.prefix.back();
            const index count = name == "moments" ? to.NumCellProc() : owned;
            // Publish into the final array, including its original pitch.
            const auto [entry, inserted] = tables.try_emplace(name, array.Layout().WithRowCount(count));
            DNDS_check_throw_info(inserted, "duplicate VR migration table");
            if (rows == Rows::Cell)
                columns.Add(array, entry->second, width);
            else
                columns.Add(array, entry->second, width, std::cref(child.sourceOffsets), std::cref(child.destination.prefix));
            payload->signature += "/" + name;
            const auto bytes = IndexBounds::Multiply<uint64_t>(width, sizeof(T), "VR row bytes");
            frames.records.emplace_back("CFV/VR/" + name, IndexBounds::Multiply<uint64_t>(owned, bytes, "VR payload bytes"));
        };
        source.VisitMigrationTables(visit, visit);
        // A device-only export has no per-cell condition table. Its global
        // summary also survives a later re-export from this host publication.
        if (input.capabilities.inverseDiagnostics && !payload->values.count("inverseConditions"))
            payload->aggregateDiagnostics = source.GetInverseDiagnostics();
        return payload;
    }

    void Detail::ReconstructionMigration::Finish(DerivedDataTransfer &transfer)
    {
        frames->incidences.Match();
        frames->boundaries.Match();
        const auto reorder = [&](auto &tables)
        {
            for (auto &[name, table] : tables)
            {
                const auto rows = TableRows(name);
                if (rows != Rows::Cell)
                    (rows == Rows::Boundary ? frames->boundaries : frames->incidences).Permute(table);
            }
        };
        reorder(values);
        reorder(floats);
        for (auto &[name, bytes] : frames->records)
            transfer.Record(std::move(name), bytes, true);
        transfer.Record("CFV/VR/faceBasis", 0, false, "rebuild newly active face sides");
        frames.reset();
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
        if (policy != DerivedDataPolicy::Migrate)
        {
            transfer.Record("CFV/VR/operators", 0, false, "operator rebuild policy");
            return ConstructRecCoeff(std::move(metrics), Settings(), Capabilities(), std::move(progress), packRawMatricesOnHost);
        }
        using Preparation = Detail::ReconstructionPreparation;
        const auto context = transfer.Cells().Context();
        std::vector<Detail::ParentColumns> columns;
        std::unique_ptr<Detail::ReconstructionMigration> payload;
        context->LocalStage([&]
                            {
            columns.resize(1);
            const Preparation::Input input{metrics, Settings(), Capabilities(), progress, packRawMatricesOnHost,
                                           std::ref(transfer), nullptr, std::cref(*this)};
            payload = Preparation::PrepareMigration(input, columns.front()); });
        Detail::ParentColumns::Exchange(MPIInfo(context->Communicator()), columns);
        context->LocalStage([&]
                            { if (payload) payload->Finish(transfer); });
        return ConstructRecCoeffImpl(std::move(metrics), Settings(), Capabilities(), std::move(progress), packRawMatricesOnHost, std::move(payload));
    }
}
