#include "DNDS/Algebra/DofHalo.hpp"
#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/CellSmoothScale.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"
#include "DNDS/Runtime/Communication/CommunicationPolicies.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/Algorithm.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Detail/ParentColumns.hpp"

namespace DNDS::CFV
{
    const ssp<Geom::UnstructuredMesh> &FiniteVolumePlan::MeshOwner() const { return _data->Unstructured().mesh; }
    namespace R = Runtime;
    using namespace Geom;
    using namespace Geom::Elem;
    const Algebra::DofSpace &FiniteVolumePlan::Space() const { return _data->dofs; }
    std::shared_ptr<R::CommunicationContext> FiniteVolumePlan::Communication() const { return _data->communication; }
    int FiniteVolumePlan::IntegrationOrder() const { return _data->intOrder; }
    int FiniteVolumePlan::FaceIntegrationOrder() const { return _data->faceIntOrder; }

    namespace
    {
        DNDS_LOCAL_OPERATOR void ConstructFacePenaltyDistances(const FiniteVolumePlan &plan, R::Array<real> &values)
        {
            const auto topologyRead = plan.AcquireTopologyRead();
            const auto topology = topologyRead.View();
            const auto metricRead = plan.AcquireRead();
            const auto metric = metricRead.HostView();
            values = R::Array<real>(R::RowLayout::Dense(plan.FaceQuadrature().RowCount(), 1));
            values.SetName("CFV/metrics/facePenaltyDistances", DNDS_ALLOCATION_SITE());
            auto write = values.Write();
            const auto distance = write.View<R::FixedRows<1>>();
            OMP::ForRows(0, distance.RowCount(), [&](index row)
                         { distance(row, 0) = 0; });
            OMP::ForSetupRows(0, plan.NumFaceProc(), [&](index iFace)
                              {
                const auto raw = topology.FaceCells(iFace);
                const bool reverse = raw[0] == UnInitIndex && raw[1] >= 0;
                const std::array<index, 2> parents{raw[reverse], raw[!reverse]};
                // Generic CFV permits outer ghost faces with unavailable parents.
                // Cauchy requests full parent closure before metric preparation.
                if (parents[0] < 0 || (parents[1] < 0 && parents[1] != UnInitIndex))
                    return;
                real area = 0;
                Geom::tPoint center = Geom::tPoint::Zero();
                for (index q = metric.FaceQuadratureBegin(iFace); q < metric.FaceQuadratureEnd(iFace); ++q)
                {
                    area += metric.GetFaceWeight(q);
                    center += metric.GetFaceWeight(q) * metric.GetFacePoint(q);
                }
                DNDS_check_throw_info(std::isfinite(area) && area >= 0, "invalid viscous face area");
                center = area > 0 ? Geom::tPoint(center / area) : metric.GetFaceCent(iFace);
                const auto leftBary = metric.GetCellBary(parents[0]);
                const Geom::tPoint delta = parents[1] == UnInitIndex ? Geom::tPoint(2 * (center - leftBary)) :
                    Geom::tPoint(metric.periodic.OtherPoint(iFace, 0, metric.GetCellBary(parents[1])) - leftBary);
                // Preserve the quadrature-normal centroid projection and its
                // original two-cell volume/area clamp. Zero weighted-area axis
                // faces contribute no flux; their valid positive length avoids
                // an otherwise meaningless divide by zero.
                const real scale = area > 0 ? 2 * std::min(metric.GetCellVol(parents[0]),
                    metric.GetCellVol(parents[1] == UnInitIndex ? parents[0] : parents[1])) / area : metric.GetCellScale(parents[0]);
                for (index q = metric.FaceQuadratureBegin(iFace); q < metric.FaceQuadratureEnd(iFace); ++q)
                {
                    distance(q, 0) = std::max(.25 * scale, std::min(2 * scale, std::abs(delta.dot(metric.GetFaceNorm(q)))));
                    // A boundary jump ends at the physical face, halfway to the virtual neighbor.
                    if (parents[1] == UnInitIndex)
                        distance(q, 0) *= .5;
                    DNDS_check_throw_info(std::isfinite(distance(q, 0)) && distance(q, 0) > 0, "invalid viscous distance");
                } });
        }
        bool NeedsFirstLayer(const FiniteVolumeMetricOptions &options)
        {
            return options.wallDistance && (options.wallDistance->replaceFirstLayerSamples || options.wallDistance->retainFirstLayer);
        }

        // Keep the same per-order request union for standalone and grouped
        // preparation. Ordering or splitting redundant requests is immaterial.
        using MetricSchedule = std::array<int, 4 + INT_ORDER_MAX>;
        DNDS_LOCAL_OPERATOR MetricSchedule DescribeMetrics(const FiniteVolumeMetricOptions &options, bool importing)
        {
            MetricSchedule schedule{};
            schedule[0] = options.nIterCellSmoothScale;
            schedule[1] = int(importing);
            if (options.wallDistance)
            {
                const auto &wall = *options.wallDistance;
                schedule[2] = wall.integrationOrder;
                schedule[3] = int(wall.replaceFirstLayerSamples) | (int(wall.retainFirstLayer) << 1);
            }
            for (const auto &rule : options.cellQuadratures)
            {
                DNDS_check_throw_info(rule.order >= 1 && rule.order <= INT_ORDER_MAX, "invalid FV cell quadrature request");
                schedule[3 + rule.order] |= 1 | (int(rule.fullLocal) << 1) | (int(rule.coordinates) << 2) | (int(rule.weights) << 3);
            }
            return schedule;
        }

        auto SelectWall(const WallDistanceOptions &wall)
        {
            return [&wall](int zone)
            { return std::find(wall.wallZones.begin(), wall.wallZones.end(), zone) != wall.wallZones.end(); };
        }

        // Fresh and rebuilt geometry need only the completed wall flags.
        // An imported cache can additionally move owned samples via transfer.
        void ConstructWallSamples(Detail::FiniteVolumeData &data, OptionalRef<const R::ArrayPair<uint8_t>> flags,
                                  OptionalRef<const WallDistanceSamples> source = {}, OptionalRef<DerivedDataTransfer> transfer = {}, OptionalRef<Detail::ParentColumns> columns = {})
        {
            const auto &wall = data.options.wallDistance.value();
            auto &geometry = data.Unstructured();
            geometry.wallDistance.emplace(WallDistanceSamples::Construct(
                geometry.mesh, wall.integrationOrder, wall.minimumDistance, flags, wall.firstLayerMethod,
                wall.retainFirstLayer, wall.replaceFirstLayerSamples, wall.centerQuadratureSamples,
                &geometry.cellQuadratures.at(wall.integrationOrder).PointLayout(),
                wall.integrationOrder == data.faceIntOrder ? &geometry.faceOffsets : nullptr,
                source, transfer, columns));
        }

        struct CellScaleWork
        {
            const index ownedCount, localCount;
            FiniteVolumeTopologyRead topology;
            FVField scale;
            std::vector<real> next;

            CellScaleWork(const FiniteVolumePlan &plan, R::Array<real> &factors)
                : ownedCount(plan.NumCell()), localCount(plan.NumCellProc()), topology(plan.AcquireTopologyRead()),
                  scale(plan.Space(), factors.Layout(), R::Device::Host()), next(ownedCount)
            {
                const auto mesh = topology.View();
                const auto geometry = plan.AcquireRead();
                const auto metric = geometry.HostView();
                auto scaleWrite = scale.Owned().Write();
                auto factorWrite = factors.Write();
                const auto current = scaleWrite.View<R::FixedRows<1>>();
                const auto initial = factorWrite.View<R::FixedRows<1>>();
                OMP::ForSetupRows(0, ownedCount, [&](index iCell)
                                  {
                    real area = 0;
                    for (const auto iFace : mesh.CellFaces(iCell))
                        area += metric.GetFaceArea(iFace);
                    const real h = metric.GetCellVol(iCell) / (area + verySmallReal);
                    initial(iCell, 0) = current(iCell, 0) = h; });
            }

            DNDS_LOCAL_OPERATOR void Filter()
            {
                const auto mesh = topology.View();
                {
                    const auto ownedRead = scale.Owned().Read();
                    const auto ghostRead = scale.Ghost().Read();
                    const auto owned = ownedRead.View<R::FixedRows<1>>();
                    const auto ghost = ghostRead.View<R::FixedRows<1>>();
                    OMP::ForSetupRows(0, ownedCount, [&](index iCell)
                                      {
                        const auto faces = mesh.CellFaces(iCell);
                        real sum = 0, count = 0;
                        for (rowsize slot = 0; slot < faces.size(); ++slot)
                        {
                            const index iOther = mesh.CellFaceOther(iCell, faces[slot], slot);
                            if (iOther == UnInitIndex)
                                continue;
                            DNDS_check_throw_info(iOther >= 0 && iOther < localCount,
                                                  "FV smoothing needs complete face-neighbor closure");
                            sum += iOther < ownedCount ? owned(iOther, 0) : ghost(iOther - ownedCount, 0);
                            ++count;
                        }
                        const real h = owned(iCell, 0);
                        // Euler's min-filter with weight 1 for the cell and all its neighbors combined.
                        next[iCell] = count ? std::min(h, (sum + count * h) / (2 * count)) : h; });
                }
                auto scaleWrite = scale.Owned().Write();
                const auto current = scaleWrite.View<R::FixedRows<1>>();
                OMP::ForSetupRows(0, ownedCount, [&](index iCell)
                                  { current(iCell, 0) = next[iCell]; });
            }
            DNDS_LOCAL_OPERATOR void Normalize(R::Array<real> &factors)
            {
                const auto scaleRead = scale.Owned().Read();
                auto factorWrite = factors.Write();
                const auto smoothed = scaleRead.View<R::FixedRows<1>>();
                const auto ratio = factorWrite.View<R::FixedRows<1>>();
                OMP::ForSetupRows(0, ownedCount, [&](index iCell)
                                  { ratio(iCell, 0) = smoothed(iCell, 0) / ratio(iCell, 0); });
            }
        };
    }

    Detail::CellSmoothScalePreparation::CellSmoothScalePreparation(ssp<UnstructuredMesh> mesh, FiniteVolumeMetricOptions options,
                                                                   OptionalRef<real> seconds)
        : _mesh(std::move(mesh)), _options(std::move(options)), _seconds(seconds) {}

    Detail::CellSmoothScalePreparation::CellSmoothScalePreparation(const FiniteVolumePlan &source, DerivedDataTransfer &transfer,
                                                                   OptionalRef<real> seconds, bool importOwned)
    {
        source.Validate();
        DNDS_check_throw_info(!source.IsCartesian() && !transfer.IsCartesian() && transfer.Mesh().SourceMesh() == source.MeshOwner(),
                              "FV cell metric rebuild source differs");
        _mesh = transfer.Mesh().DestinationMesh();
        _options = source._data->options;
        _transition = std::ref(transfer);
        if (importOwned)
            _import = std::cref(source);
        _seconds = seconds;
    }

    FiniteVolumePlan Detail::CellSmoothScalePreparation::Release() &&
    {
        DNDS_check_throw_info(_ready && _data && _data->halo, "cannot publish incomplete FV cell metrics");
        return FiniteVolumePlan(std::move(_data));
    }

    /// Controller for one ordered metric table. A slot selects at most
    /// one provider. Local construction and route admission are common
    /// phases, including on ranks that belong to just one mesh kind.
    struct Detail::CellSmoothScalePreparation::Batch
    {
        using Trees = CartesianMetricPreparation;
        using Numbering = Geom::Cartesian::CartesianCellNumbering;
        struct Execution
        {
            const R::CommunicationContext &control;
            R::EagerEngine &engine;
            const R::ExecutionStream &communication;
        };
        MPIInfo mpi;
        std::vector<std::optional<CellSmoothScalePreparation>> &slots;
        std::vector<std::optional<Trees::Input>> &trees;
        std::optional<Execution> execution;
        std::shared_ptr<R::CommunicationContext> context;

        enum
        {
            Rounds,
            Imports,
            WallImports,
            TreeWalls,
            MissingNumbering,
            Extent,
            NegativeExtent,
            Grouped,
            Standalone,
            FieldCount
        };
        // A negative round count means there is no work anywhere. Zero
        // still requires policy validation and numerical halo admission.
        std::array<int, FieldCount> schedule{-1};
        size_t maskCount = 0;
        std::vector<size_t> treeWalls;
        std::vector<ParentColumns> imports;
        std::vector<std::shared_ptr<FiniteVolumeData>> metrics;
        std::vector<std::optional<FiniteVolumePlan>> plans;

        Batch(const MPIInfo &mpi, std::vector<std::optional<CellSmoothScalePreparation>> &slots,
              std::vector<std::optional<Trees::Input>> &trees, std::optional<Execution> execution,
              std::shared_ptr<R::CommunicationContext> context = {})
            : mpi(mpi), slots(slots), trees(trees), execution(execution), context(std::move(context)) {}

        void Run();
        // Local descriptors and geometry share the same slot coordinates.
        // Only Run admits policies and routes or exchanges parent columns.
        void Describe(size_t i, R::CommunicationPolicies::Setting &policy, std::optional<Numbering::Input> &support);
        void Assemble(size_t i, std::shared_ptr<R::CommunicationContext> admitted,
                      OptionalRef<Numbering> numbering, R::RowTransferPlan::KnownGroup &group);

        void SampleTreeWalls()
        {
            Trees::SampleWalls(mpi, context, trees, treeWalls, metrics, plans);
        }
        void Sample(size_t i, OptionalRef<const R::ArrayPair<uint8_t>> flags)
        {
            auto &slot = *slots[i];
            if (!slot._import)
                return ConstructWallSamples(*slot._data, flags);
            const auto &source = slot._import->WallDistance();
            DNDS_check_throw_info(source, "wall samples missing on metric import");
            ConstructWallSamples(*slot._data, flags, std::cref(*source), slot._transition, std::ref(imports[i]));
        }
        void FinishHalos(const Execution &owner);
    };

    std::vector<std::optional<FiniteVolumePlan>> Detail::CartesianMetricPreparation::Build(
        const MPIInfo &control, std::vector<std::optional<Input>> trees, std::shared_ptr<R::CommunicationContext> context)
    {
        std::vector<std::optional<CellSmoothScalePreparation>> slots;
        CellSmoothScalePreparation::Batch batch(control, slots, trees, {}, std::move(context));
        batch.Run();
        return std::move(batch.plans);
    }

    bool Detail::CellSmoothScalePreparation::Finalize(
        const R::CommunicationContext &control, R::EagerEngine &engine, const R::ExecutionStream &communication,
        std::vector<std::optional<CellSmoothScalePreparation>> &slots)
    {
        std::vector<std::optional<CartesianMetricPreparation::Input>> trees;
        Batch batch(MPIInfo(control.Communicator()), slots, trees, Batch::Execution{control, engine, communication});
        batch.Run();
        return batch.schedule[Batch::Rounds] >= 0;
    }

    std::vector<std::optional<FiniteVolumePlan>> Detail::CellSmoothScalePreparation::BuildMixed(
        const R::CommunicationContext &control, R::EagerEngine &engine, const R::ExecutionStream &communication,
        std::vector<std::optional<CellSmoothScalePreparation>> slots,
        std::vector<std::optional<CartesianMetricPreparation::Input>> trees)
    {
        Batch batch(MPIInfo(control.Communicator()), slots, trees, Batch::Execution{control, engine, communication});
        batch.Run();
        return std::move(batch.plans);
    }

    std::vector<std::optional<FiniteVolumePlan>> Detail::CellSmoothScalePreparation::BuildMixed(
        const MPIInfo &control, std::vector<std::optional<CellSmoothScalePreparation>> slots,
        std::vector<std::optional<CartesianMetricPreparation::Input>> trees)
    {
        Batch batch(control, slots, trees, {});
        batch.Run();
        return std::move(batch.plans);
    }

    void Detail::CellSmoothScalePreparation::Batch::Describe(
        size_t i, R::CommunicationPolicies::Setting &policy, std::optional<Numbering::Input> &support)
    {
        if (!trees.empty() && trees[i])
        {
            DNDS_check_throw_info(slots.empty() || !slots[i], "multiple FV metric sources at one slot");
            Trees::Describe(*trees[i], policy, support);
            schedule[Rounds] = std::max(schedule[Rounds], 0);
            schedule[MissingNumbering] |= int(bool(support));
            if (trees[i]->options.wallDistance)
            {
                schedule[TreeWalls] = 1;
                treeWalls.push_back(i);
            }
        }
        else if (!slots.empty() && slots[i])
        {
            const auto &slot = *slots[i];
            DNDS_check_throw_info(slot._mesh && !slot._data && !slot._ready, "missing or consumed FV metric source");
            schedule[Rounds] = std::max({schedule[Rounds], 0, slot._import ? 0 : slot._options.nIterCellSmoothScale});
            schedule[Imports] |= int(bool(slot._import));
            if (NeedsFirstLayer(slot._options))
            {
                ++maskCount;
                schedule[Rounds] = std::max(schedule[Rounds], 1);
                schedule[WallImports] |= int(bool(slot._import));
            }
            policy.context = slot._mesh->PreparationCommunication();
            const auto group = slot._mesh->getMPI().comm;
            if (policy.context)
                R::PreparedContextBatch::CheckMember(group, policy.context->Communicator());
            else
                policy.duplicate = group;
            policy.collectivePreflight = slot._options.collectivePreflight;
            policy.protocol = slot._import ? "import" : slot._transition ? "rebuild"
                                                                         : "fresh";
            for (auto field : DescribeMetrics(slot._options, bool(slot._import)))
                policy.protocol += "/" + std::to_string(field);
        }
    }

    void Detail::CellSmoothScalePreparation::Batch::Assemble(
        size_t i, std::shared_ptr<R::CommunicationContext> admitted,
        OptionalRef<Numbering> numbering, R::RowTransferPlan::KnownGroup &group)
    {
        if ((slots.empty() || !slots[i]) && (trees.empty() || !trees[i]))
            return;
        DNDS_check_throw_info(admitted, "missing admitted FV metric context");
        auto &data = metrics[i];
        const auto started = MPI_Wtime();
        if (!trees.empty() && trees[i])
        {
            auto &tree = *trees[i];
            if (numbering)
                tree.options.cartesianNumbering = std::make_shared<Numbering>(std::move(*numbering));
            data = Trees::Assemble(tree, admitted);
            if (tree.seconds)
                *tree.seconds += MPI_Wtime() - started;
        }
        else
        {
            auto &slot = slots[i].value();
            OptionalRef<ParentColumns> columns;
            if (slot._import)
            {
                imports[i].Assign(slot._transition->Cells());
                columns = std::ref(imports[i]);
            }
            data = FiniteVolumePlan::ConstructMetricsData(std::move(slot._mesh), std::move(slot._options),
                                                          slot._import, slot._transition, std::move(admitted), columns);
            if (slot._seconds)
                *slot._seconds += MPI_Wtime() - started;
            slot._data = data;
            if (data->options.wallDistance && !NeedsFirstLayer(data->options))
                Sample(i, {});
        }
        DNDS_check_throw_info(!data->halo && data->cells.Kind() == EntityKind::Cell,
                              "invalid or previously admitted FV cell metrics");
        group.context = data->communication;
        group.rows.push_back(data->cells.DescribeRowTransfer(*data->communication));
    }

    DNDS_LOCAL_OPERATOR void Detail::CellSmoothScalePreparation::AfterImport(OptionalRef<ParentColumns> columns)
    {
        // Face penalties read the just-imported cell geometry.
        if (_data->options.facePenaltyDistances)
            ConstructFacePenaltyDistances(FiniteVolumePlan(_data), _data->Unstructured().facePenaltyDistances);
        if (NeedsFirstLayer(_data->options))
            columns->Assign(_transition->Cells());
    }

    void Detail::CellSmoothScalePreparation::Batch::Run()
    {
        const auto count = std::max(slots.size(), trees.size());
        std::vector<R::CommunicationPolicies::Setting> settings;
        std::vector<std::optional<Numbering::Input>> support;
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info((slots.empty() || slots.size() == count) && (trees.empty() || trees.size() == count),
                                  "inconsistent FV metric slot extents");
            DNDS_check_throw_info(count <= size_t(INT_MAX), "too many FV metric slots");
            schedule[Extent] = int(count);
            schedule[NegativeExtent] = -int(count);
            schedule[Grouped] = int(bool(execution));
            schedule[Standalone] = int(!execution);
            settings.resize(count);
            plans.resize(count);
            support.resize(count);
            for (size_t i = 0; i < count; ++i)
                Describe(i, settings[i], support[i]);
            if (execution) context = std::make_shared<R::CommunicationContext>(execution->control); }, "invalid FV metric source on another rank");
        MPI::AllreduceInPlace<MPI::Reduction::Max>(schedule, mpi.comm);
        DNDS_check_throw_info(schedule[Extent] == -schedule[NegativeExtent] && !(schedule[Grouped] && schedule[Standalone]),
                              "inconsistent FV metric count or execution mode");
        if (schedule[Rounds] < 0)
            return;
        auto contexts = R::CommunicationPolicies::Prepare(mpi, settings);
        std::vector<std::optional<Numbering>> numbering;
        if (schedule[MissingNumbering])
            numbering = Numbering::BuildBatch(mpi, support, context);

        std::vector<R::RowTransferPlan::KnownGroup> groups;
        MPI::LocalStage(mpi, [&]
                        {
            groups.resize(count);
            metrics.resize(count);
            if (schedule[Imports]) imports.resize(count);
            for (size_t i = 0; i < count; ++i)
            {
                OptionalRef<Numbering> next;
                if (support[i]) next = std::ref(numbering[i].value());
                Assemble(i, std::move(contexts[i]), next, groups[i]);
            } }, "FV cell route preparation failed on another rank");
        if (schedule[Imports])
        {
            ParentColumns::Exchange(mpi, imports);
            MPI::LocalStage(mpi, [&]
                            {
                if (schedule[WallImports]) imports.resize(count);
                for (size_t i = 0; i < slots.size(); ++i)
                    if (auto &slot = slots[i]; slot && slot->_import)
                        slot->AfterImport(schedule[WallImports] ? OptionalRef<ParentColumns>(imports[i]) : OptionalRef<ParentColumns>{}); }, "imported FV penalties failed on another rank");
        }
        auto routes = R::RowTransferPlan::KnownGroups(mpi, std::move(groups));
        for (size_t i = 0; i < count; ++i)
            if (auto &data = metrics[i])
            {
                data->halo.emplace(std::move(routes[i].front()));
                plans[i].emplace(FiniteVolumePlan(data));
            }
        if (schedule[Rounds])
        {
            if (execution)
                FinishHalos(*execution);
            else
            {
                // Standalone pre-solver setup can span disjoint subsets.
                // A member's mesh context cannot stand in for control.
                context = R::CommunicationContext::Duplicate(mpi.comm);
                std::optional<R::EagerEngine> engine;
                R::ExecutionStream lane;
                MPI::LocalStage(mpi, [&]
                                { lane = engine.emplace().CreateCPUStream(); });
                FinishHalos(Execution{*context, *engine, lane});
            }
        }
        else if (schedule[TreeWalls])
            SampleTreeWalls();
        for (auto &slot : slots)
            if (slot)
                slot->_ready = true;
    }

    void Detail::CellSmoothScalePreparation::Batch::FinishHalos(const Execution &owner)
    {
        const auto &[control, engine, communication] = owner;
        const int rounds = schedule[Rounds];
        std::vector<std::optional<CellScaleWork>> work;
        std::vector<std::pair<size_t, R::ArrayPair<uint8_t>>> masks;
        std::vector<const R::TransferBinding *> ready;
        R::FixedBindingBatch::Requests requests;
        MPI::LocalStage(mpi, [&]
                        {
            work.resize(slots.size());
            masks.reserve(maskCount);
            ready.reserve(slots.size() + maskCount);
            // On a Cartesian-only member the unstructured input family
            // can be empty. Preserve every logical slot for binding setup.
            requests.resize(metrics.size());
            for (size_t i = 0; i < slots.size(); ++i)
                if (auto &slot = slots[i])
                {
                    auto &data = *slot->_data;
                    const FiniteVolumePlan plan(slot->_data);
                    if (data.options.nIterCellSmoothScale && !slot->_import)
                    {
                        auto &member = work[i].emplace(plan, data.Unstructured().cellSmoothScaleFactors);
                        // Include pass counts even for unchecked mesh setup.
                        R::TransferOptions options;
                        options.channel = "CFV/cell-smooth-scale/" + std::to_string(plan.CellSmoothScaleIterations());
                        requests[i].emplace_back(plan.HaloRoute(), member.scale.Owned(), member.scale.Ghost(),
                                                 R::TransferTransport::Direct, std::move(options));
                    }
                    if (NeedsFirstLayer(data.options))
                    {
                        const auto &wall = *data.options.wallDistance;
                        auto &flags = masks.emplace_back(i, MarkFirstLayer(*data.Unstructured().mesh, SelectWall(wall))).second;
                        R::TransferOptions options;
                        options.mode = R::TransferMode::Transient;
                        options.channel = "CFV/first-wall-layer/" + std::to_string(wall.integrationOrder) + "/" +
                                          std::to_string(wall.retainFirstLayer) + "/" + std::to_string(wall.replaceFirstLayerSamples);
                        requests[i].emplace_back(plan.HaloRoute(), flags.owned, flags.ghost,
                                                 R::TransferTransport::Direct, std::move(options));
                    }
                } }, "FV cell scale or first-layer preparation failed on another rank");
        const auto bindings = R::FixedBindingBatch::Prepare(mpi, requests);
        // Consume the previous halo before exposing this pass's owned rows.
        // A completed slot drops out while all control ranks keep attending.
        const auto produce = [&](int completed)
        {
            ready.clear();
            // The first round publishes every requested field. Only the
            // first (scale) binding of a smoothing slot recurs on later passes.
            if (!completed)
            {
                for (const auto &slot : bindings)
                    for (const auto &binding : slot)
                        ready.push_back(&binding);
                return;
            }
            for (size_t i = 0; i < work.size(); ++i)
                if (auto &member = work[i])
                {
                    auto &data = *slots[i]->_data;
                    const int passes = data.options.nIterCellSmoothScale;
                    if (completed > passes)
                        continue;
                    member->Filter();
                    if (completed == passes)
                        member->Normalize(data.Unstructured().cellSmoothScaleFactors);
                    else
                        ready.push_back(&bindings[i].front());
                }
        };
        std::exception_ptr failure;
        for (int pass = 0; pass < rounds; ++pass)
        {
            R::StreamEvent producer;
            if (!failure)
                try
                {
                    produce(pass);
                    producer = communication.Record();
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("FV cell scale producer failed");
                    failure = std::current_exception();
                }
            auto posted = R::TransferBatch::SubmitAfter(control, engine, communication, std::move(producer), ready, failure);
            // Independent Cartesian wall requests can run while every
            // first-layer and smoothing payload is in flight. A coordinated
            // wall rejection must drain these payloads before unwinding.
            std::exception_ptr wallFailure;
            if (!pass && schedule[TreeWalls])
                try
                {
                    SampleTreeWalls();
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("Cartesian wall sampling failed");
                    wallFailure = std::current_exception();
                }
            // Direct host transfers have all posted. Retire the complete
            // round before folding any failure into the next admission.
            for (auto &operation : posted)
                try
                {
                    operation.Wait();
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("FV cell scale halo failed");
                    if (!failure)
                        failure = std::current_exception();
                }
            // The wall provider already agreed this outcome on control.
            // Do not convert a checked rejection to an unchecked halo abort.
            if (wallFailure)
                std::rethrow_exception(wallFailure);
        }
        MPI::LocalStage(mpi, [&]
                        {
            if (failure)
                std::rethrow_exception(failure);
            produce(rounds);
            for (const auto &[slot, flags] : masks)
                Sample(slot, std::cref(flags)); }, "FV cell scale or wall sampling failed on another rank");
        if (schedule[WallImports])
            ParentColumns::Exchange(mpi, imports);
    }

    void ReconstructionSettings::Validate() const
    {
        functional.Validate();
        storage.Validate();
        cudaSweep.Validate();
        // Quadrature and polynomial degrees are independent numerical choices.
        // No degree+1 rule guarantees exact integration of the full functional.
        // Keep the supported-rule range; SVD handles the chosen discrete system.
        DNDS_check_throw_info(maxOrder >= 1 && maxOrder <= 3 && intOrder >= 1 && intOrder <= INT_ORDER_MAX &&
                                  cacheDiffBaseOrder >= 0 && cacheDiffBaseOrder <= 3 && sorBlockCells >= 0 &&
                                  std::isfinite(jacobiRelax) && jacobiRelax > 0 && jacobiRelax < 2 &&
                                  std::isfinite(bcWeight) && bcWeight >= 0 &&
                                  std::isfinite(svdTolerance) && svdTolerance >= 0 && svdTolerance <= 1 &&
                                  std::isfinite(svdAbsoluteTolerance) && svdAbsoluteTolerance >= 0 &&
                                  std::isfinite(WBAP_nStd) && WBAP_nStd > 0,
                              "invalid finite-volume reconstruction settings");
        for (const auto weight : boundaryDerivativeWeights)
            DNDS_check_throw_info(std::isfinite(weight) && weight >= 0, "invalid boundary derivative weight");
        for (const auto &[zone, weights] : boundaryZoneWeights)
            for (const auto weight : weights)
                DNDS_check_throw_info(std::isfinite(weight) && weight >= 0, "invalid zone boundary derivative weight");
    }
    FiniteVolumePlan FiniteVolumePlan::ConstructMetrics(ssp<UnstructuredMesh> mesh, FiniteVolumeMetricOptions options)
    {
        return ConstructMetricsImpl(std::move(mesh), std::move(options), nullptr, nullptr);
    }
    FiniteVolumePlan FiniteVolumePlan::ConstructMetricsImpl(ssp<UnstructuredMesh> mesh, FiniteVolumeMetricOptions options,
                                                            OptionalRef<const FiniteVolumePlan> source, OptionalRef<DerivedDataTransfer> transfer)
    {
        DNDS_check_throw_info(mesh, "finite-volume metrics require a mesh");
        const auto mpi = mesh->getMPI();
        using Slot = Detail::CellSmoothScalePreparation;
        std::vector<std::optional<Slot>> slots;
        MPI::LocalStage(mpi, [&]
                        {
            auto &slot = slots.emplace_back(std::in_place, std::move(mesh), std::move(options)).value();
            slot._import = source;
            slot._transition = transfer; });
        auto plans = Slot::BuildMixed(mpi, std::move(slots), {});
        return std::move(plans.front().value());
    }
    /// Assemble local geometry and register any imported values. The same
    /// body runs for every caller with an already admitted namespace.
    std::shared_ptr<Detail::FiniteVolumeData> FiniteVolumePlan::ConstructMetricsData(
        ssp<UnstructuredMesh> mesh, FiniteVolumeMetricOptions options, OptionalRef<const FiniteVolumePlan> source,
        OptionalRef<DerivedDataTransfer> transfer, std::shared_ptr<R::CommunicationContext> admitted, OptionalRef<Detail::ParentColumns> columns)
    {
        auto setupStage = options.progress.Stage("FV/metrics");
        DNDS_check_throw_info(mesh, "finite-volume metrics require a mesh");
        const auto mpi = mesh->getMPI();
        const int intOrder = options.integrationOrder;
        const int faceIntOrder = options.faceIntegrationOrder ? options.faceIntegrationOrder : intOrder;
        const int geomOrder = options.geometryOrder ? options.geometryOrder : INT_ORDER_MAX;
        const bool axisymmetric = options.axisymmetric;
        auto communication = std::move(admitted);
        DNDS_check_throw_info(communication && bool(source) == bool(columns) && (!source || transfer) &&
                                  communication->ChecksCollectivePreflight() == options.collectivePreflight,
                              "FV metrics require an admitted plan and explicit import columns");
        std::shared_ptr<Detail::FiniteVolumeData> data;
        {
            DNDS_check_throw_info(intOrder >= 1 && intOrder <= INT_ORDER_MAX, "invalid FV integration order");
            DNDS_check_throw_info(geomOrder >= 1 && geomOrder <= INT_ORDER_MAX, "invalid FV geometry integration order");
            DNDS_check_throw_info(faceIntOrder == 1 || faceIntOrder == intOrder, "FV face integration must be midpoint or the metric order");
            DNDS_check_throw_info(options.nIterCellSmoothScale >= 0, "negative FV cell smooth scale iteration count");
            auto read = mesh->AcquireRead(MeshReadRequirements::CellFlux());
            const auto view = read.HostView();
            IndexBounds::Cast<LocalIndex>(view.NumCellProc(), "CFV owned and ghost cell slots", mpi.rank);
            IndexBounds::Cast<LocalIndex>(view.NumFaceProc(), "CFV owned and ghost face slots", mpi.rank);
            DNDS_check_throw_info(view.Dimension() == 2 || view.Dimension() == 3, "FV requires 2D/3D geometry");
            DNDS_check_throw_info(!axisymmetric || view.Dimension() == 2, "axisymmetric metrics require planar 2D geometry, radius=y");
            if (axisymmetric && view.IsPeriodic())
                for (index iFace = 0; iFace < view.NumFaceProc(); ++iFace)
                {
                    const int zone = view.GetFaceZone(iFace);
                    if (!FaceIDIsPeriodic(zone))
                        continue;
                    const int frame = FaceIDIsPeriodicMain(zone) ? -zone : -zone - 3;
                    DNDS_check_throw_info(view.Periodic().rotation[frame].map().row(1).isApprox(tPoint::UnitY().transpose(), 1e-12) &&
                                              std::abs(view.Periodic().translation[frame].map()[1]) < 1e-12,
                                          "axisymmetric periodic transforms must preserve radius=y");
                }
            data = std::make_shared<Detail::FiniteVolumeData>(mesh, intOrder, faceIntOrder, geomOrder, axisymmetric, communication);
            data->options = options;
            if (options.activity)
            {
                auto &topology = data->Unstructured().topology;
                topology = topology->ActiveProjection(*options.activity, options.interfaceZone);
            }
            const index nCellProc = view.NumCellProc();
            data->Unstructured().cellVolume = R::Array<real>(R::RowLayout::Dense(nCellProc, 1));
            data->Unstructured().cellCent = R::Array<real>(R::RowLayout::Dense(nCellProc, 3));
            data->Unstructured().cellBary = R::Array<real>(R::RowLayout::Dense(nCellProc, 3));
            data->Unstructured().cellScale = R::Array<real>(R::RowLayout::Dense(nCellProc, 1));
            data->Unstructured().cellMaxLenScale = R::Array<real>(R::RowLayout::Dense(nCellProc, 1));
            data->Unstructured().cellVolume.SetName("CFV/metrics/cellVolume", DNDS_ALLOCATION_SITE());
            data->Unstructured().cellCent.SetName("CFV/metrics/cellCent", DNDS_ALLOCATION_SITE());
            data->Unstructured().cellBary.SetName("CFV/metrics/cellBary", DNDS_ALLOCATION_SITE());
            data->Unstructured().cellScale.SetName("CFV/metrics/cellScale", DNDS_ALLOCATION_SITE());
            data->Unstructured().cellMaxLenScale.SetName("CFV/metrics/cellMaxLenScale", DNDS_ALLOCATION_SITE());
            const index scaleRows = options.nIterCellSmoothScale ? view.NumCell() : 0;
            data->Unstructured().cellSmoothScaleFactors = R::Array<real>(R::RowLayout::Dense(scaleRows, 1));
            data->Unstructured().cellSmoothScaleFactors.SetName("CFV/metrics/cellSmoothScaleFactors", DNDS_ALLOCATION_SITE());
            data->Unstructured().radialMoment = R::Array<real>(R::RowLayout::Dense(axisymmetric ? nCellProc : 0, 3));
            data->Unstructured().radialMoment.SetName("CFV/metrics/radialMoment", DNDS_ALLOCATION_SITE());
            auto radialWrite = data->Unstructured().radialMoment.Write();
            const auto radial = radialWrite.View<R::FixedRows<3>>();
            data->Unstructured().faceOffsets = R::Array<LocalIndex>(R::RowLayout::Dense(view.NumFaceProc() + 1, 1));
            data->Unstructured().faceOffsets.SetName("CFV/metrics/faceOffsets", DNDS_ALLOCATION_SITE());
            auto offsets = data->Unstructured().faceOffsets.Write();
            auto offset = offsets.View<R::FixedRows<1>>();
            std::vector<index> facePointCounts(static_cast<size_t>(view.NumFaceProc()));
            OMP::ForSetupRows(0, view.NumFaceProc(), [&](index iFace)
                              { facePointCounts[size_t(iFace)] = Quadrature(view.GetFaceElement(iFace), faceIntOrder).GetNumPoints(); });
            const index count = OMP::ExclusivePrefixRows<LocalIndex>(
                view.NumFaceProc(), [&](index iFace) noexcept
                { return facePointCounts[size_t(iFace)]; },
                [&](index iFace, index value) noexcept
                { offset(iFace, 0) = value; }, "CFV face quadrature offsets");
            data->Unstructured().faceQuadrature = R::Array<real>(R::RowLayout::Dense(count, 7));
            data->Unstructured().faceQuadrature.SetName("CFV/metrics/faceQuadrature", DNDS_ALLOCATION_SITE());
            auto volWrite = data->Unstructured().cellVolume.Write();
            auto centWrite = data->Unstructured().cellCent.Write();
            auto baryWrite = data->Unstructured().cellBary.Write();
            auto scaleWrite = data->Unstructured().cellScale.Write();
            auto maxLenWrite = data->Unstructured().cellMaxLenScale.Write();
            const auto cellVol = volWrite.View<R::FixedRows<1>>();
            const auto cellCent = centWrite.View<R::FixedRows<3>>();
            const auto cellBary = baryWrite.View<R::FixedRows<3>>();
            const auto cellScale = scaleWrite.View<R::FixedRows<1>>();
            const auto cellMaxLen = maxLenWrite.View<R::FixedRows<1>>();
            // Immutable process-wide shape tables are fully constructed before
            // this setup. Each worker owns coordinates and integration scratch.
            OMP::ForSetupRows(source ? view.NumCell() : 0, nCellProc, [&](index iCell)
                              {
                tSmallCoords coords;
                view.GetCoordsOnCell(iCell, coords);
                const auto element = view.GetCellElement(iCell);
                const tPoint cent = PPhysicsCoordD01Nj(coords, Geom::Elem::GetCachedShapeAtQuadrature(element.type, 1, 0));
                // Single quadrature loop at geomOrder (default INT_ORDER_MAX) computes
                // volume, barycenter, axisymmetric radial moment, and principal-axis inertia
                // in cell-center-shifted coordinates (avoiding origin-offset cancellation).
                const Quadrature geomQuad(element, geomOrder);
                real volume = 0.;
                real plainVolume = 0.;
                tPoint baryRel = tPoint::Zero();
                tPoint plainMomentRel = tPoint::Zero();
                tJacobi rawInertiaRel = tJacobi::Zero();
                for (int iG = 0; iG < geomQuad.GetNumPoints(); ++iG)
                {
                    const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, geomOrder, iG);
                    const real det = CellJacobianDet(view.Dimension(), coords, shape);
                    DNDS_check_throw_info(std::isfinite(det) && det > 0, "FV cell has nonpositive Jacobian");
                    const tPoint p = PPhysicsCoordD01Nj(coords, shape);
                    DNDS_check_throw_info(!axisymmetric || p[1] >= 0, "negative axisymmetric radius");
                    const real plainWeight = det * geomQuad.GetWeight(iG);
                    const real weighted = plainWeight * (axisymmetric ? p[1] : 1.);
                    const tPoint q = p - cent;
                    plainVolume += plainWeight;
                    plainMomentRel += q * plainWeight;
                    // Legacy inertia uses geometric Jacobian even in radial integration.
                    rawInertiaRel += (q * q.transpose()) * plainWeight;
                    volume += weighted;
                    baryRel += q * weighted;
                }
                DNDS_check_throw_info(std::isfinite(volume) && volume > 0, "nonpositive FV cell volume");
                const tPoint baryOffset = baryRel / volume;
                const tPoint bary = cent + baryOffset;
                if (axisymmetric)
                    for (int d = 0; d < 3; ++d)
                        radial(iCell, d) = (plainMomentRel[d] - plainVolume * baryOffset[d]) / volume;
                const tSmallCoords coordsFromBary = coords.colwise() - bary;
                const tPoint box = coordsFromBary.array().abs().rowwise().maxCoeff();
                const real scale = box.head(view.Dimension()).maxCoeff();
                // Parallel-axis shift from cent to bary (all terms O(h^2)).
                tJacobi inertia = (rawInertiaRel - plainMomentRel * baryOffset.transpose() -
                                   baryOffset * plainMomentRel.transpose() +
                                   plainVolume * (baryOffset * baryOffset.transpose())) /
                                  volume;
                inertia = 0.5 * (inertia + inertia.transpose());
                tJacobi frame = tJacobi::Identity();
                if (view.Dimension() == 3)
                    frame = HardEigen::Eigen3x3RealSymPrincipalFrame(inertia);
                else
                    frame({0, 1}, {0, 1}) = HardEigen::Eigen2x2RealSymPrincipalFrame(inertia({0, 1}, {0, 1}));
                const tSmallCoords centered = frame.transpose() * coordsFromBary;
                const tPoint halfBox = centered.array().abs().rowwise().maxCoeff();
                const real maxLenScale = 2.0 * halfBox.head(view.Dimension()).maxCoeff();
                DNDS_check_throw_info(std::isfinite(volume) && scale > 0 &&
                                          std::isfinite(maxLenScale) && maxLenScale > 0,
                                      "invalid FV cell geometry");
                cellVol(iCell, 0) = volume;
                for (int d = 0; d < 3; ++d)
                    cellCent(iCell, d) = cent[d], cellBary(iCell, d) = bary[d];
                cellScale(iCell, 0) = scale;
                cellMaxLen(iCell, 0) = maxLenScale; });
            auto points = data->Unstructured().faceQuadrature.Write();
            const auto point = points.View<R::FixedRows<7>>();
            data->Unstructured().faceCent = R::Array<real>(R::RowLayout::Dense(view.NumFaceProc(), 3));
            data->Unstructured().faceMeanNorm = R::Array<real>(R::RowLayout::Dense(view.NumFaceProc(), 3));
            data->Unstructured().faceArea = R::Array<real>(R::RowLayout::Dense(view.NumFaceProc(), 1));
            data->Unstructured().faceCent.SetName("CFV/metrics/faceCent", DNDS_ALLOCATION_SITE());
            data->Unstructured().faceMeanNorm.SetName("CFV/metrics/faceMeanNorm", DNDS_ALLOCATION_SITE());
            data->Unstructured().faceArea.SetName("CFV/metrics/faceArea", DNDS_ALLOCATION_SITE());
            data->Unstructured().facePeriodicCodes = R::Array<uint8_t>(R::RowLayout::Dense(view.IsPeriodic() ? view.NumFaceProc() : 0, 1));
            data->Unstructured().periodicParameters = R::Array<FacePeriodicParameters>(R::RowLayout::Dense(1, 1));
            data->Unstructured().facePeriodicCodes.SetName("CFV/metrics/facePeriodicCodes", DNDS_ALLOCATION_SITE());
            data->Unstructured().periodicParameters.SetName("CFV/metrics/periodicParameters", DNDS_ALLOCATION_SITE());
            auto periodicWrite = data->Unstructured().periodicParameters.Write();
            auto codesWrite = data->Unstructured().facePeriodicCodes.Write();
            const auto parameters = periodicWrite.View<R::FixedRows<1>, false>();
            const auto codes = codesWrite.View<R::FixedRows<1>, false>();
            parameters(0, 0).generators = view.Periodic();
            parameters(0, 0).rotatedGenerators = 0;
            for (int generator = 1; generator <= 3; ++generator)
                if (!(view.Periodic().rotation[generator].map().array() == tGPoint::Identity().array()).all())
                    parameters(0, 0).rotatedGenerators |= uint8_t(1) << (generator - 1);
            auto faceCentWrite = data->Unstructured().faceCent.Write();
            auto faceNormWrite = data->Unstructured().faceMeanNorm.Write();
            auto faceAreaWrite = data->Unstructured().faceArea.Write();
            const auto fCent = faceCentWrite.View<R::FixedRows<3>>();
            const auto fNorm = faceNormWrite.View<R::FixedRows<3>>();
            const auto fArea = faceAreaWrite.View<R::FixedRows<1>>();
            OMP::ForSetupRows(0, view.NumFaceProc(), [&](index iFace)
                              {
                if (view.IsPeriodic())
                {
                    const int zone = view.GetFaceZone(iFace);
                    // The zone encodes the canonical parent-zero -> parent-one
                    // map even if the local own-side Pbi is the base image.
                    codes(iFace, 0) = FaceIDIsPeriodicMain(zone) ? uint8_t(-zone)
                                        : FaceIDIsPeriodicDonor(zone) ? uint8_t(-zone) : 0;
                    DNDS_check_throw_info(codes(iFace, 0) < uint8_t(FacePeriodicCode::Composed),
                                          "a composed face transform requires an explicit shared registry");
                }
                tSmallCoords coords;
                view.GetCoordsOnFace(iFace, coords);
                const auto element = view.GetFaceElement(iFace);
                real integratedArea = 0;
                tPoint integratedNormal = tPoint::Zero(), geometricNormal = tPoint::Zero();
                {
                    // With midpoint RHS, put the integrated area and mean
                    // normal into its one sample, including curved faces.
                    const int faceMeasureOrder = intOrder == 1 ? geomOrder : intOrder;
                    const Quadrature measure(element, faceMeasureOrder);
                    for (int iG = 0; iG < measure.GetNumPoints(); ++iG)
                    {
                        const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, faceMeasureOrder, iG);
                        const auto jacobian = ShapeJacobianCoordD01Nj(coords, shape);
                        const tPoint normal = view.Dimension() == 2 ? FacialJacobianToNormVec<2>(jacobian) : FacialJacobianToNormVec<3>(jacobian);
                        const auto position = PPhysicsCoordD01Nj(coords, shape);
                        const real det = normal.norm();
                        DNDS_check_throw_info(std::isfinite(det) && det > 0, "FV face has zero measure");
                        DNDS_check_throw_info(!axisymmetric || position[1] >= 0, "negative axisymmetric face radius");
                        const real weight = measure.GetWeight(iG) * (axisymmetric ? position[1] : 1.);
                        integratedArea += det * weight;
                        integratedNormal += normal * weight;
                        geometricNormal += normal * measure.GetWeight(iG);
                        // Reuse this geometry pass for high-order RHS records.
                        // The midpoint record is filled after integrating the
                        // scalar area and mean normal; it needs no second pass.
                        if (faceIntOrder != 1)
                        {
                            const index iPoint = offset(iFace, 0) + iG;
                            for (int d = 0; d < 3; ++d)
                                point(iPoint, d) = position[d], point(iPoint, d + 3) = normal[d] / det;
                            point(iPoint, 6) = det * weight;
                        }
                    }
                    DNDS_check_throw_info(std::isfinite(integratedArea) && integratedArea >= 0, "invalid integrated face measure");
                }
                const tPoint center = PPhysicsCoordD01Nj(coords, Geom::Elem::GetCachedShapeAtQuadrature(element.type, 1, 0));
                // A face on the symmetry axis has zero weighted area but still
                // needs a valid geometric direction for boundary evaluation.
                if (axisymmetric && integratedArea == 0)
                    integratedNormal = geometricNormal;
                const real normalLength = integratedNormal.norm();
                DNDS_check_throw_info(std::isfinite(normalLength) && normalLength > 0, "degenerate FV mean face normal");
                integratedNormal /= normalLength;
                for (int d = 0; d < 3; ++d)
                    fCent(iFace, d) = center[d], fNorm(iFace, d) = integratedNormal[d];
                fArea(iFace, 0) = integratedArea;
                if (faceIntOrder == 1)
                {
                    const index iPoint = offset(iFace, 0);
                    for (int d = 0; d < 3; ++d)
                        point(iPoint, d) = center[d], point(iPoint, d + 3) = integratedNormal[d];
                    point(iPoint, 6) = integratedArea;
                } });
        }
        if (source)
        {
            const auto move = [&](const R::Array<real> &old, R::Array<real> &next, index width, const std::string &name)
            {
                columns->Add(old, next, width);
                transfer->Record(name, IndexBounds::Multiply<uint64_t>(transfer->Cells().DestinationRows(), width * sizeof(real), "cell metric bytes"), true);
            };
            move(source->_data->Unstructured().cellVolume, data->Unstructured().cellVolume, 1, "FV/cellVolume");
            move(source->_data->Unstructured().cellCent, data->Unstructured().cellCent, 3, "FV/cellCent");
            move(source->_data->Unstructured().cellBary, data->Unstructured().cellBary, 3, "FV/cellBary");
            move(source->_data->Unstructured().cellScale, data->Unstructured().cellScale, 1, "FV/cellScale");
            move(source->_data->Unstructured().cellMaxLenScale, data->Unstructured().cellMaxLenScale, 1, "FV/cellMaxLenScale");
            if (axisymmetric)
                move(source->_data->Unstructured().radialMoment, data->Unstructured().radialMoment, 3, "FV/radialMoment");
        }
        if (!options.wbapMirrorZones.empty())
        {
            // Every physical face counts toward the canonical boundary row, including excluded zones.
            const auto read = data->Unstructured().topology->AcquireRead();
            const auto view = read.View();
            DNDS::SortUnique(options.wbapMirrorZones);
            std::vector<std::uint8_t> flags;
            std::vector<LocalIndex> starts(data->cells.NumOwned());
            bool selected = false;
            for (index cell = 0; cell < data->cells.NumOwned(); ++cell)
            {
                starts[cell] = IndexBounds::Cast<LocalIndex>(flags.size(), "CFV boundary flag rows", mpi.rank);
                const auto faces = view.CellFaces(cell);
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                {
                    const auto face = faces[slot];
                    if (view.CellFaceOther(cell, face, slot) != UnInitIndex)
                        continue;
                    const bool mirror = std::binary_search(options.wbapMirrorZones.begin(), options.wbapMirrorZones.end(), view.GetFaceZone(face));
                    selected |= mirror;
                    flags.push_back(WithBoundaryFlag(0, BoundaryFaceFlag::WBAPMirror, mirror));
                }
            }
            if (selected)
            {
                const auto rows = IndexBounds::Cast<LocalIndex>(flags.size(), "CFV boundary flag rows", mpi.rank);
                R::Array<std::uint8_t> values(R::RowLayout::Dense(rows, 1));
                R::Array<LocalIndex> first(R::RowLayout::Dense(starts.size(), 1));
                {
                    auto v = values.Write();
                    auto f = first.Write();
                    std::copy(flags.begin(), flags.end(), v.View().data);
                    std::copy(starts.begin(), starts.end(), f.View().data);
                }
                data->Unstructured().boundaryFlags = std::make_shared<Detail::FiniteVolumeData::BoundaryFlags>(
                    std::move(options.wbapMirrorZones), std::move(values), std::move(first), data->Unstructured().faceMeanNorm, R::ExecutionContext::Host());
            }
        }
        FiniteVolumePlan plan(data);
        auto quadratureRequests = options.cellQuadratures;
        if (options.wallDistance)
            quadratureRequests.push_back({options.wallDistance->integrationOrder, true, false, false});
        PrepareCellQuadratures(*data, quadratureRequests, source ? plan.NumCell() : 0);
        if (source)
            for (auto &entry : data->Unstructured().cellQuadratures)
            {
                const auto order = entry.first;
                auto &quadrature = entry.second;
                const auto &old = source->VolumeQuadrature(order);
                const auto label = "FV/volumeQ" + std::to_string(order);
                const auto queue = [&](const auto &before, auto &after, index width, const std::string &name)
                {
                    const auto n = columns->AddChildren(before, after, width, old.Offsets(), quadrature.Offsets());
                    transfer->Record(label + "/" + name, IndexBounds::Multiply<uint64_t>(n, width * sizeof(real), "volume sample bytes"), true);
                };
                if (quadrature._request.coordinates)
                    queue(old.Points(), quadrature._points, 3, "points");
                if (quadrature._request.weights)
                    queue(old.Weights(), quadrature._weights, 1, "weights");
            }
        if (transfer)
        {
            if (!source)
                transfer->Record("FV/cellGeometry", 0, false, "rebuild policy");
            transfer->Record("FV/faceGeometry", 0, false, "rebuild canonical face order and active sides");
        }
        if (options.facePenaltyDistances && !columns)
            ConstructFacePenaltyDistances(plan, data->Unstructured().facePenaltyDistances);
        if (options.nIterCellSmoothScale && columns)
        {
            columns->Add(source->_data->Unstructured().cellSmoothScaleFactors, data->Unstructured().cellSmoothScaleFactors, 1);
            transfer->Record("FV/cellSmoothScaleFactors", IndexBounds::Multiply<uint64_t>(plan.NumCell(), sizeof(real), "smooth scale bytes"), true);
        }
        return data;
    }
    void FiniteVolumePlan::Validate() const
    {
        DNDS_check_throw_info(_data, "finite-volume plan was moved");
        _data->Validate();
    }
    FiniteVolumeRead FiniteVolumePlan::AcquireRead(R::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(context.device == Device(), "FV metric read context differs from placement");
        return FiniteVolumeRead(_data, context);
    }
    const R::Array<real> &FiniteVolumePlan::CellVolumes() const { return _data->Unstructured().cellVolume; }
    const R::Array<real> &FiniteVolumePlan::CellCenters() const { return _data->Unstructured().cellCent; }
    const R::Array<real> &FiniteVolumePlan::CellBarycenters() const { return _data->Unstructured().cellBary; }
    const R::Array<real> &FiniteVolumePlan::CellScales() const { return _data->Unstructured().cellScale; }
    const R::Array<real> &FiniteVolumePlan::CellMaxLenScale() const { return _data->Unstructured().cellMaxLenScale; }
    const R::Array<real> &FiniteVolumePlan::CellSmoothScaleFactors() const
    {
        static const R::Array<real> absent;
        return _data->IsUnstructured() ? _data->Unstructured().cellSmoothScaleFactors : absent;
    }
    int FiniteVolumePlan::CellSmoothScaleIterations() const { return _data->options.nIterCellSmoothScale; }
    const R::Array<real> &FiniteVolumePlan::FacePenaltyDistances() const { return _data->Unstructured().facePenaltyDistances; }
    const std::optional<WallDistanceSamples> &FiniteVolumePlan::WallDistance() const
    {
        return std::visit([](const auto &payload) -> const std::optional<WallDistanceSamples> &
                          { return payload.wallDistance; }, _data->payload);
    }
    const R::Array<LocalIndex> &FiniteVolumePlan::CellFaceOffsets() const
    {
        Validate();
        std::call_once(_data->Unstructured().cellFaceOffsetsOnce, [&]
                       {
            if (_data->Unstructured().cellFaceOffsets)
                return;
            const auto meshRead = _data->Unstructured().mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto mesh = meshRead.HostView();
            std::optional<Geom::TreeOverset::ActiveCellFaces::Read> active;
            if (_data->options.activity)
                active.emplace(_data->options.activity->AcquireRead());
            const auto activity = active ? active->HostView() : Geom::TreeOverset::ActiveCellFacesView{};
            R::Array<LocalIndex> offsets(R::RowLayout::Dense(NumCell() + 1, 1));
            {
                auto write = offsets.Write();
                const auto values = write.View<R::FixedRows<1>>();
                OMP::ExclusivePrefixRows<LocalIndex>(NumCell(),
                    [&](index row) -> index { return active ? index(activity.CellFaces(row).size()) : index(mesh.CellFaces(row).size()); },
                    [&](index row, index value) { values(row, 0) = value; },
                    "CFV owned cell-face incidence offsets");
            }
            if (Device() != R::Device::Host())
                offsets = offsets.To(Device(), {Device(), nullptr});
            offsets.SetName("CFV/metrics/cellFaceOffsets", DNDS_ALLOCATION_SITE());
            _data->Unstructured().cellFaceOffsets.emplace(std::move(offsets)); });
        return *_data->Unstructured().cellFaceOffsets;
    }
    const R::Array<real> &FiniteVolumePlan::FaceQuadrature() const { return _data->Unstructured().faceQuadrature; }
    const R::Array<real> &FiniteVolumePlan::FaceCenters() const { return _data->Unstructured().faceCent; }
    const R::Array<real> &FiniteVolumePlan::FaceMeanNormals() const { return _data->Unstructured().faceMeanNorm; }
    BoundaryFaceFlagsView FiniteVolumePlan::BoundaryFlags() const
    {
        return _data->Unstructured().boundaryFlags ? _data->Unstructured().boundaryFlags->View() : BoundaryFaceFlagsView{};
    }
    bool FiniteVolumePlan::SameBoundaryFlags(const FiniteVolumePlan &other) const
    {
        if (IsCartesian() || other.IsCartesian())
            return IsCartesian() && other.IsCartesian() && _data->options.wbapMirrorZones == other._data->options.wbapMirrorZones;
        const auto &a = _data->Unstructured().boundaryFlags;
        const auto &b = other._data->Unstructured().boundaryFlags;
        return a == b || (a && b && a->zones == b->zones);
    }
    const R::Array<real> &FiniteVolumePlan::FaceAreas() const { return _data->Unstructured().faceArea; }
    const R::Array<real> &FiniteVolumePlan::RadialMoments() const { return _data->Unstructured().radialMoment; }
    const R::Array<LocalIndex> &FiniteVolumePlan::FaceOffsets() const { return _data->Unstructured().faceOffsets; }
    const R::Array<uint8_t> &FiniteVolumePlan::FacePeriodicCodes() const { return _data->Unstructured().facePeriodicCodes; }
    std::optional<R::Array<index>> FiniteVolumePlan::SharedFaceNeighbors() const
    {
        Validate();
        return _data->Unstructured().topology->SharedOwnedNeighbors();
    }
    R::Array<index> FiniteVolumePlan::PackedFaceNeighbors(index incidences) const
    {
        Validate();
        return _data->Unstructured().topology->PackedOwnedNeighbors(incidences);
    }
    const R::Array<FacePeriodicParameters> &FiniteVolumePlan::PeriodicParameters() const { return _data->Unstructured().periodicParameters; }
    FiniteVolumeTopologyRead FiniteVolumePlan::AcquireTopologyRead() const
    {
        Validate();
        return FiniteVolumeTopologyRead(_data);
    }
    MeshReadAccess FiniteVolumePlan::AcquireMeshRead(bool wallDistance) const
    {
        auto requirements = MeshReadRequirements::CellFlux();
        requirements.wallDistance = wallDistance;
        auto guard = _data->Unstructured().mesh->AcquireRead(requirements);
        Validate(); // The retained generation excludes mutation during validation.
        return guard;
    }
    R::Device FiniteVolumePlan::Device() const { return _data->Device(); }
    FiniteVolumePlan FiniteVolumePlan::PlacedReconstructionGeometry(R::Device device, R::ExecutionContext context,
                                                                    bool full, bool centers, bool facePrefix, bool mirror) const
    {
        if (full)
            return Placed(device, context);
        (void)CellFaceOffsets();
        auto selected = std::make_shared<Detail::FiniteVolumeData>(*_data);
        const auto clear = [](auto &array)
        { array = R::Array<typename std::decay_t<decltype(array)>::value_type>(array.Layout().WithRowCount(0)); };
        clear(selected->Unstructured().cellVolume);
        clear(selected->Unstructured().cellBary);
        clear(selected->Unstructured().cellMaxLenScale);
        clear(selected->Unstructured().cellSmoothScaleFactors);
        clear(selected->Unstructured().radialMoment);
        clear(selected->Unstructured().faceQuadrature);
        clear(selected->Unstructured().faceCent);
        clear(selected->Unstructured().faceArea);
        clear(selected->Unstructured().facePenaltyDistances);
        clear(selected->Unstructured().facePeriodicCodes);
        clear(selected->Unstructured().periodicParameters);
        if (!centers)
        {
            clear(selected->Unstructured().cellCent);
            clear(selected->Unstructured().cellScale);
        }
        if (!facePrefix)
            selected->Unstructured().faceOffsets = R::Array<LocalIndex>(R::RowLayout::Dense(0, 1));
        if (!mirror)
        {
            selected->Unstructured().boundaryFlags.reset();
            clear(selected->Unstructured().faceMeanNorm);
        }
        selected->Unstructured().wallDistance.reset();
        selected->Unstructured().cellQuadratures.clear();
        selected->Unstructured().topology.reset();
        // This private publication is used only through the requested VR
        // capabilities. It owns exactly their geometry, including the shared
        // incidence prefix; a sweep-only placement does not upload full FV.
        return FiniteVolumePlan(std::move(selected)).Placed(device, context);
    }
    FiniteVolumePlan FiniteVolumePlan::Placed(R::Device device, R::ExecutionContext context) const
    {
        Validate();
        if (device == Device())
        {
            DNDS_check_throw_info(context.device == device, "FV placement context differs from unchanged placement");
            return *this;
        }
        if (IsCartesian())
            (void)CellWorkPartition();
        auto data = std::make_shared<Detail::FiniteVolumeData>(*_data, device, context);
        data->Validate();
        return FiniteVolumePlan(std::move(data));
    }
    index FiniteVolumePlan::NumCell() const { return _data->cells.NumOwned(); }
    MPI_Comm FiniteVolumePlan::Communicator() const { return _data->communication->Communicator(); }
    index FiniteVolumePlan::NumCellProc() const { return _data->cells.NumLocal(); }
    index FiniteVolumePlan::NumFaceProc() const { return _data->NumFaces(); }
    int FiniteVolumePlan::Dimension() const { return _data->dim; }
    bool FiniteVolumePlan::Axisymmetric() const { return _data->axisymmetric; }
    const EntitySpace &FiniteVolumePlan::Cells() const { return _data->cells; }
    FVField FiniteVolumePlan::BuildField(index width) const
    {
        Validate();
        DNDS_check_throw_info(width > 0, "FV field width must be positive");
        FVField field(_data->dofs, R::RowLayout::Dense(NumCell(), width), Device());
        // Runtime allocation publishes zero-initialized device buffers. Keep
        // the existing explicit CPU initialization/version behavior unchanged.
        if (Device() == R::Device::Host())
            Detail::Zero(field);
        return field;
    }
    FVField FiniteVolumePlan::BuildField(R::RowLayout prototype) const
    {
        return BuildField(std::move(prototype), Device());
    }
    FVField FiniteVolumePlan::BuildField(R::RowLayout prototype, R::Device device) const
    {
        Validate();
        DNDS_check_throw_info(!prototype.IsVariable() && prototype.Width() > 0, "FV fields require a uniform physical table");
        return FVField(_data->dofs, std::move(prototype), device);
    }
    void FiniteVolumePlan::ValidateField(const FVField &field, index width) const
    {
        Validate();
        field.Validate();
        DNDS_check_throw_info(field.Space().Same(_data->dofs) && index(field.Width()) == width && field.Device() == Device(),
                              "FV field belongs to another plan/order or has the wrong width/placement");
    }
    const R::RowTransferPlan &FiniteVolumePlan::HaloRoute() const
    {
        Validate();
        return _data->halo.value();
    }
    R::TransferBinding FiniteVolumePlan::BindHalo(FVField &field, R::TransferOptions options) const
    {
        _data->communication->LocalStage([&]
                                         { ValidateField(field, field.Width()); });
        const auto transport = options.provider ? R::TransferTransport::DevicePacked : R::TransferTransport::Direct;
        return R::PayloadPlan(*_data->halo, field.Owned().Layout(), field.Ghost().Layout(), R::ElementSchema::Arithmetic<real>())
            .Bind(field.Owned(), field.Ghost(), transport, std::move(options));
    }
    Algebra::DofHalo<> FiniteVolumePlan::BindTrackedHalo(FVField &field, R::TransferOptions options) const
    {
        _data->communication->LocalStage([&]
                                         { ValidateField(field, field.Width()); });
        const auto transport = options.provider ? R::TransferTransport::DevicePacked : R::TransferTransport::Direct;
        return Algebra::DofHalo<>(field, *_data->halo, std::move(options), transport);
    }
    real FiniteVolumePlan::GetCellVol(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellVolume.Read();
            return read.View<R::FixedRows<1>, true>()(cell, 0);
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellVol(cell); });
    }
    tPoint FiniteVolumePlan::GetCellCent(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellCent.Read();
            const auto view = read.View<R::FixedRows<3>, true>();
            return {view(cell, 0), view(cell, 1), view(cell, 2)};
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellCent(cell); });
    }
    tPoint FiniteVolumePlan::GetCellBary(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellBary.Read();
            const auto view = read.View<R::FixedRows<3>, true>();
            return {view(cell, 0), view(cell, 1), view(cell, 2)};
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellBary(cell); });
    }
    real FiniteVolumePlan::GetCellScale(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellScale.Read();
            return read.View<R::FixedRows<1>, true>()(cell, 0);
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellScale(cell); });
    }
    real FiniteVolumePlan::GetCellMaxLenScale(index cell) const
    {
        Validate();
        DNDS_check_throw_info(cell >= 0 && cell < NumCellProc(), "FV cell index outside local space");
        if (_data->IsUnstructured())
        {
            const auto read = _data->Unstructured().cellMaxLenScale.Read();
            return read.View<R::FixedRows<1>, true>()(cell, 0);
        }
        return AcquireRead().VisitTyped([&](const auto &view)
                                        { return view.GetCellMaxLenScale(cell); });
    }
    Runtime::Array<real> FiniteVolumePlan::BuildCellMaxLenScale() const
    {
        Validate();
        DNDS_check_throw_info(Device() == R::Device::Host(), "BuildCellMaxLenScale requires host FV metrics");
        (void)_data->Unstructured();
        Runtime::Array<real> result(Runtime::RowLayout::Dense(NumCellProc(), 1));
        result.SetName("CFV/metrics/cellMaxLengthScale", DNDS_ALLOCATION_SITE());
        const auto read = _data->Unstructured().cellMaxLenScale.Read();
        auto write = result.Write();
        const auto src = read.View<R::FixedRows<1>>();
        const auto dst = write.View<R::FixedRows<1>>();
        OMP::ForRows(0, NumCellProc(), [&](index iCell)
                     { dst(iCell, 0) = src(iCell, 0); });
        return result;
    }
}
