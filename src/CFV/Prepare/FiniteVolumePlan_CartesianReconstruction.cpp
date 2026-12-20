#include "CFV/Detail/CartesianReconstruction.hpp"
#include "CFV/Detail/CartesianRadialReconstructionKernels.hpp"
#include "DNDS/Core/Permutation.hpp"
#include "Geom/Setup/RecordBatch.hpp"

namespace DNDS::CFV
{
    namespace R = Runtime;
    VariationalReconstructionPlan VariationalReconstructionPlan::ConstructCartesianRecCoeff(
        FiniteVolumePlan metrics, ReconstructionSettings settings, ReconstructionCapabilities capabilities,
        Diagnostics::SetupProgress progress, bool packRaw)
    {
        auto stage = progress.Stage("VR/CartesianSharedTemplates");
        const auto communication = metrics.Communication();
        std::shared_ptr<Detail::ReconstructionData> data;
        communication->LocalStage([&]
                                  {
            metrics.Validate();
            settings.Validate();
            DNDS_check_throw_info(metrics.Device() == R::Device::Host(), "prepare Cartesian reconstruction on the host");
            DNDS_check_throw_info(settings.intOrder == metrics._data->intOrder && settings.intOrder == metrics._data->faceIntOrder,
                                  "Cartesian reconstruction requires matching cell/face quadrature orders"); });
        // Exact agreement precedes publication and every transfer; valid but
        // different rules/weights on adjacent ranks cannot silently coexist.
        nlohmann::ordered_json controls;
        communication->LocalStage([&]
                                  { controls = settings; controls["capabilities"] = capabilities.Mask(); controls["pack_raw_on_host"] = packRaw; });
        Geom::Setup::AgreeControl(communication, controls.dump());
        communication->LocalStage([&]
                                  { std::visit([&](const auto &geometry)
                                               {
                using Geometry = std::decay_t<decltype(geometry)>;
                if constexpr (!std::is_same_v<Geometry, Detail::UnstructuredFiniteVolumeData>)
                {
                    constexpr int dim = std::is_same_v<Geometry, Detail::CartesianFiniteVolumeData<2>> ? 2 : 3;
                    const auto read = metrics.AcquireRead();
                    CartesianFiniteVolumeView<dim> metric;
                    read.VisitTyped([&](const auto &view)
                                    { if constexpr (std::is_same_v<std::decay_t<decltype(view)>, CartesianFiniteVolumeView<dim>>) metric = view; });
                    const auto mesh = metric.mesh;
                    const auto topology = metric.NumericalTopology();
                    auto payload = std::make_shared<Detail::CartesianReconstructionData>(
                        Detail::CartesianReconstructionBank<dim>::Build(topology, settings, geometry.faceRule, capabilities,
                                                                       metrics._data->options.wbapMirrorZones, metric.axisymmetric));
                    if (metric.axisymmetric)
                    {
                        Detail::CartesianRadialReconstructionParameters recipe;
                        recipe.functional = Math::EffectiveReconstructionFunctional(settings.functional, settings.HQMWeights);
                        recipe.bcWeight = settings.bcWeight;
                        recipe.relativeCutoff = settings.svdTolerance;
                        recipe.absoluteCutoff = settings.svdAbsoluteTolerance;
                        recipe.raw = settings.storage.Raw();
                        recipe.rawBFP32 = packRaw && settings.storage.PackedRawB();
                        recipe.inverseFP32 = packRaw && settings.storage.PackedInverse();
                        recipe.inverseTriangle = settings.storage.inverseTriangle;
                        payload->radialParameters = R::Array<Detail::CartesianRadialReconstructionParameters>(R::RowLayout::Dense(1, 1));
                        { auto write = payload->radialParameters.Write(); write.View()(0, 0) = recipe; }
                        const auto shared = std::get<Detail::CartesianReconstructionBank<dim>>(payload->bank).AcquireRead();
                        index classes = 0;
                        for (index row = 0; row < shared.View().boundaryZones.RowCount(); ++row)
                            classes = std::max(classes, index(shared.View().boundaryZones(row, 1)));
                        payload->radialBoundaryWeights = R::Array<real>(R::RowLayout::Dense(classes, 4));
                        {
                            auto write = payload->radialBoundaryWeights.Write();
                            for (index row = 0; row < shared.View().boundaryZones.RowCount(); ++row)
                            {
                                const int zone = shared.View().boundaryZones(row, 0);
                                const index target = index(shared.View().boundaryZones(row, 1)) - 1;
                                const auto found = settings.boundaryZoneWeights.find(zone);
                                const auto &weights = found == settings.boundaryZoneWeights.end() ? settings.boundaryDerivativeWeights : found->second;
                                for (int order = 0; order < 4; ++order) write.View()(target, order) = weights[order];
                            }
                        }
                        const auto palette = payload->radialBoundaryWeights.Read();
                        const bool needsOperator = capabilities.sweeps || capabilities.linearSystem ||
                            capabilities.localPreconditioner || capabilities.inverseDiagnostics;
                        for (index cell = 0; needsOperator && cell < mesh.ownedCells; ++cell)
                            if (topology.IsActive(cell))
                            {
                                Detail::CartesianRadialReconstructionRow<dim> row;
                                DNDS_check_throw_info(row.PrepareCell(metric, shared.View(), recipe, palette.View(), cell,
                                    capabilities.sweeps || capabilities.localPreconditioner || capabilities.inverseDiagnostics),
                                    "radial Cartesian reconstruction has an invalid/nonconvergent physical operator");
                            }
                        payload->radialParameters.SetName("CFV/Cartesian/radialParameters", DNDS_ALLOCATION_SITE());
                        payload->radialBoundaryWeights.SetName("CFV/Cartesian/radialBoundaryWeights", DNDS_ALLOCATION_SITE());
                    }
                    if (capabilities.sweeps && !metric.axisymmetric)
                    {
                        const auto bankRead = std::get<Detail::CartesianReconstructionBank<dim>>(payload->bank).AcquireRead();
                        payload->sweeps.emplace(Detail::CartesianSweepStorage::Build(bankRead.View(), topology, settings.storage, packRaw));
                    }
                    std::vector<LocalIndex> boundaries;
                    for (index cell = 0; cell < mesh.ownedCells; ++cell)
                        if (topology.IsActive(cell))
                        {
                            const auto faces = topology.Faces(cell);
                            for (rowsize slot = 0; slot < faces.size(); ++slot)
                                if (topology.Other(cell, faces[slot], slot) == UnInitIndex)
                                    boundaries.push_back(IndexBounds::Cast<LocalIndex>(faces[slot], "Cartesian boundary face"));
                        }
                    std::sort(boundaries.begin(), boundaries.end());
                    DNDS_check_throw_info(std::adjacent_find(boundaries.begin(), boundaries.end()) == boundaries.end(),
                                          "Cartesian physical boundary has multiple active owned parents");
                    payload->boundaryFaces = R::Array<LocalIndex>(R::RowLayout::Dense(boundaries.size(), 1));
                    {
                        auto write = payload->boundaryFaces.Write();
                        for (index row = 0; row < index(boundaries.size()); ++row) write.View()(row, 0) = boundaries[size_t(row)];
                    }
                    payload->nq = geometry.faceRule.RowCount();
                    IndexBounds::Cast<LocalIndex>(CheckedSize::Multiply(index(boundaries.size()), payload->nq), "Cartesian boundary samples");
                    const auto basisRead = payload->basis.Read();
                    payload->identityAxes = basisRead.View()(0, 0).identityAxes;
                    payload->cachedDerivatives = Math::PolynomialSize(dim, settings.maxOrder);
                    data = std::make_shared<Detail::ReconstructionData>(metrics, settings, capabilities, payload);
                    if (capabilities.inverseDiagnostics)
                    {
                        const auto bank = std::get<Detail::CartesianReconstructionBank<dim>>(payload->bank).AcquireRead();
                        const auto &view = bank.View();
                        const auto numbering = metrics.Cells().ReadNumbering();
                        auto &summary = data->inverseDiagnostics;
                        summary.cells = 0;
                        const auto radialRecipe = payload->radialParameters.Read();
                        const auto radialPalette = payload->radialBoundaryWeights.Read();
                        for (index cell = 0; cell < mesh.ownedCells; ++cell)
                        {
                            if (!topology.IsActive(cell)) continue;
                            ++summary.cells;
                            auto spectrum = HardEigen::SVDInverseDiagnostics{};
                            if (metric.axisymmetric)
                            {
                                Detail::CartesianRadialReconstructionRow<dim> row;
                                DNDS_check_throw_info(row.PrepareCell(metric, view, radialRecipe.View()(0, 0), radialPalette.View(), cell, true),
                                    "radial Cartesian inverse diagnostics did not converge");
                                const auto &diagnostics = row.diagnostics;
                                spectrum = {diagnostics.modes, diagnostics.rank, diagnostics.relativeCutoff,
                                    diagnostics.rawCondition, diagnostics.retainedCondition};
                            }
                            else spectrum = view.Diagnostics(view.Select(topology, cell));
                            const index rank = spectrum.rank, global = numbering.LocalToGlobal(cell);
                            summary.filteredCells += rank < data->n;
                            summary.discardedModes += data->n - rank;
                            summary.rankZeroCells += rank == 0;
                            ++summary.rankCounts[size_t(rank)];
                            if (spectrum.rawCondition > summary.maxCondition ||
                                (spectrum.rawCondition == summary.maxCondition && (summary.maxConditionCell == UnInitIndex || global < summary.maxConditionCell)))
                            {
                                summary.maxCondition = spectrum.rawCondition;
                                summary.maxConditionCell = global;
                            }
                        }
                    }
                    data->workPartition = metrics.CellWorkPartition();
                    const auto publishRows = [&](const std::vector<index> &rows)
                    {
                        R::Array<index> result(R::RowLayout::Dense(rows.size(), 1));
                        auto write = result.Write();
                        for (index row = 0; row < index(rows.size()); ++row) write.View()(row, 0) = rows[size_t(row)];
                        return result;
                    };
                    payload->core = publishRows(data->workPartition->Core());
                    payload->dependent = publishRows(data->workPartition->HaloDependent());
                    payload->sorWorkers = R::Array<WorkerRowRanges>(R::RowLayout::Dense(0, 1));
                    payload->sorPositions = R::Array<LocalIndex>(R::RowLayout::Dense(0, 1));
                    if (settings.SORInstead && capabilities.sweeps)
                    {
                        const auto workers = WorkerRangesFromBlockSize(mesh.ownedCells, settings.sorBlockCells);
                        const auto positions = BuildPermutationFromRanges<LocalIndex>(
                            mesh.ownedCells, data->workPartition->Core(), data->workPartition->HaloDependent(),
                            "Cartesian reconstruction work partition does not cover owned cells").second;
                        payload->sorWorkers = R::Array<WorkerRowRanges>(R::RowLayout::Dense(workers.size(), 1));
                        payload->sorPositions = R::Array<LocalIndex>(R::RowLayout::Dense(mesh.ownedCells, 1));
                        payload->sorCoreCount = index(data->workPartition->Core().size());
                        {
                            auto workerWrite = payload->sorWorkers.Write();
                            auto positionWrite = payload->sorPositions.Write();
                            for (index row = 0; row < index(workers.size()); ++row)
                                workerWrite.View()(row, 0) = workers[size_t(row)];
                            for (index cell = 0; cell < mesh.ownedCells; ++cell)
                                positionWrite.View()(cell, 0) = positions[size_t(cell)];
                        }
                        payload->sorWorkers.SetName("CFV/Cartesian/sorWorkers", DNDS_ALLOCATION_SITE());
                        payload->sorPositions.SetName("CFV/Cartesian/sorPositions", DNDS_ALLOCATION_SITE());
                    }
                    payload->boundaryFaces.SetName("CFV/Cartesian/boundaryFaces", DNDS_ALLOCATION_SITE());
                    payload->core.SetName("CFV/Cartesian/coreRows", DNDS_ALLOCATION_SITE());
                    payload->dependent.SetName("CFV/Cartesian/dependentRows", DNDS_ALLOCATION_SITE());
                    if (capabilities.sweeps || capabilities.linearSystem || capabilities.localPreconditioner)
                        Detail::PrepareCartesianLaunchDescriptor(metrics, *payload, R::ExecutionContext::Host());
                } }, metrics._data->payload); });
        if (capabilities.inverseDiagnostics)
        {
            auto &summary = data->inverseDiagnostics;
            index local[]{summary.cells, summary.filteredCells, summary.discardedModes, summary.rankZeroCells}, global[4]{};
            const auto comm = metrics.Communicator();
            MPI::Allreduce(local, global, 4, DNDS_MPI_INDEX, MPI_SUM, comm);
            real condition = 0;
            MPI::Allreduce(&summary.maxCondition, &condition, 1, DNDS_MPI_REAL, MPI_MAX, comm);
            const index candidate = summary.maxCondition == condition && summary.maxConditionCell != UnInitIndex ? summary.maxConditionCell : INT64_MAX;
            index globalCell = INT64_MAX;
            MPI::Allreduce(&candidate, &globalCell, 1, DNDS_MPI_INDEX, MPI_MIN, comm);
            std::array<index, 20> counts{};
            MPI::Allreduce(summary.rankCounts.data(), counts.data(), int(counts.size()), DNDS_MPI_INDEX, MPI_SUM, comm);
            summary = {global[0], global[1], global[2], global[3], condition,
                       globalCell == INT64_MAX ? UnInitIndex : globalCell, counts};
        }
        return VariationalReconstructionPlan(std::move(data));
    }
}

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    ReconstructionStorageReport CartesianStorage(const std::shared_ptr<const ReconstructionData> &data)
    {
        const auto &payload = *data->Cartesian();
        auto report = std::visit([](const auto &bank)
                                 { return bank.StorageReport(); }, payload.bank);
        if (payload.sweeps)
        {
            auto sweeps = payload.sweeps->StorageReport();
            report.tables.insert(report.tables.end(), sweeps.tables.begin(), sweeps.tables.end());
            report.retainedPayloadBytes += sweeps.retainedPayloadBytes;
            report.retainedAllocationBytes += sweeps.retainedAllocationBytes;
        }
        const auto add = [&](const char *name, const auto &array)
        {
            using Value = typename std::decay_t<decltype(array)>::value_type;
            const auto bytes = uint64_t(array.RowCount()) * array.Layout().Width() * sizeof(Value);
            uint64_t allocated = 0;
            array.SharedStorage()->VisitAllocations([&](uint64_t, size_t extent, auto)
                                                    { allocated += extent; });
            report.tables.push_back({name, true, bytes, allocated});
            report.retainedPayloadBytes += bytes;
            report.retainedAllocationBytes += allocated;
        };
        add("Cartesian/boundaryFaces", payload.boundaryFaces);
        add("Cartesian/coreRows", payload.core);
        add("Cartesian/dependentRows", payload.dependent);
        std::visit([&](const auto &descriptor)
                   { if (descriptor.IsValid()) add("Cartesian/launchDescriptor", descriptor); }, payload.launchDescriptor);
        if (payload.radialParameters.RowCount())
        {
            add("Cartesian/radialParameters", payload.radialParameters);
            add("Cartesian/radialBoundaryPalette", payload.radialBoundaryWeights);
        }
        if (data->settings.SORInstead)
        {
            add("Cartesian/sorWorkers", payload.sorWorkers);
            add("Cartesian/sorPositions", payload.sorPositions);
        }
        report.preparationRuntimePeakBytes = report.retainedAllocationBytes;
        return report;
    }

    ReconstructionWorkspace CartesianWorkspace(const std::shared_ptr<const ReconstructionData> &data, index components,
                                               R::RowLayout prototype, std::vector<index> vectorStarts)
    {
        ValidateVectorBlocks(components, vectorStarts);
        const index workers = data->metrics.Device() == R::Device::Host() ? data->hostThreads : std::min<index>(1024, std::max<index>(1, data->metrics.NumCell()));
        ReconstructionWorkspace result{data->metrics.BuildField(std::move(prototype), data->metrics.Device()),
                                       R::Array<real>(R::RowLayout::Dense(data->capabilities.wbap ? 6 * workers : 0, data->n * components), data->metrics.Device()),
                                       components,
                                       data,
                                       std::move(vectorStarts)};
        result.deviceBlocks = workers;
        R::Array<index> blocks(R::RowLayout::Dense(result.periodicVectorStarts.size(), 1));
        {
            auto write = blocks.Write();
            for (index i = 0; i < blocks.RowCount(); ++i)
                write.View()(i, 0) = result.periodicVectorStarts[size_t(i)];
        }
        result.devicePeriodicVectorStarts = data->metrics.Device() == R::Device::Host() ? blocks : blocks.To(data->metrics.Device());
        result.devicePeriodicIdentity = result.devicePeriodicVectorStarts.Identity();
        result.devicePeriodicVersion = result.devicePeriodicVectorStarts.Version();
        R::Array<int> status(R::RowLayout::Dense(1, 1));
        {
            auto write = status.Write();
            write.View()(0, 0) = 0;
        }
        result.deviceStatus = data->metrics.Device() == R::Device::Host() ? status : status.To(data->metrics.Device());
        return result;
    }

    BoundaryQuadraturePoint CartesianBoundaryPoint(const std::shared_ptr<const ReconstructionData> &data, index point)
    {
        const auto source = data->metrics.Device() == R::Device::Host() ? data : data->Cartesian()->hostSource;
        DNDS_check_throw_info(source, "Cartesian boundary geometry requires retained host payloads");
        const auto &payload = *source->Cartesian();
        DNDS_check_throw_info(point >= 0 && point < payload.boundaryFaces.RowCount() * payload.nq, "Cartesian boundary point out of range");
        const auto faces = payload.boundaryFaces.Read();
        const index face = faces.View()(point / payload.nq, 0), q = point % payload.nq;
        BoundaryQuadraturePoint result;
        auto metrics = source->metrics.AcquireRead();
        metrics.VisitTyped([&](const auto &view)
                           {
            if constexpr (!std::is_same_v<std::decay_t<decltype(view)>, FiniteVolumeHostView>)
            {
                const auto topology = view.NumericalTopology();
                const int side = topology.ActiveParentSlot(face);
                DNDS_check_throw_info(side == 0 || side == 1, "Cartesian boundary has no unique active parent");
                const auto cell = view.mesh.FaceCells(face)[side];
                result = {IndexBounds::Cast<LocalIndex>(cell, "boundary cell"),
                          IndexBounds::Cast<LocalIndex>(face, "boundary face"), int(q),
                          view.Periodic().FacePoint(face, side, view.GetFacePoint(face * payload.nq + q)),
                          side == 0 ? view.GetFaceNorm(face * payload.nq + q) : Geom::tPoint(-view.GetFaceNorm(face * payload.nq + q))};
            } });
        return result;
    }

    std::shared_ptr<const ReconstructionData> CartesianPlace(const std::shared_ptr<const ReconstructionData> &data,
                                                             R::Device device, R::ExecutionContext context,
                                                             ReconstructionResidencyOptions options, const FiniteVolumePlan *sharedMetrics)
    {
        DNDS_check_throw_info(context.device == device && (device == R::Device::Host() || device.space == R::MemorySpace::CUDA),
                              "unsupported Cartesian reconstruction placement");
        DNDS_check_throw_info(!options.mesh &&
                                  options.basisDerivativeOrder >= 0 && options.basisDerivativeOrder <= data->settings.maxOrder,
                              "Cartesian reconstruction uses typed topology and arithmetic basis; legacy resident-array views are unavailable");
        DNDS_check_throw_info(options.matrixPrecision == ReconstructionMatrixPrecision::FP64 ||
                                  (options.matrixPrecision == ReconstructionMatrixPrecision::FP32 && !data->settings.storage.Raw()),
                              "Cartesian FP32 precomputed-map placement cannot reinterpret raw B/inverse storage");
        auto capabilities = data->capabilities;
        capabilities.sweeps = capabilities.sweeps && options.sweeps;
        DNDS_check_throw_info(capabilities.sweeps || options.matrixPrecision == ReconstructionMatrixPrecision::FP64,
                              "matrix quantization requires resident Cartesian sweep maps");
        const bool changeCapabilities = capabilities.Mask() != data->capabilities.Mask();
        const bool sameDevice = device == data->metrics.Device();
        DNDS_check_throw_info(sameDevice || data->metrics.Device() == R::Device::Host(),
                              "place Cartesian reconstruction from its retained host publication");
        const auto metrics = sharedMetrics ? *sharedMetrics : sameDevice ? data->metrics
                                                                         : data->metrics.Placed(device, context);
        metrics.Validate();
        DNDS_check_throw_info(metrics.IsCartesian() && metrics.Device() == device && metrics.Space().Same(data->metrics.Space()),
                              "shared Cartesian metrics have a different placement or field identity");
        DNDS_check_throw_info(metrics.SameNumericalDomain(data->metrics), "shared Cartesian metrics have another active-domain publication");
        DNDS_check_throw_info(metrics.IntegrationOrder() == data->metrics.IntegrationOrder() &&
                                  metrics.FaceIntegrationOrder() == data->metrics.FaceIntegrationOrder() && metrics.SameBoundaryFlags(data->metrics),
                              "shared Cartesian metrics use a different effective integration rule");
        const auto &source = *data->Cartesian();
        DNDS_check_throw_info(!sameDevice || source.sweepPrecision == options.matrixPrecision,
                              "change Cartesian sweep precision by placing its retained host plan");
        {
            const auto read = metrics.AcquireRead(context);
            read.VisitTyped([&](const auto &view)
                            {
                using View = std::decay_t<decltype(view)>;
                if constexpr (!std::is_same_v<View, FiniteVolumeHostView>)
                {
                    constexpr int dim = std::is_same_v<View, CartesianFiniteVolumeView<2>> ? 2 : 3;
                    const auto *bank = std::get_if<CartesianReconstructionBank<dim>>(&source.bank);
                    DNDS_check_throw_info(bank, "shared Cartesian metric dimension differs from reconstruction");
                    bank->ValidateFor(view.NumericalTopology());
                    DNDS_check_throw_info(view.faceRule.RowCount() == source.nq,
                                          "shared Cartesian reference rule extent differs from reconstruction");
                } });
        }
        std::shared_ptr<const CartesianReconstructionData> payload;
        if (sameDevice)
        {
            // Host execution inherently retains its host publication. On a
            // device, retention can be narrowed without copying any table.
            DNDS_check_throw_info(device == R::Device::Host() || !options.retainHostPayloads || source.hostSource,
                                  "Cartesian host payloads were released; place again from the host plan to restore them");
            const bool changeRetention = device != R::Device::Host() && bool(source.hostSource) != options.retainHostPayloads;
            if (!sharedMetrics && !changeRetention && !changeCapabilities)
                return data;
            if (changeRetention || sharedMetrics)
            {
                auto shallow = std::make_shared<CartesianReconstructionData>(source);
                if (changeRetention)
                    shallow->hostSource.reset();
                if (sharedMetrics && (capabilities.sweeps || capabilities.linearSystem || capabilities.localPreconditioner))
                    PrepareCartesianLaunchDescriptor(metrics, *shallow, context);
                payload = std::move(shallow);
            }
            else
                payload = data->Cartesian();
        }
        else
        {
            std::shared_ptr<CartesianReconstructionData> placed;
            std::visit([&](const auto &bank)
                       { placed = std::make_shared<CartesianReconstructionData>(bank.Placed(device, context)); }, source.bank);
            placed->sweepPrecision = options.matrixPrecision;
            if (source.radialParameters.RowCount())
            {
                auto parameters = source.radialParameters.Clone();
                {
                    auto write = parameters.Write();
                    write.View()(0, 0).rawBFP32 = data->settings.storage.PackedRawB();
                    write.View()(0, 0).inverseFP32 = data->settings.storage.PackedInverse();
                }
                placed->radialParameters = parameters.To(device, context);
            }
            else
                placed->radialParameters = source.radialParameters.To(device, context);
            placed->radialBoundaryWeights = source.radialBoundaryWeights.To(device, context);
            if (source.sweeps && capabilities.sweeps)
                placed->sweeps.emplace(source.sweeps->Placed(device, context, options.matrixPrecision));
            placed->boundaryFaces = source.boundaryFaces.To(device, context);
            placed->core = source.core.To(device, context);
            placed->dependent = source.dependent.To(device, context);
            placed->cachedDerivatives = source.cachedDerivatives;
            placed->sorWorkers = source.sorWorkers.To(device, context);
            placed->sorPositions = source.sorPositions.To(device, context);
            placed->sorCoreCount = source.sorCoreCount;
            placed->nq = source.nq;
            placed->identityAxes = source.identityAxes;
            if (options.retainHostPayloads)
                placed->hostSource = data;
            if (capabilities.sweeps || capabilities.linearSystem || capabilities.localPreconditioner)
                PrepareCartesianLaunchDescriptor(metrics, *placed, context);
            payload = std::move(placed);
        }
        auto result = std::make_shared<ReconstructionData>(metrics, data->settings, capabilities, payload);
        result->identity = data->identity;
        result->workPartition = data->workPartition;
        result->inverseDiagnostics = data->inverseDiagnostics;
        if (!sameDevice)
            context.Synchronize();
        return result;
    }
}
