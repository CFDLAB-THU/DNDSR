#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/IO/BoundaryOutputPlan.hpp"
#include "Cauchy/IO/OutputFields.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Serializer/HDF5Compression.hpp"
#include "Geom/Setup/MeshCounts.hpp"
#include "Geom/Setup/IdRowBatch.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include <unordered_map>

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    namespace
    {
        R::Array<BoundaryOutputRow> SampleRows(const std::vector<BoundaryOutputRow> &source, bool cartesian)
        {
            R::Array<BoundaryOutputRow> result(R::RowLayout::Dense(index(source.size()), 1));
            auto write = result.Write();
            const auto rows = write.View<R::FixedRows<1>>();
            for (index i = 0; i < index(source.size()); ++i)
            {
                rows(i, 0) = source[i];
                // Cartesian VR uses a constant normal without a face quadrature table.
                if (cartesian)
                    rows(i, 0).centerNormal = true;
            }
            return result;
        }
    }

    std::shared_ptr<const BoundaryOutputGeometry> FiniteVolume::PrepareBoundarySamples() const
    {
        Metrics().Validate();
        std::lock_guard<std::mutex> lock(_data->boundaryOutputMutex.mutex);
        auto &cache = _data->boundaryOutputGeometry;
        if (cache)
            return cache;
        auto plan = std::make_shared<BoundaryOutputGeometry>();
        plan->rows = SampleRows(_data->boundaryOutputRows, Metrics().IsCartesian());
        if (Device() != R::Device::Host())
        {
            plan->deviceRows.emplace(plan->rows.To(Device()));
            plan->deviceRows->SetName("Cauchy/statistics/boundaryRows", DNDS_ALLOCATION_SITE());
        }
        cache = std::move(plan);
        return cache;
    }

    /// Cold visualization geometry is independent of statistical sampling.
    /// Keep all artifacts detached until every frame and row route succeeds.
    struct FiniteVolume::BoundaryPreparation : Geom::Setup::MeshMember
    {
        using Layout = Geom::NativeMeshOutput;
        const Data &data;
        bool active;
        std::shared_ptr<BoundaryOutputGeometry> plan = std::make_shared<BoundaryOutputGeometry>();
        std::shared_ptr<Layout> patches = std::make_shared<Layout>();
        R::Array<index> numerical, physical;
        R::Array<real> normals;
        Geom::Setup::PartitionOrder order;
        std::tuple<std::vector<Geom::Setup::PartitionColumn<real>>> payloads;
        std::vector<int> flags;
        std::shared_ptr<const Geom::UnstructuredMeshState> retained;

        explicit BoundaryPreparation(const FiniteVolume &fv)
            : MeshMember(MPIInfo(fv.Metrics().Communicator())), data(*fv._data),
              active(data.geometry.IsCartesian() || data.geometry.Activity()), flags(data.zoneIds.size() + 1)
        {
            data.metrics.Validate();
        }

        std::string Describe() const
        {
            return Json{data.geometry.IsCartesian(), active, data.zoneIds}.dump();
        }

        auto Names() const
        {
            std::vector<std::pair<int, std::string>> names;
            for (size_t k = 0; k < data.zoneIds.size(); ++k)
                if (active || flags[k + 1])
                {
                    const int zone = data.zoneIds[k];
                    const auto begin = names.size();
                    for (const auto &[name, id] : data.settings.mesh.boundaryIds)
                        if (zone == id)
                            names.emplace_back(zone, name);
                    if (names.size() == begin)
                        names.emplace_back(zone, "");
                }
            return names;
        }

        /// A boundary, its geometric face and its owning numerical cell can
        /// live on three different ranks. Join by the current global face ID.
        DNDS_LOCAL_OPERATOR void DescribeFaces(std::vector<std::optional<Layout::Input>> &layouts)
        {
            if (!data.geometry.IsCartesian())
            {
                retained = data.geometry.UnstructuredOwner()->CurrentNativeState();
                layouts[2 * slot].emplace(Layout::Input{*retained, mpi});
            }
            if (active)
            {
                *plan = BoundaryOutputGeometry::FromActiveFaces(*patches, data.geometry, data.boundaryOutputRows, Names());
                return;
            }
            layouts[2 * slot + 1].emplace(Layout::Input{*retained, mpi, true});
            const auto access = retained->Snapshot(R::Device::Host()).AcquireRead();
            const auto view = access.HostView();
            const auto space = retained->Entities(Geom::EntityKind::Face);
            const auto faces = space.ReadNumbering();
            const auto &rows = data.boundaryOutputRows;
            numerical = R::Array<index>(R::RowLayout::Dense(index(rows.size()), 1));
            auto write = numerical.Write();
            std::unordered_map<index, index> lookup;
            lookup.reserve(rows.size());
            for (size_t i = 0; i < rows.size(); ++i)
            {
                const auto id = faces.LocalToGlobal(rows[i].face);
                DNDS_check_throw_info(lookup.emplace(id, index(i)).second, "duplicate numerical boundary face");
                write.View()(i, 0) = id;
            }
            std::vector<index> file;
            auto zones = std::make_shared<std::vector<int>>();
            for (index bnd = 0; bnd < view.NumBnd(); ++bnd)
            {
                const int zone = view.GetBndZone(bnd);
                if (Geom::FaceIDIsPeriodic(zone))
                    continue;
                const auto adjacent = view.BoundaryFaces(bnd);
                DNDS_check_throw_info(adjacent.size() == 1 && adjacent[0] >= 0 && adjacent[0] < space.NumLocal(),
                                      "boundary output needs the face in its source closure");
                const auto id = faces.LocalToGlobal(adjacent[0]);
                file.push_back(id);
                zones->push_back(zone);
                flags.at(1 + data.zoneSlots.at(zone)) = 1;
                const auto found = lookup.find(id);
                if (found == lookup.end())
                    flags[0] = 1;
                else
                {
                    DNDS_check_throw_info(rows.at(found->second).zone == zone, "boundary zone differs from FV parent");
                    plan->fileToFV.push_back(found->second);
                }
            }
            flags[0] |= rows.size() != file.size();
            physical = R::Array<index>(R::RowLayout::Dense(index(file.size()), 1));
            auto ids = physical.Write();
            for (size_t i = 0; i < file.size(); ++i)
                ids.View()(i, 0) = file[i];
            plan->zones = std::move(zones);
        }

        DNDS_LOCAL_OPERATOR void PrepareFields(std::vector<std::optional<Layout>> &layouts,
                                               const Geom::Setup::MeshCounts<2> &counts,
                                               std::vector<std::optional<Geom::Setup::IdRowInput>> &routes)
        {
            if (auto &volume = layouts[2 * slot])
                plan->volume = std::make_shared<const Layout>(std::move(*volume));
            if (active)
            {
                const auto [base, total] = counts.Prefix(*this);
                patches->nodeOffset = base[0];
                patches->cellOffset = base[1];
                patches->globalNodes = patches->globalConnectivity = total[0];
                patches->globalCells = total[1];
                for (auto &value : patches->connectivity)
                    value += base[0];
                for (auto &value : patches->offsets)
                    value += base[0];
            }
            else
            {
                *patches = std::move(layouts[2 * slot + 1].value());
                DNDS_check_throw_info(patches->types.size() == plan->zones->size(), "boundary file rows changed");
                if (flags[0])
                {
                    routes[slot].emplace(Geom::Setup::IdRowInput{data.metrics.Communication(), numerical, physical, true});
                    plan->fileToFV.clear();
                }
                else if (std::is_sorted(plan->fileToFV.begin(), plan->fileToFV.end()))
                    plan->fileToFV.clear();
                const auto &rows = data.boundaryOutputRows;
                plan->rows = SampleRows(rows, false);
                normals = R::Array<real>(R::RowLayout::Dense(index(rows.size()), 3));
                auto write = normals.Write();
                const auto values = write.View<R::FixedRows<3>>();
                for (size_t i = 0; i < rows.size(); ++i)
                {
                    const auto &row = rows[plan->fileToFV.empty() ? i : plan->fileToFV.at(i)];
                    DNDS_check_throw_info(row.cell >= 0 && row.cell < data.metrics.NumCell(), "boundary parent is not owned");
                    for (int d = 0; d < 3; ++d)
                        values(i, d) = row.area * row.normal[d];
                }
                plan->names = std::make_shared<const std::vector<std::pair<int, std::string>>>(Names());
            }
            plan->patches = patches;
        }

        DNDS_LOCAL_OPERATOR void Route(const std::vector<std::optional<R::RowTransferPlan>> &routes)
        {
            if (active)
                return;
            if (!routes[slot])
            {
                plan->normals = std::move(normals);
                return;
            }
            plan->route = routes[slot];
            order.Assign(*plan->route, true);
            std::get<0>(payloads).push_back(order.Column(normals, plan->normals));
        }
    };

    void FiniteVolume::PrepareBoundaryObservations(const std::shared_ptr<R::CommunicationContext> &context,
                                                   const std::vector<OptionalRef<const FiniteVolume>> &slots)
    {
        using Member = BoundaryPreparation;
        const MPIInfo control(context->Communicator());
        auto cold = slots;
        int any = 0;
        MPI::LocalStage(control, [&]
                        {
            for(auto &slot:cold)
                if(slot)
                {
                    const auto &data=*slot->_data;
                    data.metrics.Validate();
                    std::lock_guard<std::mutex> lock(data.boundaryOutputMutex.mutex);
                    if(data.boundaryOutputGeometry && data.boundaryOutputGeometry->HasFileLayout())
                        slot.Reset();
                    else
                        any=1;
                } });
        if (!MPI::AllreduceValue<MPI::Reduction::Max>(any, control.comm))
            return;
        Geom::Setup::MeshGroup<Member> batch(control, context, cold);
        std::vector<std::optional<Member::Layout::Input>> layouts;
        std::vector<std::optional<Geom::Setup::IdRowInput>> routes;
        MPI::LocalStage(control, [&]
                        {
            layouts.resize(CheckedSize::Multiply(slots.size(),size_t(2)));
            routes.resize(slots.size());
            for(Member &m : batch.members)
                m.DescribeFaces(layouts); });
        auto geometry = Member::Layout::BuildBatch(control, context, layouts);
        Geom::Setup::MeshCounts<2> counts(batch, [](const Member &m)
                                          { return std::array<index, 2>{index(m.patches->pointSourceRows.size()), index(m.patches->types.size())}; });
        // Zone widths vary by slot. Agree the sparse participation metadata
        // first, then reduce the flags and remote-owner decisions together.
        auto widths = batch.Maxima([](const Member &m)
                                   { return CheckedSize::Cast<int>(m.flags.size()); });
        std::vector<int> offsets, flags;
        MPI::LocalStage(control, [&]
                        {
            offsets.push_back(0);
            for (auto width:widths)
                offsets.push_back(CheckedSize::Add(offsets.back(),width));
            flags.resize(offsets.back());
            for(Member &m : batch.members)
                std::copy(m.flags.begin(),m.flags.end(),flags.begin()+offsets[m.slot]); });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<int>{flags.data(), flags.size()}, control.comm);
        MPI::LocalStage(control, [&]
                        {
            for(Member &m : batch.members)
            {
                std::copy_n(flags.begin()+offsets[m.slot],m.flags.size(),m.flags.begin());
                m.PrepareFields(geometry,counts,routes);
            } });
        std::vector<std::optional<R::RowTransferPlan>> plans(slots.size());
        bool remote = false;
        for (size_t i = 0; i < widths.size(); ++i)
            remote |= widths[i] && flags[offsets[i]];
        if (remote)
            plans = Geom::Setup::BuildIdRows(control, context, routes);
        using Normals = Geom::Setup::MeshPhase<&Member::Route, Geom::Setup::PayloadRound<real>>;
        Geom::Setup::RunMeshPhases<Normals>(batch, plans);
        for (Member &m : batch.members)
        {
            auto &data = m.data;
            std::lock_guard<std::mutex> lock(data.boundaryOutputMutex.mutex);
            if (data.boundaryOutputGeometry)
                m.plan->deviceRows = data.boundaryOutputGeometry->deviceRows;
            data.boundaryOutputGeometry = std::move(m.plan);
        }
    }

    void FiniteVolume::WriteVisualization(const EquationDofs &state, const ReconstructionState &reconstruction, const Workspace &workspace,
                                          const std::string &prefix, real time, int hdfDeflateLevel,
                                          const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers) const
    {
        PrepareVisualization(state, reconstruction, workspace, time, hdfDeflateLevel, workers).Write(prefix, Metrics().Communication());
    }

    PreparedVisualization FiniteVolume::PrepareVisualization(const EquationDofs &state, const ReconstructionState &reconstruction,
                                                             const Workspace &workspace, real time, int hdfDeflateLevel,
                                                             const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers) const
    {
        R::EagerEngine engine;
        R::ExecutionStream stream;
        MPI::LocalStage(MPIInfo(Metrics().Communicator()), [&]
                        {
                            if (Device() == R::Device::Host())
                                stream = engine.CreateCPUStream();
#ifdef DNDS_USE_CUDA
                            else
                                stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(Device().ordinal));
#else
                            else
                                DNDS_check_throw_info(false, "CUDA visualization is not compiled");
#endif
                        });
        OutputStaging staging;
        const MPIInfo mpi(Metrics().Communicator());
        PrepareBoundaryObservation();
        const bool capture = MPI::AllreduceValue<MPI::Reduction::Min>(int(HasVisualizationFlux(state, workspace, time, {})), mpi.comm);
        std::optional<PreparedVisualization> result;
        MPI::LocalStage(mpi, [&]
                        { result.emplace(PackLocalVisualization(state, reconstruction, workspace, time, hdfDeflateLevel, workers, engine, stream, staging, capture, {})); });
        return std::move(*result);
    }

    std::shared_ptr<const BoundaryOutputGeometry> FiniteVolume::PrepareBoundaryObservation() const
    {
        PrepareBoundaryObservations(Metrics().Communication(), {std::cref(*this)});
        return _data->boundaryOutputGeometry;
    }

    void FiniteVolume::CaptureHostFields(const EquationDofs &state, const Workspace &workspace, bool capture,
                                         const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers,
                                         R::EagerEngine &engine, const R::ExecutionStream &stream, OutputStaging &staging,
                                         OptionalRef<R::Array<real>> hostFields, std::optional<R::Array<real>> &boundaryFluxes) const
    {
        const auto &equation = _data->equation;
        const auto &boundary = _data->boundaryOutputGeometry;
        std::optional<R::Array<BoundaryOutputRow>> rows;
        if (capture)
        {
            if (Device() == R::Device::Host())
                rows = boundary->rows;
            else if (boundary->deviceRows && boundary->deviceRows->GetDevice() == Device())
                rows = *boundary->deviceRows;
            else
                rows = boundary->rows.To(Device(), stream.Context());
        }
        std::optional<OutputFields> outputFields;
        if (hostFields)
            outputFields.emplace(OutputFields::Submit(engine, stream, Metrics(), state, equation, workers));
        if (rows)
        {
            R::Array<real> packed(R::RowLayout::Dense(rows->RowCount(), state.ComponentNumber() + 3), Device());
            packed.SetName("Cauchy/output/frozenBoundaryFlux", DNDS_ALLOCATION_SITE());
            // Planar Cartesian patches use their exact arithmetic normal
            // and area. Momentum flux already includes numerical weights;
            // no stored face quadrature table is required for projection.
            const auto quadrature = Metrics().IsCartesian()
                                        ? R::Array<real>(R::RowLayout::Dense(0, 0), Device())
                                        : Metrics().FaceQuadrature();
            R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto rows, auto flux, auto momentum, auto quadrature, auto output)
                            {
#ifdef DNDS_USE_CUDA
                    if (context.device.space == R::MemorySpace::CUDA)
                    {
                        BoundaryOutputDetail::GatherDeviceFaces(context, rows, flux, momentum, quadrature, output);
                        return;
                    }
#endif
                    for (index iRow = 0; iRow < rows.RowCount(); ++iRow)
                        BoundaryOutputDetail::GatherFace(rows(iRow, 0), flux, momentum, quadrature, output, iRow); }, R::ReadAs<R::FixedRows<1>>(*rows), R::ReadAs<R::TableRows>(workspace.faceFlux), R::ReadAs<R::FixedRows<3>>(workspace.boundaryMomentumFlux), R::ReadAs<R::TableRows>(quadrature), R::WriteAs<R::TableRows>(packed));
            boundaryFluxes.emplace(std::move(packed));
        }
        // Retire the producer prefix before immediate D2H reads. Both
        // volume and face staging use this same compute stream.
        stream.Record().WaitHost();
        if (outputFields)
            *hostFields = outputFields->CopyToHost(stream.Context(), staging);
        if (boundaryFluxes)
            *boundaryFluxes = staging.HostValues(*boundaryFluxes, stream.Context(), "boundaryFlux");
    }

    bool FiniteVolume::HasVisualizationFlux(const EquationDofs &state, const Workspace &workspace, real time,
                                            const std::optional<BoundaryFluxOrigin> &origin) const
    {
        const auto observed = LastBoundaryFluxTime(workspace);
        return observed && (origin ? origin->evaluationTime == *observed : workspace.rhsState->Current(state, workspace.incoming, time));
    }

    PreparedVisualization FiniteVolume::PackLocalVisualization(const EquationDofs &state, const ReconstructionState &reconstruction,
                                                               const Workspace &workspace, real time, int hdfDeflateLevel,
                                                               const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers,
                                                               R::EagerEngine &engine, const R::ExecutionStream &stream, OutputStaging &staging,
                                                               bool capture, std::optional<BoundaryFluxOrigin> origin) const
    {
        const auto &equation = _data->equation;
        auto boundary = _data->boundaryOutputGeometry;
        DNDS_check_throw_info(boundary && boundary->HasFileLayout(), "visualization requires prepared boundary geometry");
        std::vector<std::string> names, fluxNames;
        std::optional<R::Array<real>> boundaryFluxes;
        R::Array<real> hostFields;
        ValidateWorkspace(state, workspace);
        DNDS_check_throw_info(reconstruction.owner == _data, "foreign output reconstruction state");
        DNDS_check_throw_info(hdfDeflateLevel >= 0 && hdfDeflateLevel <= 9, "VTKHDF compression level must be in [0,9]");
        for (const auto &block : state.Schema().blocks)
            for (const auto &component : block.components)
            {
                names.push_back(component.name);
                if (capture)
                    fluxNames.push_back("flux_" + component.name + "_facial");
            }
        if (!equation.IsACM())
            for (const auto *name : {"p", "T", "u", "v", "w", "Mach"})
                names.push_back(name);
        if (equation.HasMixture())
            for (const auto &name : equation.Mixture().SpeciesNames())
                names.push_back("Y:" + name);
        auto sorted = names;
        std::sort(sorted.begin(), sorted.end());
        DNDS_check_throw_info(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "ambiguous equation output field names");

        CaptureHostFields(state, workspace, capture, workers, engine, stream, staging, std::ref(hostFields), boundaryFluxes);
        // Programmatic writes can request compression independently of the output configuration.
        auto chunkRows = _data->settings.visualizationChunkSize;
        const bool bitshuffleLZ4 = _data->settings.visualizationBitshuffleLZ4;
        const auto &compression = _data->settings.visualizationCompression;
        const int compressionLevel = _data->settings.visualizationCompressionLevel;
        if (chunkRows == 0 && (hdfDeflateLevel > 0 || bitshuffleLZ4 || (compression != "none" && compression != "auto")))
            chunkRows = Serializer::HDF5Compression::defaultChunkSize;
        return PreparedVisualization(_data->geometry, std::move(hostFields), std::move(names), std::move(boundary),
                                     std::move(boundaryFluxes), std::move(fluxNames), time, hdfDeflateLevel, _data->settings.visualizationSharedMesh,
                                     chunkRows, bitshuffleLZ4, compression, compressionLevel, _data->settings.visualizationIncludeHoles, origin);
    }
}
