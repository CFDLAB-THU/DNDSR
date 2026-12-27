#include "DNDS/Core/OptionalRef.hpp"
#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "Cauchy/Interface/CPU/InterfacePacketKernels.hpp"
#include "Cauchy/Interface/CPU/InterfaceSamplingKernels.hpp"
#include "Cauchy/Interface/InterfacePacketOperator.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "CFV/Plans/DistributedInterfaceSamplingPlan.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"
#include "DNDS/Runtime/Communication/MPIProgress.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "Cauchy/Core/NumericalParticipants.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Interface/CUDA/InterfacePacketKernels.hpp"
#endif
#include <algorithm>
#include <limits>
#include <atomic>
#include <map>
#include <nlohmann/json.hpp>

namespace DNDS::Cauchy
{
    CFV::DonorInputs InterfaceDonorPublication::SamplingInputs(index field) const
    {
        const auto &mean = _means.PhysicalField(field);
        if (_kind == Kind::Gradient)
            return CFV::DonorInputs::Gradient(mean, _gradients.at(field));
        if (_kind == Kind::Variational)
            return CFV::DonorInputs(mean, _coefficients->PhysicalField(field));
        return CFV::DonorInputs(mean);
    }

    namespace R = Runtime;
    namespace
    {
        using SchemaJson = nlohmann::ordered_json;

        std::shared_ptr<R::CommunicationContext> CouplingContext(
            const SimulationConfig &config,
            std::shared_ptr<R::CommunicationContext> context)
        {
            DNDS_check_throw_info(context, "interface coupling requires an owning communication context");
            // Every control rank has the complete resolved domain list,
            // including dislocated nonmembers. Any requesting domain enables
            // agreement for this shared protocol; local membership must never
            // decide whether a collective is entered. WithPreflight shares
            // the communicator and tag namespace, without duplication.
            const bool collectiveChecks = config.CheckLocalBatches();
            return context->ChecksCollectivePreflight() == collectiveChecks
                       ? std::move(context)
                       : context->WithPreflight(collectiveChecks);
        }

        std::string DescribeSchema(const EquationSchema &schema)
        {
            SchemaJson blocks = SchemaJson::array();
            for (const auto &block : schema.blocks)
            {
                SchemaJson components = SchemaJson::array();
                for (const auto &component : block.components)
                    components.push_back(
                        {{"name", component.name},
                         {"units", component.units},
                         {"conservation_group", component.conservationGroup}});
                blocks.push_back({{"name", block.name},
                                  {"components", std::move(components)},
                                  {"vector_starts", block.vectorStarts}});
            }
            return SchemaJson{{"family", schema.family},
                              {"energy_convention", schema.energyConvention},
                              {"physical_accumulation", schema.physicalAccumulation},
                              {"blocks", std::move(blocks)}}
                .dump();
        }

        EquationSchema ParseSchema(const std::string &description)
        {
            const auto json = SchemaJson::parse(description);
            EquationSchema schema;
            schema.family = json.at("family").get<std::string>();
            schema.energyConvention =
                json.at("energy_convention").get<std::string>();
            schema.physicalAccumulation =
                json.at("physical_accumulation").get<std::string>();
            for (const auto &encodedBlock : json.at("blocks"))
            {
                EquationBlockSchema block;
                block.name = encodedBlock.at("name").get<std::string>();
                block.vectorStarts =
                    encodedBlock.at("vector_starts").get<std::vector<index>>();
                for (const auto &encodedComponent :
                     encodedBlock.at("components"))
                    block.components.push_back(
                        {encodedComponent.at("name").get<std::string>(),
                         encodedComponent.at("units").get<std::string>(),
                         encodedComponent.at("conservation_group")
                             .get<std::string>()});
                schema.blocks.push_back(std::move(block));
            }
            return schema;
        }

    }
    struct InterfaceCoupling::Data
    {
        /// Exclusivity belongs to an operation, not a CPU thread. Submission
        /// and publication may occur on different workers; std::mutex ownership
        /// must not be moved across that boundary.
        class OperationLease
        {
            std::shared_ptr<std::atomic<bool>> _busy;

        public:
            OperationLease(std::shared_ptr<std::atomic<bool>> busy, bool terminal)
                : _busy(std::move(busy))
            {
                bool expected = false;
                const bool acquired = _busy->compare_exchange_strong(expected, true);
                if (terminal)
                    DNDS_assert_info(acquired, "concurrent interface publication");
                else
                    DNDS_check_throw_info(acquired, "interface coupling already has an active operation");
            }
            OperationLease(const OperationLease &) = delete;
            OperationLease &operator=(const OperationLease &) = delete;
            OperationLease(OperationLease &&) noexcept = default;
            OperationLease &operator=(OperationLease &&) noexcept = delete;
            ~OperationLease() { Release(); }
            void Release() noexcept
            {
                if (_busy)
                {
                    _busy->store(false, std::memory_order_release);
                    _busy.reset();
                }
            }
        };
        struct Connection
        {
            struct DonorField
            {
                R::MetadataBuffer<index> logicalComponents;
                std::optional<CFV::DistributedSamplingWorkspace> workspace;
                R::Array<real> values;
                std::optional<R::TransferBinding> result;
            };
            index donor, receiver, protocol = 0;
            InterfaceSettings settings;
            std::optional<Geom::DistributedDonorPointRoute> volume;
            std::optional<Geom::BoundaryPatch> patch;
            // A single distributed match/sample batch, with explicit output
            // destinations in the quadrature and face-centered packet tables.
            R::Array<InterfacePacketRow> receiverRows{R::RowLayout::Dense(0, 1)};
            R::Array<real> receiverReferencePoints{R::RowLayout::Dense(0, 3)};
            struct StageRoute
            {
                std::optional<std::pair<Geom::RigidPose, Geom::RigidPose>> poses;
                std::optional<CFV::DistributedInterfaceSamplingPlan> sampling;
                std::vector<DonorField> fields;
                std::optional<DonorField> shield;
                // SetVolumeRoutes can replace the connection for the other
                // DITR stage. Pin both address lists with this stage's sampler.
                R::Array<index> donorCells;
                R::Array<InterfacePacketRow> receiverRows;
                std::optional<InterfacePacketOperator> packet;
                std::optional<StateEpoch> epoch;
                uint64_t mapGeneration = 0;
                std::shared_ptr<const std::vector<InterfaceDonorRow>> donorRows;
                index remoteRows = 0;
            };
            // DITR needs both poses and persistent bindings alive throughout
            // its nonlinear loop. Ordinary DIRK reuses slot zero between stages.
            std::map<uint64_t, StageRoute> stageRoutes;
            // Keep only the accepted addresses for idle observations.
            // A failed solve can leave the reusable map at a trial pose.
            std::shared_ptr<const std::vector<InterfaceDonorRow>> acceptedRows;
            /// Collective, immutable donor physical grouping: mode, logical
            /// component count, then one logical-component map per field.
            std::vector<index> donorDescriptor;
            /// Exact logical schema and donor-ordinal to receiver-ordinal map.
            /// The latter uses the admitted receiver schema, so all
            /// coupling ranks share one setup-time compatibility decision.
            std::string donorSchema;
            R::MetadataBuffer<index> receiverComponents;
            R::MetadataBuffer<index> vectorStarts;
            // Initial history is empty but retains the same fixed width as
            // every later publication, including nonmember/zero-query ranks.
            R::Array<index> lastDonors{R::RowLayout::Dense(0, 1)};
        };
        std::shared_ptr<std::atomic<bool>> operationBusy =
            std::make_shared<std::atomic<bool>>(false);
        // One controller operation at a time; do not wait behind an MPI path.
        // Commit/discard remain allocation-free, nonthrowing publication.
        OperationLease Enter(bool publication = false) const
        {
            return OperationLease(operationBusy, publication);
        }
        std::shared_ptr<R::CommunicationContext> control, admission;
        MPIInfo mpi;
        // The simulation resolves a common access policy for packet writers
        // and consumers. A packet's producer event covers all directed links.
        struct ValueLane
        {
            std::shared_ptr<RankExecution> rank;
            R::EagerEngine &engine;
            R::ExecutionStream compute, communication;
            std::optional<R::Array<unsigned long long>> fallbacks;
            index CountFallbacks() const
            {
                if (!fallbacks)
                    return 0;
                const auto host = fallbacks->To(R::Device::Host());
                return index(host.Read().View()(0, 0));
            }
            explicit ValueLane(std::shared_ptr<RankExecution> execution)
                : rank(std::move(execution)), engine(rank->Engine()), compute(rank->Compute()), communication(rank->Communication())
            {
                const auto device = rank->Device();
                if (device != R::Device::Host())
                {
                    R::Array<unsigned long long> count(R::RowLayout::Dense(1, 1));
                    count.Write().View()(0, 0) = 0;
                    fallbacks.emplace(count.To(device, compute.Context()));
                }
            }
        };
        std::unique_ptr<ValueLane> valueLane;
        std::optional<NumericalParticipants> participants;
        using PendingTransfers = std::vector<R::TransferOperation>;

        void Await(PendingTransfers &pending)
        {
            R::MPIProgress::EnqueueWait(valueLane->compute, pending);
        }
        void CheckVolumeSamples(const Connection &connection, Connection::StageRoute &route, const EquationDofs &source,
                                const std::shared_ptr<const AdmissibilityPolicy> &bounds)
        {
            auto &lane = *valueLane;
            if (lane.fallbacks)
            {
#ifdef DNDS_USE_CUDA
                DNDS_check_throw_info(source.PhysicalFieldNumber() == 1 && route.fields.size() == 1, "CUDA overset sampling requires a combined donor field");
                R::SubmitArrays(lane.engine, lane.compute, [bounds](R::ExecutionContext context, auto cells, auto mean, auto values, auto count)
                                { CUDA::CheckVolumeRows(context, bounds->View(), cells, mean, values, count); }, R::ReadAs<R::FixedRows<1>>(route.donorCells), R::ReadAs<R::UniformTableRows>(source.CoupledField().Owned()), R::ReadWriteAs<R::UniformTableRows>(route.fields.front().workspace->donorValues), R::ReadWriteAs<R::FixedRows<1>>(*lane.fallbacks));
                return;
#else
                DNDS_check_throw_info(false, "CUDA overset admission is unavailable");
#endif
            }
            std::vector<R::ArrayOperand<real, false, R::UniformTableRows>> means;
            std::vector<R::ArrayOperand<real, true, R::UniformTableRows>> samples;
            const auto &cells = route.donorCells;
            std::vector<EquationBlockLocation> blocks;
            for (index i = 0; i < source.BlockNumber(); ++i)
                blocks.push_back(source.LocateBlock(i));
            for (index i = 0; i < source.PhysicalFieldNumber(); ++i)
            {
                means.push_back(R::ReadAs<R::UniformTableRows>(source.PhysicalField(i).Owned()));
                auto &sample = route.fields.at(i).workspace->donorValues;
                DNDS_check_throw_info(cells.RowCount() == sample.RowCount(),
                                      "stage donor row count mismatch, cells=" + std::to_string(cells.RowCount()) +
                                          " samples=" + std::to_string(sample.RowCount()));
                samples.push_back(R::ReadWriteAs<R::UniformTableRows>(sample));
            }
            R::SubmitArrayBatch(lane.engine, lane.compute, [bounds, blocks = std::move(blocks), width = source.ComponentNumber(), counter = &meanFallbacks](R::ExecutionContext, auto inputs, auto outputs, auto cells)
                                {
                    const auto policy = bounds->View();
                    std::vector<real> row(width);
                    index count = 0;
                    for (index i = 0; i < cells.RowCount(); ++i)
                    {
                        index k = 0;
                        for (const auto &b : blocks)
                            for (index j = 0; j < b.componentNumber; ++j)
                                row[k++] = outputs[b.physicalField](i, b.firstComponent + j);
                        if (policy.Admissible(row))
                            continue;
                        ++count;
                        for (index f = 0; f < inputs.size(); ++f)
                            for (index j = 0; j < inputs[f].Width(); ++j)
                                outputs[f](i, j) = inputs[f](cells(i, 0), j);
                    }
                    counter->fetch_add(count, std::memory_order_relaxed); }, std::move(means), std::move(samples), std::make_tuple(R::ReadAs<R::FixedRows<1>>(cells)));
        }

        static void SampleShield(ValueLane &lane, Connection::StageRoute &route, OptionalRef<const R::Array<real>> turbulenceField)
        {
            auto &out = route.shield->workspace->donorValues;
            if (turbulenceField)
                R::SubmitArrays(lane.engine, lane.compute, [](R::ExecutionContext context, auto cells, auto turbulence, auto values)
                                {
#ifdef DNDS_USE_CUDA
                        if (context.device.space == R::MemorySpace::CUDA)
                            return CUDA::SampleShield(context,values,cells,turbulence);
#endif
                        for (index i = 0; i < values.RowCount(); ++i)
                            values(i, 0) = turbulence(cells(i, 0), 1); }, R::ReadAs<R::FixedRows<1>>(route.donorCells), R::ReadAs<R::UniformTableRows>(*turbulenceField), R::WriteAs<R::FixedRows<1>>(out));
            else
                // Bootstrap packets precede the first mean-gradient pass.
                // Use the fully shielded RANS limit for that predictor.
                R::SubmitArrays(lane.engine, lane.compute, [](R::ExecutionContext context, auto values)
                                {
#ifdef DNDS_USE_CUDA
                        if (context.device.space == R::MemorySpace::CUDA)
                            return CUDA::SampleShield(context,values);
#endif
                        for (index i = 0; i < values.RowCount(); ++i) values(i, 0) = 1; }, R::WriteAs<R::FixedRows<1>>(out));
        }

        std::vector<std::optional<FiniteVolume>> discrete;
        std::vector<std::optional<Physics::Chemistry::ChemicalWorkerPool>> workers;
        std::vector<std::shared_ptr<const AdmissibilityPolicy>> donorBounds;
        std::atomic<index> meanFallbacks{0};
        std::vector<bool> usesShield;
        std::vector<RigidMotion> motion;
        std::vector<std::optional<BoundaryInputs>> incoming;
        std::vector<std::optional<BoundaryInputs>> staging;
        std::vector<std::optional<BoundaryInputs>> accepted;
        index remoteValueBytes = 0;
        bool useAccepted = false;
        bool refreshEveryNonlinearIteration = false;
        bool protocolReady = false;
        std::array<bool, 2> rebuildValueRoute{};
        std::array<std::optional<real>, 2> routeTime;
        std::vector<Connection> connections;
        std::map<std::tuple<index, bool, index>, std::pair<index, index>> previousVolumeDonors;
        index changedDonors = 0;
        uint64_t mapBuilds = 0, bindings = 0, launches = 0, retirements = 0;
        real maximumGap = 0;
        explicit Data(std::shared_ptr<R::CommunicationContext> owner)
            : control(std::move(owner))
        {
            mpi = MPIInfo(control->Communicator());
        }
    };
    struct InterfaceCoupling::RefreshOperation::State
    {
        std::shared_ptr<InterfaceCoupling::Data> data;
        InterfaceCoupling::Data::OperationLease operation;
        real time = 0;
        StateEpoch epoch;
        // Keep sampled local inputs alive independently of the caller's
        // temporary descriptor vector. Receiver packets may retain these
        // snapshots after completion; there is no back-reference to this
        // operation, its engine, or the interface controller.
        std::vector<std::shared_ptr<const InterfaceDonorPublication>> donors;
        std::vector<std::vector<BoundaryInterfaceSource>> sources;
        std::optional<std::vector<std::optional<BoundaryInputs>>> published;
        std::vector<std::optional<BoundaryInputs>> pending;
        R::StreamEvent completion;
        size_t launches = 0;
        bool finished = false;

        State(std::shared_ptr<InterfaceCoupling::Data> owner,
              InterfaceCoupling::Data::OperationLease lock, real physicalTime,
              StateEpoch stateEpoch)
            : data(std::move(owner)), operation(std::move(lock)),
              time(physicalTime), epoch(stateEpoch),
              donors(data->discrete.size()), sources(data->discrete.size())
        {
        }
    };
    namespace
    {
        const auto vectorStarts = [](const FiniteVolume &fv)
        {
            std::vector<index> vectors;
            index first = 0;
            for (const auto &block : fv.Equation().Schema().blocks)
            {
                for (const auto start : block.vectorStarts)
                    vectors.push_back(first + start);
                first += index(block.components.size());
            }
            return Runtime::MetadataBuffer<index>(vectors);
        };
    }
    InterfaceCoupling::InterfaceCoupling(
        const SimulationConfig &config,
        std::shared_ptr<Runtime::CommunicationContext> context,
        const std::vector<std::optional<FiniteVolume>> &localDomains,
        const std::vector<std::optional<Physics::Chemistry::ChemicalWorkerPool>> &workers,
        std::vector<VolumeConnection> volume, real volumeTime, std::shared_ptr<RankExecution> rank)
        : _data(std::make_shared<Data>(CouplingContext(config, std::move(context))))
    {
        auto &data = *_data;
        data.admission = data.control->WithPreflight(config.CheckTransferBatches());
        const auto coupling = data.mpi.comm;
        if (!config.Interfaces().empty())
            data.refreshEveryNonlinearIteration =
                config.Interfaces().front().refreshCadence ==
                "nonlinearIteration";
        data.control->LocalStage([&]
                                 {
            DNDS_check_throw_info(localDomains.size()==config.Domains().size(),"interface domain descriptor count differs");
            data.discrete.resize(localDomains.size());
            data.workers = workers;
            if (data.workers.empty())
                data.workers.resize(localDomains.size());
            DNDS_check_throw_info(data.workers.size() == localDomains.size(),
                                  "interface chemistry-worker descriptor count differs");
            data.donorBounds.resize(localDomains.size());
            data.incoming.resize(localDomains.size());
            data.staging.resize(localDomains.size());
            data.accepted.resize(localDomains.size());
            std::optional<R::Device> localDevice;
            size_t hostThreads = 0;
            for(index iDomain=0;iDomain<index(localDomains.size());++iDomain)
                if(localDomains[iDomain])
                {
                    const auto device = localDomains[iDomain]->Device();
                    DNDS_check_throw_info(!localDevice || *localDevice == device,
                        "interface coupling uses one execution device per rank; local domains must share it");
                    localDevice = device;
                    hostThreads = std::max(hostThreads, size_t(config.Domains()[size_t(iDomain)].settings.execution.hostThreads));
                }
            const auto selected = localDevice.value_or(R::Device::Host());
            if (!rank)
            {
                const bool checked = std::any_of(config.Domains().begin(), config.Domains().end(),
                                                 [](const auto &d) { return d.settings.execution.checkAccess; });
                rank = std::make_shared<RankExecution>(selected, hostThreads, checked);
            }
            DNDS_check_throw_info(rank->Device() == selected, "interface execution does not match the local domains");
            data.valueLane = std::make_unique<Data::ValueLane>(std::move(rank));
            for (const auto &domain : config.Domains())
            {
                data.motion.emplace_back(domain.settings.motion, domain.settings.mesh.dimension);
                data.usesShield.push_back(domain.settings.numerics.riemann.dissipationMode == Riemann::DissipationMode::DES);
            }
            for(index iDomain=0;iDomain<index(localDomains.size());++iDomain)
                if(localDomains[iDomain])
                {
                    data.discrete[iDomain]=*localDomains[iDomain];
                    const auto &fv = *localDomains[iDomain];
                    if (config.TreeOverset() &&
                        (fv.Equation().HasRANS() || fv.Equation().HasMixture() || fv.Settings().numerics.positivity))
                        data.donorBounds[iDomain] = std::make_shared<AdmissibilityPolicy>(fv.PrepareAdmissibility(data.workers[iDomain]));
                    if(localDomains[iDomain]->HasInterfaces())
                    {
                        data.incoming[iDomain]=localDomains[iDomain]->BuildBoundaryInputs(data.workers[iDomain], data.valueLane->compute);
                        data.staging[iDomain]=localDomains[iDomain]->BuildBoundaryInputs(data.workers[iDomain], data.valueLane->compute);
                    }
                } });
        std::optional<R::Device> numericalDevice;
        for (const auto &domain : localDomains)
            if (domain)
                numericalDevice = domain->Device();
        data.participants.emplace(data.control, numericalDevice, config.Domains().front().settings.execution.communication == "nccl");
        // Patch selection uses owned entity views only. Count all directed
        // sides together, including zero rows on nonmembers.
        std::vector<index> counts;
        if (!config.Interfaces().empty())
        {
            data.control->LocalStage([&]
                                     {
        counts.reserve(config.Interfaces().size()*2);
        for (const auto &settings : config.Interfaces())
        {
            Data::Connection connection;
            connection.settings = settings;
            connection.protocol = index(data.connections.size());
            const auto domainIndex = [&](const std::string &name)
            {
                const auto found = std::find_if(config.Domains().begin(), config.Domains().end(), [&](const auto &domain)
                                                { return domain.placement.name == name; });
                return index(found - config.Domains().begin());
            };
            connection.donor = domainIndex(settings.donor);
            connection.receiver = domainIndex(settings.receiver);
            {
                if (auto &fv = data.discrete[connection.donor])
                    connection.patch = fv->BuildBoundaryPatch(settings.donorZone);
                if (auto &fv = data.discrete[connection.receiver])
                {
                    std::vector<InterfacePacketRow> selectedRows;
                    const auto pointRead = fv->ReadBoundaryPoints();
                    const auto points = pointRead.View<R::FixedRows<1>>();
                    for (index iPoint = 0; iPoint < points.RowCount(); ++iPoint)
                        if (points(iPoint, 0).interface && points(iPoint, 0).zone == settings.receiverZone)
                            selectedRows.push_back({static_cast<LocalIndex>(iPoint), false});
                    const auto faceRead = fv->ReadBoundaryFaces();
                    const auto faces = faceRead.View<R::FixedRows<1>>();
                    for (index iFace = 0; iFace < faces.RowCount(); ++iFace)
                        if (faces(iFace, 0).interface && faces(iFace, 0).zone == settings.receiverZone)
                            selectedRows.push_back({static_cast<LocalIndex>(iFace), true});
                    connection.receiverRows = R::Array<InterfacePacketRow>(
                        R::RowLayout::Dense(selectedRows.size(), 1));
                    connection.receiverReferencePoints = R::Array<real>(
                        R::RowLayout::Dense(selectedRows.size(), 3));
                    auto write = connection.receiverRows.Write();
                    auto pointWrite = connection.receiverReferencePoints.Write();
                    const auto rows = write.View<R::FixedRows<1>>();
                    const auto locations = pointWrite.View<R::FixedRows<3, 3>>();
                    for (index iRow = 0; iRow < rows.RowCount(); ++iRow)
                    {
                        rows(iRow, 0) = selectedRows[size_t(iRow)];
                        const auto row = selectedRows[size_t(iRow)];
                        const auto point = row.faceCenter
                                               ? faces(row.row, 0).point
                                               : points(row.row, 0).point;
                        for (int d = 0; d < 3; ++d)
                            locations(iRow, d) = point[size_t(d)];
                    }
                    connection.vectorStarts = vectorStarts(*fv);
                }
            }
            counts.push_back(connection.patch ? connection.patch->Size() : 0);
            counts.push_back(connection.receiverRows.RowCount());
            data.connections.push_back(std::move(connection));
        } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{counts.data(), counts.size()}, coupling);
            DNDS_check_throw_info(std::all_of(counts.begin(), counts.end(), [](index n)
                                              { return n > 0; }),
                                  "interface donor patch or receiver boundary quadrature is globally empty; check zone IDs");
        }
        if (!volume.empty())
            SetVolumeRoutes(config, std::move(volume), volumeTime, 0, false);
    }

    void InterfaceCoupling::SetVolumeRoutes(const SimulationConfig &config, std::vector<VolumeConnection> volume,
                                            real time, int slot, bool replace)
    {
        auto &data = *_data;
        auto operation = data.Enter();
        std::vector<Data::Connection> prepared;
        const auto first = config.Interfaces().size();
        DNDS_check_throw_info(!volume.empty() && (!replace || first + volume.size() == data.connections.size()),
                              "invalid number of moving volume connections");
        data.refreshEveryNonlinearIteration = true;
        data.control->LocalStage([&]
                                 {
            // Erase on assignment so that a missing or multiply written
            // receiver fails collectively before any packet is published.
            using Key = std::pair<index,index>;
            struct Slot { InterfacePacketRow row; BoundaryPoint point; };
            std::map<index,std::map<Key,Slot>> available;
            for (auto &input : volume)
            {
                Data::Connection connection;
                connection.protocol = index(first + prepared.size());
                    connection.donor = input.donor;
                connection.receiver = input.receiver;
                connection.volume.emplace(std::move(input.route));
                DNDS_check_throw_info(index(input.samples.size()) == connection.volume->Size(), "volume sample count differs");
                connection.receiverRows = R::Array<InterfacePacketRow>(R::RowLayout::Dense(input.samples.size(), 1));
                if (auto &fv = data.discrete[connection.receiver])
                {
                    auto [it, inserted] = available.try_emplace(connection.receiver);
                    auto &slots = it->second;
                    if (inserted)
                    {
                        const auto insert = [&](const std::vector<BoundaryPoint> &points, bool center)
                        {
                            for (size_t row = 0; row < points.size(); ++row)
                            {
                                const auto &point = points[row];
                                if (!point.interface) continue;
                                const bool surface = std::any_of(config.Interfaces().begin(),config.Interfaces().end(),[&](const auto &link)
                                { return link.receiver==config.Domains()[connection.receiver].placement.name && link.receiverZone==point.zone; });
                                if (surface) continue;
                                const Key key{point.face,point.quadrature};
                                const bool unique = slots.emplace(key, Slot{{LocalIndex(row),center},point}).second;
                                DNDS_check_throw_info(unique, "duplicate interface point in FV layout");
                            }
                        };
                        insert(fv->BoundaryFaces(), true);
                        insert(fv->BoundaryPoints(), false);
                    }
                    auto output = connection.receiverRows.Write();
                    for (size_t i = 0; i < input.samples.size(); ++i)
                    {
                        const auto &sample = input.samples[i];
                        auto found = slots.find({sample.face,sample.quadrature});
                        const auto &geometry = fv->PreparedGeometry();
                        const index cell = geometry.IsCartesian()
                                               ? geometry.CartesianNumbering().LeafToCell(sample.cell)
                                               : sample.cell;
                        DNDS_check_throw_info(cell >= 0 && found != slots.end() && found->second.point.cell == cell,
                                              "volume receiver disagrees with active FV side or quadrature");
                        const auto &slot = found->second;
                        const auto match = connection.volume->Get(i);
                        const auto world = data.motion[connection.receiver].At(time).WorldPoint(slot.point.point);
                        for (int axis = 0; axis < 3; ++axis)
                            DNDS_check_throw_info(std::abs(world[axis] - match.receiverPoint[axis]) <=
                                1e-11 * (1 + std::abs(match.receiverPoint[axis])), "volume and FV sampling frames disagree");
                        output.View()(i,0) = slot.row;
                        slots.erase(found);
                    }
                    connection.vectorStarts = vectorStarts(*fv);
                }
                else DNDS_check_throw_info(input.samples.empty(), "volume samples on an absent receiver");
                if (replace)
                {
                    const auto &old = data.connections.at(connection.protocol);
                    DNDS_check_throw_info(old.donor == connection.donor && old.receiver == connection.receiver,
                                          "moving volume domain order changed");
                }
                prepared.push_back(std::move(connection));
            }
            for (const auto &domain : available)
                DNDS_check_throw_info(domain.second.empty(), "missing active interface sample"); });
        for (auto &connection : prepared)
            if (!replace)
                data.connections.push_back(std::move(connection));
            else
            {
                auto &old = data.connections.at(connection.protocol);
                // The other DITR slot owns its receiver map through its
                // prepared packet and keeps all persistent bindings.
                old.volume = std::move(connection.volume);
                old.receiverRows = std::move(connection.receiverRows);
                old.stageRoutes[slot].poses.reset();
            }
        data.routeTime.at(slot) = time;
    }
    bool InterfaceCoupling::HasVolumeTime(int slot, real time) const
    {
        return _data->routeTime.at(slot) == time;
    }
    std::vector<InterfaceDonorRow> InterfaceCoupling::DonorRows(int slot) const
    {
        std::vector<InterfaceDonorRow> result;
        for (const auto &connection : _data->connections)
        {
            DNDS_check_throw_info(slot || !_data->useAccepted || connection.acceptedRows,
                                  "accepted donor addresses unavailable until the next accepted interface refresh");
            const auto &rows = !slot && _data->useAccepted
                                   ? connection.acceptedRows
                                   : connection.stageRoutes.at(slot).donorRows;
            DNDS_check_throw_info(rows, "interface donor addresses have not been prepared");
            result.insert(result.end(), rows->begin(), rows->end());
        }
        return result;
    }

    bool InterfaceCoupling::RefreshEveryNonlinearIteration() const
    {
        return _data->refreshEveryNonlinearIteration;
    }
    std::optional<BoundaryInputs> InterfaceCoupling::Inputs(index domain) const
    {
        auto session = _data->Enter();
        DNDS_check_throw_info(domain >= 0 && domain < index(_data->incoming.size()), "invalid interface receiver domain");
        const auto &packets = _data->useAccepted ? _data->accepted : _data->incoming;
        return packets[domain];
    }
    void InterfaceCoupling::Commit() noexcept
    {
        auto session = _data->Enter(true);
        for (auto &connection : _data->connections)
            if (auto it = connection.stageRoutes.find(0); it != connection.stageRoutes.end())
                connection.acceptedRows = it->second.donorRows;
        _data->incoming.swap(_data->accepted);
        _data->useAccepted = true;
    }
    void InterfaceCoupling::Discard() noexcept
    {
        auto session = _data->Enter(true);
        _data->useAccepted = true;
    }
    InterfaceCoupling::MigrationHistory InterfaceCoupling::CaptureHistory() const
    {
        auto lease = _data->Enter();
        MigrationHistory history{_data->incoming, _data->accepted, _data->useAccepted, _data->mapBuilds, _data->remoteValueBytes};
        for (auto *packets : {&history.incoming, &history.accepted})
            for (auto &packet : *packets)
                if (packet && !packet->IsPublished())
                    packet.reset();
        return history;
    }
    void InterfaceCoupling::PublishHistory(MigrationHistory history)
    {
        auto lease = _data->Enter();
        DNDS_check_throw_info(_data->incoming.size() == history.incoming.size() && _data->accepted.size() == history.accepted.size(),
                              "interface migration changed domain count");
        _data->incoming.swap(history.incoming);
        _data->accepted.swap(history.accepted);
        _data->useAccepted = history.useAccepted;
        _data->rebuildValueRoute.fill(true);
        _data->mapBuilds = history.mapBuilds;
        _data->remoteValueBytes = history.remoteValueBytes;
    }
    void InterfaceCoupling::TransferHistory(const InterfaceCoupling &source,
                                            const std::function<BoundaryInputs(index, const BoundaryInputs &)> &transfer)
    {
        auto history = source.CaptureHistory();
        for (size_t i = 0; i < history.incoming.size(); ++i)
            for (auto *packet : {&history.incoming[i], &history.accepted[i]})
                if (*packet)
                    *packet = transfer(index(i), **packet);
        PublishHistory(std::move(history));
    }
    InterfaceDiagnostics InterfaceCoupling::Diagnostics() const
    {
        auto session = _data->Enter();
        InterfaceDiagnostics result;
        for (const auto &connection : _data->connections)
            result.queryPoints += connection.receiverRows.RowCount();
        result.changedDonors = _data->changedDonors;
        index counts[4]{result.queryPoints, result.changedDonors, _data->remoteValueBytes, _data->meanFallbacks.load() + _data->valueLane->CountFallbacks()};
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(
            MPI::ContiguousView<index>{counts, std::size(counts)}, _data->mpi.comm);
        result.queryPoints = counts[0];
        result.changedDonors = counts[1];
        result.remoteValueBytes = counts[2];
        result.meanFallbacks = counts[3];
        result.maximumGap = _data->maximumGap;
        result.maximumGap = MPI::AllreduceValue<MPI::Reduction::Max>(
            result.maximumGap, _data->mpi.comm);
        result.mapBuilds = _data->mapBuilds;
        result.bindings = _data->bindings;
        result.launches = _data->launches;
        result.retirements = _data->retirements;
        return result;
    }
    namespace
    {
        bool SamePose(const Geom::RigidPose &a, const Geom::RigidPose &b)
        {
            return a.rotation == b.rotation && a.translation == b.translation;
        }
    }
    std::vector<index> InterfaceCoupling::Describe(const InterfaceDonorPublication &publication)
    {
        const auto &values = publication._means;
        std::vector<std::vector<index>> logical(
            size_t(values.PhysicalFieldNumber()));
        for (index iField = 0; iField < values.PhysicalFieldNumber();
             ++iField)
            logical[size_t(iField)].assign(
                values.PhysicalField(iField).Width(), -1);
        index first = 0;
        for (index iBlock = 0; iBlock < values.BlockNumber(); ++iBlock)
        {
            const auto location = values.LocateBlock(iBlock);
            for (index j = 0; j < location.componentNumber; ++j)
                logical[size_t(location.physicalField)]
                       [size_t(location.firstComponent + j)] = first + j;
            first += location.componentNumber;
        }
        std::vector<index> result{first, values.PhysicalFieldNumber()};
        for (const auto &field : logical)
            result.push_back(index(field.size()));
        for (const auto &field : logical)
            result.insert(result.end(), field.begin(), field.end());
        return result;
    }

    void InterfaceCoupling::PrepareRoutes(const RefreshOperation::State &state)
    {
        auto &data = *_data;
        const auto &epoch = state.epoch;
        const auto time = state.time;
        // Topology changes with a pose, but schemas and field grouping are
        // invariant for this coupling. Resolve each domain once, including
        // receiver schemas on ranks which never hold the receiving domain.
        if (!data.protocolReady)
        {
            std::vector<MPI::GroupDescription> local;
            MPI::LocalStage(data.mpi, [&]
                            {
                local.resize(data.discrete.size());
                for(size_t k=0;k<local.size();++k)
                    if(const auto &fv=data.discrete[k])
                    {
                        const auto &values=*state.donors[k];
                        const MPIInfo member(fv->Metrics().Communicator());
                        local[k]={member.size,member.rank==0,
                            SchemaJson::array({DescribeSchema(values.Schema()),DescribeSchema(fv->Equation().Schema()),Describe(values)}).dump()};
                    } }, "a rank failed to describe its interface fields");
            const auto canonical = MPI::PublishGroupDescriptions(data.mpi, local, MPI::GroupAudience::Control);
            MPI::LocalStage(data.mpi, [&]
                            {
                std::vector<SchemaJson> layouts;
                layouts.reserve(canonical.size());
                for(size_t k=0;k<canonical.size();++k)
                {
                    DNDS_check_throw_info(!canonical[k].empty() && (!local[k].members || canonical[k]==local[k].bytes),
                                          "interface domain equation schema or field grouping differs between ranks");
                    layouts.push_back(SchemaJson::parse(canonical[k]));
                }
                for(auto &connection:data.connections)
                {
                    const auto &donor=layouts.at(connection.donor);
                    const auto &receiver=layouts.at(connection.receiver);
                    const auto schema=donor.at(0).get<std::string>();
                    const auto mapping=ParseSchema(schema).MapComponentsTo(ParseSchema(receiver.at(1).get<std::string>()));
                    auto descriptor=donor.at(2).get<std::vector<index>>();
                    DNDS_check_throw_info(!mapping.empty() && mapping.size()<=size_t(std::numeric_limits<int>::max()) &&
                        descriptor.size()>=2 && descriptor[0]==index(mapping.size()),
                        "invalid interface donor descriptor or receiver mapping");
                    const index fields=descriptor[1];
                    DNDS_check_throw_info(fields>0 && fields<=descriptor[0] && descriptor.size()==size_t(2+fields+descriptor[0]),
                                          "invalid interface donor field count");
                    index described=0;
                    for(index field=0;field<fields;++field)
                    {
                        const index width=descriptor[size_t(2+field)];
                        DNDS_check_throw_info(width>0 && width<=descriptor[0]-described,"invalid interface donor field width");
                        described+=width;
                    }
                    DNDS_check_throw_info(described==descriptor[0],"interface donor fields do not cover the equation");
                    if(data.discrete[connection.receiver])
                        DNDS_check_throw_info(data.staging[connection.receiver]->QuadratureValues().ComponentNumber()==descriptor[0],
                                              "interface receiver width differs from donor");
                    connection.donorSchema=schema;
                    connection.receiverComponents=R::MetadataBuffer<index>(mapping);
                    connection.donorDescriptor=std::move(descriptor);
                } }, "incompatible interface schemas on another rank");
            data.protocolReady = true;
        }
        // A stage slot keeps its old bindings until every replacement route,
        // field and transport tag is admitted. Unchanged slots stay warm.
        using Surface = Geom::DistributedInterfacePointMap;
        using Route = Data::Connection::StageRoute;
        struct Pending
        {
            Data::Connection *connection;
            Route *destination;
            Route next{};
            R::Array<index> donors;
        };
        std::vector<Pending> changes;
        std::vector<Surface::Input> queries;
        data.control->LocalStage([&]
                                 {
            for(auto &connection:data.connections)
            {
                auto &old=connection.stageRoutes[epoch.coupledStage];
                const auto donorPose=data.motion[connection.donor].At(time).pose;
                const auto receiverPose=data.motion[connection.receiver].At(time).pose;
                if(old.poses && SamePose(old.poses->first,donorPose) && SamePose(old.poses->second,receiverPose))
                    continue;

                auto &change=changes.emplace_back(Pending{&connection,&old,{},{}});
                change.next.poses=std::make_pair(donorPose,receiverPose);
                if(connection.volume) continue;

                auto &query=queries.emplace_back();
                query.mode=connection.settings.routing=="coarseBoxes" ? Geom::InterfaceRoutingMode::CoarseBoxes : Geom::InterfaceRoutingMode::AllGatherBoundary;
                query.settings.maxGap=connection.settings.maxGap;
                query.settings.coarseBoxesPerRank=connection.settings.coarseBoxesPerRank;
                if (data.discrete[connection.donor]) query.donor=connection.patch->WithPose(donorPose);
                auto &points=query.points;
                auto &ids=query.queryIds;
                points=R::Array<real>(R::RowLayout::Dense(connection.receiverRows.RowCount(),3));
                ids=R::Array<index>(R::RowLayout::Dense(connection.receiverRows.RowCount(),1));
                if(const auto &receiver=data.discrete[connection.receiver])
                {
                        const auto frame=receiver->Motion().At(time);
                        auto p=points.Write(); auto key=ids.Write();
                        const auto reference = connection.receiverReferencePoints.Read();
                        CPU::InterfaceQueryRequest request;
                        request.referencePoints = reference.View<R::FixedRows<3, 3>>();
                        request.worldPoints = p.View<R::FixedRows<3, 3>>();
                        request.ids = key.View<R::FixedRows<1, 1>>();
                        request.moving = frame.moving;
                        for (int d = 0; d < 3; ++d)
                        {
                            request.translation[size_t(d)] = frame.pose.translation[d];
                            for (int e = 0; e < 3; ++e)
                                request.rotation[size_t(3*d+e)] = frame.pose.rotation(d,e);
                        }
                        CPU::BuildInterfaceQueries(request);

                }
            } });
        if (changes.empty())
            return;
        std::vector<Surface> surfaces;
        std::vector<Geom::DistributedDonorPointRoute> projections;
        if (!queries.empty())
        {
            surfaces = Surface::MatchBatch(data.control, std::move(queries));
            projections = Geom::DistributedDonorPointRoute::FromSurfaces(data.control, surfaces);
        }

        index changedDonors = 0;
        real maximumGap = data.maximumGap;
        decltype(data.previousVolumeDonors) currentVolumeDonors;
        std::vector<R::RowTransferPlan> returns;
        data.control->LocalStage([&]
                                 {
            size_t projected=0;
            for(auto &change:changes)
            {
                auto &connection=*change.connection;
                auto &route=change.next;
                const auto &receiver=data.discrete[connection.receiver];
                const auto *surface=connection.volume ? nullptr : &surfaces.at(projected);
                auto map=connection.volume ? *connection.volume : std::move(projections.at(projected++));
                {
                    R::Array<index> donors(R::RowLayout::Dense(map.Size(), 1));
                    auto write = donors.Write();
                    const auto donorRows = write.View<R::FixedRows<1>>();
                    const auto previousRead = connection.lastDonors.Read();
                    const auto previous = previousRead.View<R::FixedRows<1>>();
                    const auto rowsRead = connection.receiverRows.Read();
                    const auto rows = rowsRead.View<R::FixedRows<1>>();
                    auto addresses = std::make_shared<std::vector<InterfaceDonorRow>>();
                    route.donorRows = addresses;
                    route.remoteRows = 0;
                    addresses->reserve(map.Size());
                    for(index iPoint=0;iPoint<map.Size();++iPoint)
                    {
                        const auto owner = map.Get(iPoint);
                        const auto sample = rows(iPoint, 0);
                        route.remoteRows += owner.donorRank != data.mpi.rank;
                        addresses->push_back({connection.receiver, sample.row, connection.donor,
                                                   owner.donorOwnedCell, owner.donorRank, sample.faceCenter});
                        donorRows(iPoint,0)=owner.donorCellId;
                        if (surface)
                        {
                            const auto match = surface->Get(iPoint).geometry;
                            donorRows(iPoint,0)=match.donorOriginalId;
                            maximumGap=std::max(maximumGap,match.distance);
                        }
                        if (connection.volume)
                        {
                            const auto address = std::make_tuple(connection.receiver, bool(sample.faceCenter), index(sample.row));
                            const auto key = std::make_pair(connection.donor, owner.donorCellId);
                            const auto it = data.previousVolumeDonors.find(address);
                            if (it != data.previousVolumeDonors.end() && it->second != key)
                                ++changedDonors;
                            currentVolumeDonors.insert_or_assign(address, key);
                        }
                        else if (previous.RowCount() && previous(iPoint,0) != donorRows(iPoint,0))
                            ++changedDonors;
                    }
                    change.donors=std::move(donors);
                }
                std::optional<CFV::FiniteVolumePlan> metrics;
                std::optional<CFV::VariationalReconstructionPlan> reconstruction;
                if(const auto &donor=data.discrete[connection.donor])
                {
                    metrics=donor->Metrics();
                    const auto polynomial=donor->PolynomialReconstruction();
                    if(polynomial) reconstruction=*polynomial;
                }
                route.receiverRows=connection.receiverRows;
                route.sampling.emplace(CFV::DistributedInterfaceSamplingPlan::Local(
                    std::move(metrics),std::move(reconstruction),std::move(map),data.valueLane->compute.Context()));
                route.donorCells=route.sampling->DonorCells();
                    const index fields = connection.donorDescriptor[1];
                    index offset = 2 + fields;
                    route.fields.resize(size_t(fields));
                    for (index iField = 0; iField < fields; ++iField)
                    {
                        auto &field = route.fields[size_t(iField)];
                        const index width =
                            connection.donorDescriptor[size_t(2 + iField)];
                        std::vector<index> logicalComponents(size_t(width), index{});
                        for (index j = 0; j < width; ++j)
                        {
                            const index donorComponent =
                                connection.donorDescriptor[size_t(offset + j)];
                            DNDS_check_throw_info(
                                donorComponent >= 0 &&
                                    donorComponent <
                                        index(connection.receiverComponents.size()),
                                "interface donor field contains an invalid logical component");
                            logicalComponents[size_t(j)] =
                                connection.receiverComponents[size_t(donorComponent)];
                        }
                        field.logicalComponents = R::MetadataBuffer<index>(logicalComponents);
                        offset += width;
                        field.workspace =
                            route.sampling->BuildWorkspace(width);
                        field.values = R::Array<real>(R::RowLayout::Dense(
                            route.receiverRows.RowCount(), width), route.sampling->Device());
                    }
                    if (receiver)
                    {
                        const auto &packet = *data.staging[connection.receiver];
                        std::vector<R::MetadataBuffer<index>> componentMaps;
                        for (const auto &field : route.fields) componentMaps.push_back(field.logicalComponents);
                        route.packet.emplace(route.receiverRows, std::move(componentMaps), connection.vectorStarts,
                            packet.QuadratureValues().ComponentNumber(),
                            packet.QuadratureValues().CoupledField().Owned().RowCount(),
                            packet.FaceCenterValues().CoupledField().Owned().RowCount(),
                            data.valueLane->compute.Context());
                    }
                    const auto execution=data.valueLane->compute.Context();
                    if (execution.device!=R::Device::Host())
                    {
                        if (data.usesShield[connection.receiver])
                            route.receiverRows=route.receiverRows.To(execution.device,execution);
                    }
                if(data.usesShield[connection.receiver])
                {
                    DNDS_check_throw_info(data.usesShield[connection.donor],"DES interface needs a donor with DES shielding enabled");
                    auto &shield=route.shield.emplace();
                    shield.workspace=route.sampling->BuildWorkspace(1);
                    shield.values=R::Array<real>(R::RowLayout::Dense(route.receiverRows.RowCount(),1),route.sampling->Device());
                }
                returns.push_back(route.sampling->ReturnRoute());
            } });

        // Numerical participants can be a strict subset of the coupling.
        // Excluded ranks still enter the control admission with empty slots.
        auto payloads = data.participants->CompactBatch(std::move(returns));
        R::FixedBindingBatch::Requests requests;
        data.control->LocalStage([&]
                                 {
            requests.resize(changes.size());
            if(!data.participants->Participates()) return;
            const auto transport=data.participants->UsesCUDA() ? R::TransferTransport::DevicePacked : R::TransferTransport::Direct;
            for(size_t k=0;k<changes.size();++k)
            {
                const auto &route=changes[k].next;
                const auto &connection=*changes[k].connection;
                const auto channel=std::to_string(connection.protocol)+"-slot-"+std::to_string(epoch.coupledStage);
                const auto append=[&](const Data::Connection::DonorField &field, std::string name)
                {
                    R::TransferOptions options;
                    options.channel=std::move(name);
                    options.provider=data.participants->Provider();
                    requests[k].emplace_back(payloads.at(k),field.workspace->donorValues,field.values,transport,std::move(options));
                };
                for(size_t field=0;field<route.fields.size();++field)
                    append(route.fields[field],"cauchy-interface-"+channel+"-field-"+std::to_string(field));
                if(route.shield) append(*route.shield,"cauchy-des-shield-"+channel);
            } });
        auto bindings = R::FixedBindingBatch::Prepare(data.mpi, requests);
        for (size_t k = 0; k < changes.size(); ++k)
        {
            auto &change = changes[k];
            auto &route = change.next;
            if (data.participants->Participates())
            {
                for (size_t j = 0; j < route.fields.size(); ++j)
                    route.fields[j].result.emplace(std::move(bindings[k][j]));
                if (route.shield)
                    route.shield->result.emplace(std::move(bindings[k].back()));
                data.bindings += bindings[k].size();
            }
            route.mapGeneration = ++data.mapBuilds;
            change.connection->lastDonors = std::move(change.donors);
            *change.destination = std::move(route);
        }
        data.maximumGap = maximumGap;
        data.changedDonors += changedDonors;
        // Only a subset of poses need change. Retain all other histories.
        data.previousVolumeDonors.merge(currentVolumeDonors);
        for (const auto &[key, value] : currentVolumeDonors)
            data.previousVolumeDonors.find(key)->second = value;
    }

    void InterfaceCoupling::SampleDonors(const RefreshOperation::State &state, bool valuesOnly)
    {
        auto &data = *_data;
        const auto &epoch = state.epoch;
        for (auto &connection : data.connections)
        {
            auto &route = connection.stageRoutes.at(epoch.coupledStage);
            const auto &publication = state.donors[size_t(connection.donor)];
            if (valuesOnly)
            {
                DNDS_check_throw_info(
                    route.epoch &&
                        route.epoch->acceptedStep == epoch.acceptedStep &&
                        route.epoch->trial == epoch.trial &&
                        route.epoch->stage == epoch.stage,
                    "interface value refresh has no route for this physical stage");
                DNDS_check_throw_info(
                    route.poses && route.sampling &&
                        !route.fields.empty() &&
                        !connection.donorDescriptor.empty() &&
                        !connection.receiverComponents.empty(),
                    "interface value refresh has no frozen topology");
                DNDS_check_throw_info(
                    SamePose(route.poses->first, data.motion[connection.donor].At(state.time).pose) &&
                        SamePose(route.poses->second, data.motion[connection.receiver].At(state.time).pose),
                    "interface pose changed inside a frozen nonlinear stage");
                if (publication)
                {
                    DNDS_check_throw_info(
                        Describe(*publication) == connection.donorDescriptor,
                        "interface donor grouping changed inside a frozen stage");
                    DNDS_check_throw_info(
                        DescribeSchema(publication->Schema()) ==
                            connection.donorSchema,
                        "interface donor schema changed inside a frozen stage");
                }
            }
            for (index iField = 0;
                 iField < index(route.fields.size()); ++iField)
            {
                std::optional<CFV::DonorInputs> input;
                if (publication)
                    input.emplace(publication->SamplingInputs(iField));
                route.sampling->EvaluateDonors(
                    data.valueLane->engine, data.valueLane->compute, input,
                    *route.fields[size_t(iField)].workspace);
            }
            // Overset queries need not coincide with positivity quadrature
            // points. Validate the assembled equation row in donor axes
            // before sending it, with one decision for all physical fields.
            const auto &bounds = data.donorBounds[connection.donor];
            if (publication && connection.volume && bounds && publication->_kind != InterfaceDonorPublication::Kind::Constant)
            {
                data.CheckVolumeSamples(connection, route, publication->_means, bounds);
            }
            if (route.shield)
            {
                // A shield is a cell diagnostic. Sample its donor mean using
                // the identical route, never extrapolate it as a flow DOF.
                auto &lane = *data.valueLane;
                Data::SampleShield(lane, route, publication && publication->_turbulence ? OptionalRef<const R::Array<real>>(*publication->_turbulence) : nullptr);
            }
        }
    }

    InterfaceCoupling::RefreshOperation InterfaceCoupling::BeginRefreshImpl(
        const std::vector<InterfaceDomainInput> &domains, real time,
        StateEpoch epoch, bool valuesOnly)
    {
        auto state = std::make_shared<RefreshOperation::State>(
            _data, _data->Enter(), time, epoch);
        auto &data = *_data;
        const auto preparePackets = [&]
        {
            DNDS_check_throw_info(domains.size() == data.discrete.size() && std::isfinite(time), "invalid interface refresh descriptors/time");
            for (index iDomain = 0; iDomain < index(domains.size()); ++iDomain)
            {
                const auto &input = domains[iDomain];
                DNDS_check_throw_info(bool(input.values) == bool(data.discrete[iDomain]),
                                      "interface refresh has incomplete or changed domain participation");
                if (input.values)
                {
                    input.values->Validate();
                    state->donors[size_t(iDomain)] =
                        std::make_shared<const InterfaceDonorPublication>(*input.values);
                }
                if (data.discrete[iDomain] && data.discrete[iDomain]->HasInterfaces())
                {
                    if (!data.staging[iDomain])
                        data.staging[iDomain] = data.discrete[iDomain]->BuildBoundaryInputs(data.workers[iDomain], data.valueLane->compute);
                    else
                        data.discrete[iDomain]->BeginBoundaryUpdate(*data.staging[iDomain], data.valueLane->compute);
                }
            }
            // Include warm-stage checks in the existing packet admission.
            // The value-only path checks these in SampleDonors.
            if (!valuesOnly && data.protocolReady)
                for (const auto &connection : data.connections)
                    if (const auto &values = state->donors[connection.donor])
                    {
                        DNDS_check_throw_info(Describe(*values) == connection.donorDescriptor,
                                              "interface donor physical grouping changed after setup");
                        DNDS_check_throw_info(DescribeSchema(values->Schema()) == connection.donorSchema,
                                              "interface donor equation schema changed after setup");
                    }
        };
        // Topology setup has its own collective protocol. No connection can
        // post payloads until all schema, route and workspace setup finishes.
        if (!valuesOnly)
        {
            data.control->LocalStage(preparePackets);
            PrepareRoutes(*state);
        }

        std::exception_ptr failure;
        std::vector<const R::TransferBinding *> fields;
        index remoteBytes = 0;
        auto &lane = *data.valueLane;
        R::StreamEvent producer;
        try
        {
            if (valuesOnly)
                preparePackets();
            SampleDonors(*state, valuesOnly);
            for (const auto &connection : data.connections)
            {
                const auto &route = connection.stageRoutes.at(epoch.coupledStage);
                const auto append = [&](const auto &field)
                {
                    if (field.result)
                        fields.push_back(&*field.result);
                };
                if (route.shield)
                    append(*route.shield);
                for (const auto &field : route.fields)
                    append(field);
                remoteBytes += route.remoteRows * (connection.donorDescriptor.at(0) + index(bool(route.shield))) * sizeof(real);
            }
            producer = lane.compute.Record();
        }
        catch (...)
        {
            failure = std::current_exception();
        }
        auto transfers = R::TransferBatch::SubmitAfter(*data.admission, lane.engine, lane.communication,
                                                       std::move(producer), fields, failure);
        state->launches = transfers.size();
        data.launches += transfers.size();
        data.remoteValueBytes += remoteBytes;
        data.Await(transfers);
        for (auto &connection : data.connections)
        {
            auto &route = connection.stageRoutes.at(state->epoch.coupledStage);
            route.epoch = epoch;
            auto &receiver = data.discrete[connection.receiver];
            const auto donorPose =
                data.motion[connection.donor].At(state->time).pose;
            const auto receiverPose =
                data.motion[connection.receiver].At(state->time).pose;
            // Reserve receiver writes at submission, before any downstream
            // consumer reserves reads. The completion event includes mapping;
            // publication must never acquire a late immediate write lease.
            if (receiver)
            {
                InterfacePacketRotation rotation;
                // Translation moves query points but leaves vector components unchanged.
                // Identical stage axes also cancel exactly, including two rotating frames.
                const bool differentAxes = donorPose.rotation != receiverPose.rotation;
                rotation.donorActive = differentAxes && !donorPose.rotation.isIdentity(0);
                rotation.receiverActive = differentAxes && !receiverPose.rotation.isIdentity(0);
                for (int d = 0; d < 3; ++d)
                    for (int e = 0; e < 3; ++e)
                    {
                        rotation.donor[size_t(3 * d + e)] = donorPose.rotation(d, e);
                        rotation.receiver[size_t(3 * d + e)] = receiverPose.rotation(e, d);
                    }
                auto &packet = *data.staging[connection.receiver];
                // BuildBoundaryInputs owns canonical coupled receiver rows;
                // donor fields may still be segmented and use their mapping.
                auto &quadrature = packet.QuadratureValues().CoupledField().Owned();
                auto &faces = packet.FaceCenterValues().CoupledField().Owned();
                std::vector<R::Array<real>> inputs;
                for (const auto &field : route.fields)
                {
                    inputs.push_back(field.values);
                }
                // Several connections may fill disjoint rows of one packet.
                // Preserve rows written by earlier connections on this lane.
                auto &lane = *data.valueLane;
                DNDS_check_throw_info(route.packet, "interface receiver has no prepared packet operator");
                route.packet->Submit(lane.engine, lane.compute, inputs, quadrature, faces, rotation);
                if (route.shield)
                {
                    DNDS_check_throw_info(packet._shields, "missing interface shield destinations");
                    R::SubmitArrays(lane.engine, lane.compute, [](R::ExecutionContext context, auto rows, auto values, auto q, auto f)
                                    {
#ifdef DNDS_USE_CUDA
                        if (context.device.space == R::MemorySpace::CUDA)
                            return CUDA::ScatterShield(context,rows,values,q,f);
#endif
                        for (index i = 0; i < rows.RowCount(); ++i)
                        {
                            const auto target = rows(i, 0);
                            (target.faceCenter ? f : q)(target.row, 0) = values(i, 0);
                        } }, R::ReadAs<R::FixedRows<1>>(route.receiverRows), R::ReadAs<R::FixedRows<1>>(route.shield->values), R::ReadWriteAs<R::FixedRows<1>>(packet._shields->quadrature), R::ReadWriteAs<R::FixedRows<1>>(packet._shields->centers));
                }
                DNDS_check_throw_info(
                    route.mapGeneration > 0 && !route.fields.empty() &&
                        route.fields.front().workspace &&
                        route.fields.front().workspace->plan,
                    "interface publication lacks a retained matching route");
                state->sources[size_t(connection.receiver)].push_back(
                    {connection.donor, connection.receiver,
                     route.mapGeneration, donorPose, receiverPose,
                     route.fields.front().workspace->plan,
                     state->donors[size_t(connection.donor)]});
            }
        }
        state->pending = data.staging;
        state->completion = data.valueLane->compute.Record();
        return RefreshOperation(std::move(state));
    }
    InterfaceCoupling::RefreshOperation InterfaceCoupling::BeginRefresh(
        const std::vector<InterfaceDomainInput> &domains, real time,
        StateEpoch epoch)
    {
        return BeginRefreshImpl(domains, time, epoch, false);
    }
    InterfaceCoupling::RefreshOperation InterfaceCoupling::BeginValueRefresh(
        const std::vector<InterfaceDomainInput> &domains, real time,
        StateEpoch epoch)
    {
        const bool rebuild = _data->rebuildValueRoute.at(size_t(epoch.coupledStage));
        auto result = BeginRefreshImpl(domains, time, epoch, !rebuild);
        _data->rebuildValueRoute.at(size_t(epoch.coupledStage)) = false;
        return result;
    }

    InterfaceCoupling::RefreshOperation::~RefreshOperation()
    {
        if (_state && !_state->finished)
        {
            MPI::AbortIfSolverFailure(
                "unfinished Cauchy interface refresh operation");
            DNDS_assert_info(false,
                             "interface refresh must be completed or discarded");
        }
    }
    R::StreamEvent
    InterfaceCoupling::RefreshOperation::CompletionEvent() const
    {
        DNDS_check_throw_info(_state && !_state->finished,
                              "interface refresh operation is not active");
        return _state->completion;
    }
    bool InterfaceCoupling::RefreshOperation::Finished() const
    {
        return !_state || _state->finished;
    }
    std::optional<BoundaryInputs>
    InterfaceCoupling::RefreshOperation::Inputs(index domain) const
    {
        DNDS_check_throw_info(_state && _state->finished && _state->published,
                              "interface refresh has no published packets");
        const auto &packets = *_state->published;
        DNDS_check_throw_info(domain >= 0 && domain < index(packets.size()),
                              "invalid interface receiver domain");
        return packets[size_t(domain)];
    }
    void InterfaceCoupling::RefreshOperation::Complete()
    {
        Finish(true);
    }
    std::optional<BoundaryInputs>
    InterfaceCoupling::RefreshOperation::PendingInputs(index domain) const
    {
        DNDS_check_throw_info(_state && domain >= 0 && domain < index(_state->pending.size()),
                              "invalid pending interface receiver domain");
        return _state->pending[size_t(domain)];
    }
    void InterfaceCoupling::RefreshOperation::PublishReady()
    {
        Finish(false);
    }
    void InterfaceCoupling::RefreshOperation::Finish(bool wait)
    {
        DNDS_check_throw_info(_state && !_state->finished,
                              "interface refresh operation is not active");
        auto &state = *_state;
        if (wait)
            state.completion.WaitHost();
        else
            DNDS_check_throw_info(state.completion.Ready(),
                                  "interface refresh publication preceded its completion event");
        auto &data = *state.data;
        data.retirements += state.launches;
        try
        {
            for (index iDomain = 0; iDomain < index(data.discrete.size()); ++iDomain)
                if (data.staging[iDomain])
                    data.discrete[iDomain]->PublishBoundaryInputs(
                        *data.staging[iDomain], state.time, state.epoch,
                        std::move(state.sources[size_t(iDomain)]),
                        // The recorded packet prefix is complete. A host
                        // publication can run on that same lane and must
                        // never wait on its own still-executing callback.
                        data.participants->UsesCUDA() ? std::optional<R::ExecutionStream>(data.valueLane->compute) : std::nullopt);
        }
        catch (...)
        {
            // All transfers are retired. Keep the last valid publication
            // and report the original numerical error to the controller.
            state.finished = true;
            state.operation.Release();
            throw;
        }
        data.incoming.swap(data.staging);
        data.useAccepted = false;
        state.published = data.incoming;
        state.finished = true;
        state.operation.Release();
    }
    void InterfaceCoupling::RefreshOperation::Discard()
    {
        DNDS_check_throw_info(_state && !_state->finished,
                              "interface refresh operation is not active");
        _state->completion.WaitHost();
        _state->data->retirements += _state->launches;
        _state->finished = true;
        _state->operation.Release();
    }
    void InterfaceCoupling::Refresh(
        const std::vector<InterfaceDomainInput> &domains, real time,
        StateEpoch epoch)
    {
        auto operation = BeginRefresh(domains, time, epoch);
        operation.Complete();
    }
}
