#include "Cauchy/Core/DomainMesh.hpp"
#include "Cauchy/Geometry/BackgroundConstruction.hpp"
#include "Cauchy/Discretization/ImmersedWall.hpp"
#include "Geom/Cartesian/StaticMeshBatch.hpp"
#include <cstdlib>
#include "Cauchy/Core/Simulation.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/Cartesian/StaticMesh.hpp"
#include "Geom/Cartesian/LogicalSymmetryPlane.hpp"
#include "Geom/IO/BoundaryCGNS.hpp"
#include "Geom/IO/SerialMeshBatch.hpp"
#include "DNDS/Runtime/Communication/CommunicationPolicies.hpp"
#include "Geom/Geometry/DetachedGeometry.hpp"
#include "Geom/Geometry/WallDistanceBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include <sstream>
#include "DNDS/Serializer/SerializerH5.hpp"
#include "Cauchy/IO/HDFOutputCompression.hpp"
#include "Geom/Unstructured/UnstructuredMeshHelpers.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <filesystem>
#include <set>

namespace DNDS::Cauchy
{
    namespace
    {
        constexpr std::string_view archiveSuffix = ".dnds.h5";
        bool IsArchive(std::string_view path)
        {
            return path.size() >= archiveSuffix.size() && path.substr(path.size() - archiveSuffix.size()) == archiveSuffix;
        }
        std::string ArchiveBase(const std::string &path)
        {
            return IsArchive(path) ? path.substr(0, path.size() - archiveSuffix.size()) : path;
        }
        // Local recipes contain no communication context, progress callback
        // or mesh owner. The controller attaches these to provider inputs.
        DNDS_LOCAL_OPERATOR std::optional<Geom::Periodicity> ReaderFrames(const MeshSettings &settings)
        {
            DNDS_check_throw_info(!settings.repartition, "mesh.repartition requires a distributed .dnds.h5 input");
            if (settings.periodicLengths == std::array<real, 3>{0, 0, 0})
                return {};
            Geom::Periodicity frames;
            for (int d = 0; d < 3; ++d)
            {
                frames.translation[d + 1].map().setZero();
                frames.translation[d + 1].map()[d] = settings.periodicLengths[d];
            }
            return frames;
        }

        DNDS_LOCAL_OPERATOR void SolverOptions(const ExecutionSettings &execution, Geom::PrepareMeshOptions &options)
        {
            options.buildSerialOut = false;
            options.reorderCells = 1;
            options.coreFirst = execution.coreFirstCellOrdering.value_or(execution.overlap);
            options.reorderParts = OMP::DistributedThreads();
        }

        DNDS_LOCAL_OPERATOR std::shared_ptr<const Geom::UnstructuredMeshState> SolverFrame(
            const MeshSettings &settings, const Geom::UnstructuredMeshState &state)
        {
            const real angle = settings.rotationZDegrees * std::acos(real(-1)) / 180;
            const real c = std::cos(angle), s = std::sin(angle);
            Eigen::Matrix3d rotation;
            rotation << c, -s, 0, s, c, 0, 0, 0, 1;
            return Geom::TransformNativeGeometry(state, rotation, settings.scale);
        }

        struct Ingress : Geom::Setup::MeshMember
        {
            const DomainMeshInput &input;
            explicit Ingress(const DomainMeshInput &in)
                : MeshMember(MPIInfo(in.context->Communicator())), input(in) {}

            // Agree the reader branch and exact frame before invoking a
            // subgroup file provider. SimulationConfig already admits the
            // complete group configuration on the parent communicator.
            std::string Describe() const
            {
                const auto &s = input.domain.settings.mesh;
                DNDS_check_throw_info(s.kind == "unstructured" && !s.file.empty(), "expected an unstructured mesh file");
                DNDS_check_throw_info(!input.solverFrame || (std::isfinite(s.scale) && s.scale > 0 && std::isfinite(s.rotationZDegrees)),
                                      "invalid unstructured solver-frame transform");
                std::ostringstream text;
                text << s.dimension << '/' << s.elevation << '/' << s.bisect << '/' << s.repartition << '/'
                     << input.domain.settings.implicit.collectiveChecks << '/' << input.solverFrame << std::hexfloat;
                if (input.solverFrame)
                    text << '/' << s.rotationZDegrees << '/' << s.scale;
                for (auto length : s.periodicLengths)
                    text << '/' << length;
                text << '/' << s.file;
                return text.str();
            }

            // Only this controller adapter combines the local recipe with
            // the selected membership and the progress reporting channel.
            Geom::SerialMeshInput ReaderInput(const std::shared_ptr<Runtime::CommunicationContext> &context) const
            {
                const auto &s = input.domain.settings.mesh;
                std::optional<Geom::NativePeriodicImportOptions> periodic;
                if (auto frames = ReaderFrames(s))
                {
                    periodic.emplace();
                    periodic->frames = std::move(*frames);
                    periodic->progress = input.progress;
                }
                auto mapper = [ids = s.boundaryIds](const std::string &name)
                {
                    const auto found = ids.find(name);
                    DNDS_check_throw_info(found != ids.end(), "CGNS boundary name is absent from mesh.boundaryIds: " + name);
                    return found->second;
                };
                return {mpi, s.dimension, 0, {1, true, Geom::MeshAuditOptions{}, context}, std::move(periodic), Geom::NativeSerialDistribution::ReaderOwned, Geom::CGNSFileInput{s.file, std::move(mapper)}};
            }

            Geom::SolverMeshInput SolverInput(Geom::NativeOwnedMeshData owned) const
            {
                Geom::PrepareMeshOptions options;
                SolverOptions(input.domain.settings.execution, options);
                options.progress = input.progress;
                return {mpi, std::move(owned), std::move(options)};
            }

            ssp<Geom::UnstructuredMesh> Finish(std::shared_ptr<const Geom::UnstructuredMeshState> state) const
            {
                const auto &settings = input.domain.settings.mesh;
                if (input.solverFrame && (settings.scale != 1 || settings.rotationZDegrees != 0))
                {
                    auto stage = input.progress.Stage("mesh/geometry");
                    state = SolverFrame(settings, *state);
                }
                return Geom::UnstructuredMesh::FromNative(mpi, std::move(state));
            }
        };
    }

    static std::vector<ssp<Geom::UnstructuredMesh>> PrepareNativeDomains(
        const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<DomainMeshInput>> &inputs,
        const std::vector<std::shared_ptr<Runtime::CommunicationContext>> &contexts)
    {
        const MPIInfo control(context->Communicator());
        Geom::Setup::MeshGroup<Ingress> batch(control, context, inputs);
        std::vector<std::optional<Geom::SolverMeshInput>> owned;
        MPI::LocalStage(control, [&]
                        { owned.resize(inputs.size()); });
        std::vector<std::reference_wrapper<Ingress>> archives;
        MPI::LocalStage(control, [&]
                        {
            for(Ingress &mesh : batch.members)
                if(IsArchive(mesh.input.domain.settings.mesh.file)) archives.push_back(mesh); });
        OMP::set_full_parallel_OMP();
        // Archive cells already include any elevation and bisection. Keep
        // only the file protocol on each membership, then restore together.
        if (MPI::AllreduceValue<MPI::Reduction::Max>(int(!archives.empty()), control.comm))
        {
            const real started = MPI_Wtime();
            std::vector<std::optional<Geom::MeshArchiveInput>> files;
            std::vector<Diagnostics::SetupProgress::Scope> stages;
            MPI::LocalStage(control, [&]
                            {
                files.resize(inputs.size());
                for (Ingress &mesh : archives)
                {
                    const auto &s = mesh.input.domain.settings.mesh;
                    stages.emplace_back(mesh.input.progress.Stage("mesh/read-archive"));
                    files[mesh.slot].emplace(Geom::MeshArchiveInput{mesh.mpi, Serializer::SerializerFactory("H5"),
                        ArchiveBase(s.file), s.repartition, s.partition, 1, true});
                } });
            auto restored = Geom::ReadMeshArchivesOwned(control, context, std::move(files));
            const auto elapsed = MPI_Wtime() - started;
            MPI::LocalStage(control, [&]
                            {
                for (Ingress &mesh : archives)
                {
                    const auto &in = mesh.input;
                    auto &data = restored[mesh.slot].value();
                    DNDS_check_throw_info(data.dimension == in.domain.settings.mesh.dimension, "distributed mesh dimension differs from mesh.dimension");
                    data.communication = contexts[mesh.slot];
                    for (auto &[kind, space] : data.spaces)
                        space = space.WithCommunication(data.communication);
                    in.timings.meshIngress = elapsed;
                    owned[mesh.slot].emplace(mesh.SolverInput(std::move(data)));
                } });
        }
        if (MPI::AllreduceValue<MPI::Reduction::Max>(int(archives.size() != batch.members.size()), control.comm))
        {
            struct RestoreTeam
            {
                ~RestoreTeam() { OMP::set_full_parallel_OMP(); }
            } restore;
            OMP::set_serial_ingress_OMP();
            const real started = MPI_Wtime();
            std::vector<std::optional<Geom::SerialMeshInput>> files;
            std::vector<Diagnostics::SetupProgress::Scope> reads;
            MPI::LocalStage(control, [&]
                            {
                files.resize(inputs.size());
                for(Ingress &mesh : batch.members)
                    if(!owned[mesh.slot])
                    {
                        const auto &in=mesh.input;
                        reads.emplace_back(in.progress.Stage("mesh/read"));
                        files[mesh.slot].emplace(mesh.ReaderInput(contexts[mesh.slot]));
                    } });
            auto data = Geom::ReadSerialMeshesOwned(control, context, std::move(files));
            OMP::set_full_parallel_OMP();
            const auto elapsed = MPI_Wtime() - started;
            MPI::LocalStage(control, [&]
                            {
                for(Ingress &mesh : batch.members)
                    if(auto &result=data[mesh.slot])
                    {
                        const auto &in=mesh.input;
                        in.timings.meshIngress=elapsed;
                        owned[mesh.slot].emplace(mesh.SolverInput(std::move(*result)));
                    } });
        }
        {
            std::vector<std::optional<Geom::MeshDerivationInput>> readers;
            std::vector<Diagnostics::SetupProgress::Scope> stages;
            int active = 0;
            MPI::LocalStage(control, [&]
                            {
                readers.resize(inputs.size());
                for(Ingress &mesh : batch.members)
                {
                    const auto &s=mesh.input.domain.settings.mesh;
                    if(IsArchive(s.file)) continue;
                    active=1;
                    stages.emplace_back(mesh.input.progress.Stage("mesh/partition"));
                    readers[mesh.slot].emplace(Geom::MeshDerivationInput{
                        mesh.mpi,std::move(owned[mesh.slot]->owned),s.partition,s.elevation,s.bisect});
                } });
            if (MPI::AllreduceValue<MPI::Reduction::Max>(active, control.comm))
            {
                const auto started = MPI_Wtime();
                auto partitions = Geom::DeriveAndPartitionNativeMeshesOwned(control, context, std::move(readers));
                const auto elapsed = MPI_Wtime() - started;
                MPI::LocalStage(control, [&]
                                {
                    for(Ingress &mesh : batch.members)
                        if(auto &part=partitions[mesh.slot])
                        {
                            owned[mesh.slot]->owned=std::move(*part);
                            mesh.input.timings.meshIngress+=elapsed;
                        } });
            }
        }
        const auto start = MPI_Wtime();
        auto states = Geom::PrepareNativeMeshesForSolverOwned(control, context, std::move(owned));
        const auto preparation = MPI_Wtime() - start;
        std::vector<ssp<Geom::UnstructuredMesh>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for(Ingress &mesh : batch.members)
            {
                const auto transform=MPI_Wtime();
                results[mesh.slot]=mesh.Finish(std::move(states[mesh.slot]));
                mesh.input.timings.meshPreparation=preparation+(MPI_Wtime()-transform);
            } });
        return results;
    }

    ssp<Geom::UnstructuredMesh> ReadDomainMesh(const DomainConfig &domain, const MPIInfo &mpi,
                                               const std::shared_ptr<Runtime::CommunicationContext> &communication, DomainSetupTimings &timings,
                                               Diagnostics::SetupProgress progress)
    {
        DNDS_check_throw_info(communication && mpi.comm != MPI_COMM_NULL, "unstructured reader requires a mesh communicator");
        int order = MPI_UNEQUAL;
        DNDS_check_throw_info(MPI_Comm_compare(mpi.comm, communication->Communicator(), &order) == MPI_SUCCESS &&
                                  (order == MPI_IDENT || order == MPI_CONGRUENT),
                              "unstructured mesh reader context mismatch");
        auto meshes = ReadDomainMeshes(communication, {DomainMeshInput{domain, communication, timings, progress}});
        return std::move(meshes.front());
    }

    PreparedDomainGeometry ReadDomainGeometry(const DomainConfig &domain, const MPIInfo &mpi,
                                              const std::shared_ptr<Runtime::CommunicationContext> &communication, DomainSetupTimings &timings,
                                              Diagnostics::SetupProgress progress)
    {
        if (domain.settings.mesh.kind == "unstructured")
        {
            auto mesh = ReadDomainMesh(domain, mpi, communication, timings, progress);
            return PrepareUnstructuredDomainGeometry(std::move(mesh), mpi.comm, domain.settings.implicit.collectiveChecks);
        }
        auto loaded = ReadCartesianDomains(communication, {DomainMeshInput{domain, communication, timings, progress}});
        return std::move(loaded.front().value());
    }

    namespace
    {
        struct TreeInput
        {
            std::optional<CartesianMeshSettings> posed;
            real cap = 0;

            DNDS_LOCAL_OPERATOR void Prepare(const DomainSettings &settings)
            {
                DNDS_check_throw_info(settings.mesh.kind == "cartesian", "unknown domain geometry kind");
                if (settings.immersedWall.enabled && settings.immersedWall.followBand > 0)
                    posed.emplace(ImmersedWall::Sizing(settings, 0));
                if (settings.mesh.cartesian.wallRefinement.maximumLevel >= 0)
                {
                    if (!posed)
                        posed.emplace(settings.mesh.cartesian);
                    posed->wallRefinement.fluxOrder = settings.numerics.RHSIntegrationOrder();
                    posed->wallRefinement.reconstructionOrder = settings.numerics.cfv.intOrder;
                }
                cap = ImmersedWall::MinimumPassiveCap(settings);
            }

            template <class Zones>
            DNDS_LOCAL_OPERATOR static void Validate(const DomainSettings &settings, const Zones &zones)
            {
                const auto &cart = settings.mesh.cartesian;
                if (cart.archive.empty() || !settings.immersedWall.enabled)
                    return;
                for (const int zone : zones)
                    for (const auto &body : cart.wall.bodies)
                        DNDS_check_throw_info(zone != body.zone, "immersed wall zone cannot be shared with an archived Cartesian root side");
                const int side = cart.wall.symmetrySide;
                if (side >= 0)
                    DNDS_check_throw_info(zones[side] == cart.boundaryZones[side],
                                          "Cartesian archive symmetry zone differs from the configured slip-wall zone");
            }
        };
    }

    std::vector<std::optional<PreparedDomainGeometry>> ReadDomainGeometries(
        const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<DomainMeshInput>> &inputs,
        std::vector<Geom::Cartesian::CartesianArchiveBatch::Slot> embedded)
    {
        DNDS_check_throw_info(context, "missing domain mesh control context");
        const MPIInfo control(context->Communicator());
        using Batch = Geom::Cartesian::StaticMeshBatch;
        std::vector<std::optional<PreparedDomainGeometry>> results;
        std::vector<std::optional<DomainMeshInput>> native;
        std::vector<TreeInput> requests;
        std::vector<Batch::Slot> trees;
        std::vector<Runtime::CommunicationPolicies::Setting> settings;
        std::array<int, 2> needed{};
        MPI::LocalStage(control, [&]
                        {
            if (embedded.empty()) embedded.resize(inputs.size());
            DNDS_check_throw_info(embedded.size() == inputs.size(), "checkpoint geometry slot count differs");
            results.resize(inputs.size());
            native.resize(inputs.size());
            requests.resize(inputs.size());
            trees.resize(inputs.size());
            settings.resize(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                const auto &in = inputs[i];
                DNDS_check_throw_info(!embedded[i] || (in && in->domain.settings.mesh.kind == "cartesian"),
                                      "unexpected Cartesian checkpoint source");
                if (!in) continue;
                DNDS_check_throw_info(in->context, "missing domain input context");
                const auto &s = in->domain.settings;
                const bool tree = s.mesh.kind == "cartesian";
                DNDS_check_throw_info(tree || s.mesh.kind == "unstructured", "unknown domain geometry kind");
                settings[i] = {in->context, s.implicit.collectiveChecks, MPI_COMM_NULL,
                               embedded[i] ? "embedded" : tree ? "tree" : "native"};
                needed[tree] = 1;
                if (!tree) native[i].emplace(*in);
                else if (!embedded[i]) requests[i].Prepare(s);
            } });
        const auto policies = Runtime::CommunicationPolicies::Prepare(control, settings);
        MPI::AllreduceInPlace<MPI::Reduction::Max>(needed, control.comm);
        Batch::Round pending;
        const auto start = MPI_Wtime();
        if (needed[1])
        {
            MPI::LocalStage(control, [&]
                            {
                const bool profile = std::getenv("DNDS_CAUCHY_PROFILE_CARTESIAN_SETUP") != nullptr;
                for (size_t i = 0; i < inputs.size(); ++i)
                    if (inputs[i] && !native[i] && !embedded[i])
                    {
                        const auto &in = *inputs[i];
                        const auto &mesh = in.domain.settings.mesh;
                        const auto &request = requests[i];
                        trees[i].emplace(Batch::Input{mesh.dimension, request.posed ? *request.posed : mesh.cartesian,
                                                      policies[i], in.progress, profile, ImmersedWall::PassiveMotion(in.domain.settings, 0, 0), request.cap});
                    } });
            pending.Submit(context, trees, std::move(embedded));
        }
        const auto submitted = MPI_Wtime();
        std::vector<ssp<Geom::UnstructuredMesh>> meshes;
        if (needed[0])
            meshes = PrepareNativeDomains(context, native, policies);
        const auto joining = MPI_Wtime();
        std::vector<Batch::Result> prepared;
        if (needed[1])
            prepared = pending.Wait();
        const auto elapsed = (submitted - start) + (MPI_Wtime() - joining);
        MPI::LocalStage(control, [&]
                        {
            for (size_t i = 0; i < inputs.size(); ++i)
                if (inputs[i])
                {
                    if (native[i])
                    {
                        results[i].emplace(std::move(meshes[i]));
                        continue;
                    }
                    std::visit([&](auto &tree) {
                        if (trees[i]) TreeInput::Validate(inputs[i]->domain.settings, tree.space.Mesh().BoundaryZones());
                        results[i].emplace(std::move(tree.space), std::move(tree.solid), nullptr, nullptr,
                                           std::move(tree.wall), std::move(tree.passive));
                    }, prepared[i].value());
                    inputs[i]->timings.meshPreparation = elapsed;
                } });
        return results;
    }

    std::vector<std::optional<PreparedDomainGeometry>> ReadCartesianDomains(
        const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<DomainMeshInput>> &inputs)
    {
        DNDS_check_throw_info(context, "missing Cartesian mesh control context");
        MPI::LocalStage(MPIInfo(context->Communicator()), [&]
                        {
            for (const auto &in : inputs)
                if (in) DNDS_check_throw_info(in->domain.settings.mesh.kind == "cartesian", "expected a Cartesian domain"); });
        return ReadDomainGeometries(context, inputs);
    }

    std::vector<ssp<Geom::UnstructuredMesh>> ReadDomainMeshes(
        const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<DomainMeshInput>> &inputs)
    {
        DNDS_check_throw_info(context, "missing native mesh control context");
        std::vector<ssp<Geom::UnstructuredMesh>> meshes;
        const MPIInfo control(context->Communicator());
        MPI::LocalStage(control, [&]
                        {
            meshes.resize(inputs.size());
            for (const auto &in : inputs)
                if (in) DNDS_check_throw_info(in->domain.settings.mesh.kind == "unstructured", "expected an unstructured domain"); });
        auto geometry = ReadDomainGeometries(context, inputs);
        MPI::LocalStage(control, [&]
                        {
            for (size_t i = 0; i < inputs.size(); ++i)
                if (geometry[i]) meshes[i] = geometry[i]->UnstructuredOwner(); });
        return meshes;
    }

    namespace
    {
        struct WallSource : Geom::Setup::MeshMember
        {
            const DomainWallInput &input;
            bool available;
            explicit WallSource(const DomainWallInput &in)
                : MeshMember(in.mesh.getMPI()), input(in), available(in.mesh.HasNodeWallDist()) {}

            std::string Describe() const
            {
                const auto &mesh = input.settings.mesh;
                std::ostringstream result;
                result << available << '/' << mesh.includeSlipWallDistance;
                if (!available || mesh.includeSlipWallDistance)
                {
                    result << '/' << mesh.wallSearch.backend << '/' << mesh.wallDistExecution;
                    for (const auto &[zone, condition] : input.settings.boundaries)
                        if (Selected(condition))
                            result << '/' << zone.size() << '/' << zone;
                }
                return result.str();
            }
            bool Selected(const BoundarySettings &boundary) const
            {
                return boundary.kind == "noSlipWall" ||
                       (input.settings.mesh.includeSlipWallDistance && boundary.kind == "slipWall");
            }
            Geom::WallDistanceBatch::Input Request() const
            {
                Geom::UnstructuredMesh::WallDistOptions options;
                options.search = input.settings.mesh.wallSearch;
                options.wallDistExecution = input.settings.mesh.wallDistExecution;
                return {input.mesh, [this](auto zone)
                        {
                            const auto &boundaries = input.settings.boundaries;
                            const auto found = boundaries.find(std::to_string(zone));
                            return found != boundaries.end() && Selected(found->second);
                        },
                        std::move(options)};
            }
        };
    }

    void EnsureDomainWallDistances(const MPIInfo &control, const std::vector<std::optional<DomainWallInput>> &inputs,
                                   std::shared_ptr<Runtime::CommunicationContext> context)
    {
        Geom::Setup::MeshGroup<WallSource> batch(control, std::move(context), inputs);
        std::vector<std::optional<Geom::WallDistanceBatch::Input>> builders;
        std::vector<Diagnostics::SetupProgress::Scope> stages;
        MPI::LocalStage(control, [&]
                        {
            builders.resize(inputs.size());
            stages.reserve(batch.members.size());
            for(const WallSource &source : batch.members)
                if(!source.available || source.input.settings.mesh.includeSlipWallDistance)
                {
                    stages.push_back(source.input.progress.Stage("mesh/wall-distance",
                        source.input.settings.mesh.includeSlipWallDistance ? "compute from no-slip and slip zones" : "compute from no-slip zones"));
                    builders[source.slot].emplace(source.Request());
                }
                else
                {
                    auto used=source.input.progress.Stage("mesh/wall-distance","reuse published nodal vectors");
                } });
        if (MPI::AllreduceValue<MPI::Reduction::Max>(int(!stages.empty()), control.comm))
            Geom::WallDistanceBatch::Build(batch.Context(), builders);
    }

    ssp<Geom::UnstructuredMesh> EnsureDomainWallDistance(
        ssp<Geom::UnstructuredMesh> mesh,
        const DomainSettings &settings, Diagnostics::SetupProgress progress)
    {
        EnsureDomainWallDistances(mesh->getMPI(), {DomainWallInput{*mesh, settings, progress}});
        return mesh;
    }

    void WritePartitionedMeshes(const SimulationConfig &config, MPI_Comm control)
    {
        DomainPlacement placement(control, config.RankGroups());
        bool wallOnly = false;
        for (const auto &domain : config.Domains())
            wallOnly = wallOnly || (domain.settings.mesh.kind == "cartesian" && domain.settings.mesh.cartesian.partitionTarget == "wall");
        std::optional<index> sized;
        std::vector<std::string> inputs;
        for (index id = 0; id < placement.DomainNumber(); ++id)
        {
            const auto &domain = config.Domains()[id];
            const auto &mesh = domain.settings.mesh;
            inputs.push_back(mesh.file);
            inputs.push_back(mesh.cartesian.wall.file);
            inputs.push_back(mesh.cartesian.archive);
            for (const auto &s : mesh.cartesian.meshSizeSources)
                inputs.push_back(s.file);
            if (mesh.kind == "cartesian" && mesh.cartesian.partitionTarget == "sizedBackground")
            {
                DNDS_check_throw_info(!wallOnly && !sized && config.TreeOverset() &&
                                          config.TreeOverset()->background == domain.placement.name,
                                      "sizedBackground requires one TreeOverset background");
                sized = id;
            }
        }
        std::vector<std::string> bases;
        std::set<std::filesystem::path> destinations;
        // Check every destination on every control rank before disjoint groups open files.
        for (const auto &domain : config.Domains())
        {
            const auto &mesh = domain.settings.mesh;
            const bool cartesian = mesh.kind == "cartesian";
            if ((sized && index(bases.size()) != *sized) || (wallOnly && (!cartesian || mesh.cartesian.partitionTarget != "wall")))
            {
                bases.emplace_back();
                continue;
            }
            DNDS_check_throw_info(!cartesian || sized || mesh.cartesian.partitionTarget == "domain" || mesh.cartesian.partitionTarget == "wall", "invalid Cartesian partition target");
            DNDS_check_throw_info(!cartesian || mesh.cartesian.partitionTarget != "wall" || !mesh.cartesian.wall.file.empty(), "wall partition output requires mesh.cartesian.wall.file");
            DNDS_check_throw_info(cartesian || (!mesh.file.empty() && !IsArchive(mesh.file)),
                                  "unstructured partitionMeshOnly requires CGNS input");
            DNDS_check_throw_info(!cartesian || !mesh.partitionWallDistance, "Cartesian partition output does not support unstructured wall distance");
            auto base = ArchiveBase(mesh.partitionOutput);
            if (mesh.partitionOutput.empty())
                base = cartesian ? config.Output().prefix + "-D" + std::to_string(bases.size()) : Geom::MeshH5Path(mesh.file, int(domain.placement.ranks.size()), mesh.elevation, mesh.bisect);
            DNDS_check_throw_info(!base.empty() && destinations.insert(std::filesystem::weakly_canonical(base + std::string(archiveSuffix))).second,
                                  "partition archive paths must be distinct; set mesh.partitionOutput for domains sharing an input mesh");
            if (cartesian && !mesh.cartesian.wall.file.empty() && std::filesystem::exists(base + std::string(archiveSuffix)))
                DNDS_check_throw_info(!std::filesystem::equivalent(base + std::string(archiveSuffix), mesh.cartesian.wall.file),
                                      "Cartesian archive would overwrite the input wall");
            bases.push_back(base);
        }
        for (const auto &base : bases)
            if (!base.empty())
                for (const auto &input : inputs)
                    if (!input.empty())
                        DNDS_check_throw_info(std::filesystem::weakly_canonical(base + std::string(archiveSuffix)) != std::filesystem::weakly_canonical(input) &&
                                                  (!std::filesystem::exists(base + std::string(archiveSuffix)) || !std::filesystem::exists(input) ||
                                                   !std::filesystem::equivalent(base + std::string(archiveSuffix), input)),
                                              "partition archive would overwrite an input mesh or wall");
        using Images = Geom::Cartesian::CartesianSolidSnapshotBatch;
        const MPIInfo batch(placement.Control());
        std::vector<DomainSetupTimings> fileTimings(bases.size());
        std::vector<std::optional<DomainMeshInput>> partitions(bases.size());
        std::vector<index> writers;
        MPI::LocalStage(batch, [&]
                        {
            for (auto id : placement.LocalDomains())
                if (!bases[id].empty())
                {
                    writers.push_back(id);
                    if (wallOnly || sized) continue;
                    const auto &domain = config.Domains()[id];
                    partitions[id].emplace(DomainMeshInput{domain, placement.Context(id), fileTimings[id], {}, false});
                } });
        std::vector<std::optional<PreparedDomainGeometry>> geometry(bases.size());
        if (sized)
            geometry[*sized] = BuildSizedBackground(config, placement, *sized);
        else if (!wallOnly)
            geometry = ReadDomainGeometries(placement.ControlContext(), partitions);
        std::vector<ssp<Geom::UnstructuredMesh>> files;
        MPI::LocalStage(batch, [&]
                        {
            files.resize(bases.size());
            for (auto id : writers)
                if (geometry[id] && !geometry[id]->IsCartesian())
                    files[id] = geometry[id]->UnstructuredOwner(); });
        if (std::any_of(config.Domains().begin(), config.Domains().end(), [](const auto &domain)
                        { return domain.settings.mesh.kind == "unstructured" && domain.settings.mesh.partitionWallDistance; }))
        {
            std::vector<std::optional<DomainWallInput>> walls;
            MPI::LocalStage(MPIInfo(control), [&]
                            {
                walls.resize(files.size());
                for(auto id:placement.LocalDomains())
                    if(files[id] && config.Domains()[id].settings.mesh.partitionWallDistance)
                        walls[id].emplace(DomainWallInput{*files[id],config.Domains()[id].settings,{}}); });
            EnsureDomainWallDistances(MPIInfo(placement.Control()), walls, placement.ControlContext());
        }
        // Capture the original-frame primary cones and tree images before
        // any writer opens its file. A stronger tree balance claim requires
        // contact discovery even when its face topology is already available.
        std::vector<std::optional<Geom::NativeOwnedMeshData>> primary;
        std::vector<Images::SourceSlot> sources;
        std::vector<MPI::GroupDescription> inventories;
        MPI::LocalStage(batch, [&]
                        {
            primary.resize(bases.size());
            sources.resize(bases.size());
            inventories.resize(bases.size());
            for (const auto id : writers)
            {
                if (files[id])
                {
                    const auto &mpi = files[id]->getMPI();
                    auto &inventory = inventories[id];
                    inventory.members = mpi.size;
                    inventory.leader = !mpi.rank;
                    primary[id].emplace(Geom::NativeMeshAssembler::CaptureLocal(*files[id]->CurrentNativeState(), mpi,
                        inventory.bytes, Geom::NativeMeshAssembler::CaptureScope::Primary));
                }
                else if (geometry[id])
                {
                    const auto balance = Geom::Cartesian::StaticBalance(sized ? InitialBackgroundSizing(config, *sized, 0)
                                                                            : config.Domains()[id].settings.mesh.cartesian);
                    geometry[id]->VisitSource([&](const auto &source) {
                        using Source = std::decay_t<decltype(source)>;
                        if constexpr (!std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
                        {
                            constexpr int dim = std::is_same_v<Source, CartesianDomainSource<2>> ? 2 : 3;
                            sources[id].emplace(Images::Source<dim>{source.space, source.solid, balance});
                        }
                    });
                }
            } });
        MPI::AgreeGroupDescriptions(batch, inventories);
        std::vector<std::optional<Geom::BoundaryArchiveImage>> preparedWalls;
        if (wallOnly)
        {
            std::vector<std::optional<Geom::BoundaryFileInput>> requests;
            MPI::LocalStage(batch, [&]
                            {
                requests.resize(bases.size());
                for (const auto id : writers)
                {
                    const auto &settings = config.Domains()[id].settings.mesh;
                    std::optional<Geom::BoundarySymmetry> symmetry;
                    if (settings.cartesian.wall.symmetrySide >= 0)
                        symmetry = Geom::Cartesian::LogicalSymmetryPlane::FromSettings(settings.cartesian, settings.dimension).AsBoundarySymmetry();
                    requests[id] = Geom::Cartesian::WallFile(settings.dimension, settings.cartesian.wall, placement.Context(id), std::move(symmetry));
                } });
            auto walls = Geom::ReadBoundaryFiles(placement.ControlContext(), requests);
            preparedWalls = Geom::BoundaryArchiveImage::Capture(batch, walls);
        }
        auto snapshots = Images::Capture(placement.ControlContext(), sources);
        Geom::Setup::PrepareGroups(batch, writers, [&](index id)
                                   {
            const auto &domain = config.Domains()[id];
            const auto context = placement.Context(id);
            const MPIInfo mpi(context->Communicator());
            const auto &settings = domain.settings.mesh;
            const auto compression = SelectHDFOutput(mpi.comm, settings.hdfChunkSize, settings.hdfDeflateLevel,
                                                     settings.hdfBitshuffleLZ4, settings.hdfCompression);
            if (settings.kind == "cartesian")
            {
                if (settings.cartesian.partitionTarget == "wall")
                {
                    const auto path = bases[id] + std::string(archiveSuffix);
                    context->LocalStage([&]
                                        { if (!mpi.rank && std::filesystem::path(path).has_parent_path())
                                              std::filesystem::create_directories(std::filesystem::path(path).parent_path()); });
                    preparedWalls[id].value().Write(path);
                    return;
                }
                auto writer = std::make_shared<Serializer::SerializerH5>(mpi);
                writer->SetChunkAndCompression(compression.chunkSize, {settings.hdfDeflateLevel, settings.hdfBitshuffleLZ4,
                                                                       compression.filter, settings.hdfCompressionLevel});
                const auto path = bases[id] + std::string(archiveSuffix);
                context->LocalStage([&]
                                    {
                    if (!mpi.rank && std::filesystem::path(path).has_parent_path())
                        std::filesystem::create_directories(std::filesystem::path(path).parent_path()); });
                writer->OpenFile(path, false);
                std::visit([&](const auto &image) {
                    image.WriteTreeArchive(context, writer, "cartesian_tree");
                    image.WriteArchive(context, writer, "cartesian_solid");
                }, snapshots[id].value());
                writer->CloseFile();
                if (!mpi.rank)
                    log() << "Cartesian mesh " << domain.placement.name << ": " << path << std::endl;
                return;
            }
            auto writer = Geom::DefaultPartitionedMeshWriter();
            writer.hdfChunkSize = compression.chunkSize;
            writer.hdfDeflateLevel = settings.hdfDeflateLevel;
            writer.hdfBitshuffleLZ4 = settings.hdfBitshuffleLZ4;
            writer.hdfCompression = compression.filter;
            writer.hdfCompressionLevel = settings.hdfCompressionLevel;
            const auto path = std::get<0>(writer.ModifyFilePath(bases[id], mpi, "part_%d", false));
            auto file = writer.BuildSerializer(mpi);
            file->OpenFile(path, false);
            Geom::WriteNativeMeshArchive(primary[id].value(), mpi, file, "meshPart");
            file->CloseFile();
            if (mpi.rank == 0)
                log() << "Partitioned mesh " << domain.placement.name << ": " << bases[id] << archiveSuffix << std::endl; }, "another group failed to write its partition archive");
    }
}
