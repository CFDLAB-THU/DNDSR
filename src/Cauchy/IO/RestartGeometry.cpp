#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "Geom/Cartesian/CartesianArchiveBatch.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "DNDS/Runtime/Communication/CommunicationPolicies.hpp"
#include "DNDS/Core/OMP.hpp"
#include "CheckpointMetadata.hpp"
#include "Cauchy/Geometry/OversetResume.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <filesystem>

namespace DNDS::Cauchy
{
    namespace
    {
        OversetResume::Shard ReadOversetShard(const std::string &path, const MPIInfo &mpi, bool age)
        {
            auto input = std::make_shared<Serializer::SerializerH5>(mpi);
            input->OpenFile(path, true);
            const auto entries = input->ListCurrentPath();
            DNDS_check_throw_info(entries.count("cell_ids") && entries.count("overset_activity"),
                                  "checkpoint lacks committed overset state");
            DNDS_check_throw_info(bool(entries.count("overset_leaf_ids")) == bool(entries.count("overset_leaf_activity")),
                                  "incomplete overset leaf history");
            const char *idName = entries.count("overset_leaf_ids") ? "overset_leaf_ids" : "cell_ids";
            const char *activityName = entries.count("overset_leaf_activity") ? "overset_leaf_activity" : "overset_activity";
            const auto total = CheckpointMetadata::StoredRows(input, idName);
            const auto range = EvenSplitRange(mpi.rank, mpi.size, total);
            const Serializer::ArrayGlobalOffset shard{range.second - range.first, range.first};
            auto ids = Runtime::ReadArray<index, Runtime::FixedRows<1>>(input, idName, mpi, shard);
            auto active = Runtime::ReadArray<index>(input, activityName, mpi, shard);
            input->CloseFile();
            Runtime::Array<index> flags(Runtime::RowLayout::Dense(ids.RowCount(), 2));
            MPI::LocalStage(mpi, [&]
                            {
                DNDS_check_throw_info(ids.RowCount()==active.RowCount(),"overset checkpoint row count mismatch");
                const auto read=active.Read();
                auto write=flags.Write();
                for (index i=0;i<ids.RowCount();++i)
                {
                    const auto width=active.RowSize(i);
                    DNDS_check_throw_info(width>=1+int(age) && (width%2)==int(!age),"invalid activity record");
                    const auto value=age ? read.View()(i,width-1) : 0;
                    DNDS_check_throw_info(value>=0 && value<=UINT32_MAX,"invalid background lifetime");
                    write.View()(i,0)=read.View()(i,0);
                    write.View()(i,1)=value;
                } });
            return {std::move(ids), std::move(flags)};
        }
    }

    Simulation::GeometryFactory Simulation::RestartGeometryFactory(
        const SimulationConfig &config, const std::string &path, MPI_Comm comm, GeometryFactory material)
    {
        if (path.empty() || std::none_of(config.Domains().begin(), config.Domains().end(),
                                         [](const auto &domain)
                                         { return domain.settings.mesh.kind == "cartesian"; }))
            return {};
        const auto control = std::make_shared<Runtime::CommunicationContext>(comm);
        Geom::Setup::AgreeControl(control, path);
        control->LocalStage([&]
                            { DNDS_check_throw_info(std::filesystem::is_regular_file(path), "checkpoint geometry source does not exist: " + path); });
        auto serializer = std::make_shared<Serializer::SerializerH5>(MPIInfo(comm));
        serializer->OpenFile(path, true);
        const auto entries = serializer->ListCurrentPath();
        std::vector<std::string> paths(config.Domains().size());
        if (entries.count("cauchy_format"))
        {
            control->LocalStage([&]
                                {
                DNDS_check_throw_info(paths.size() == 1, "single-domain checkpoint cannot supply multi-domain geometry");
                paths[0] = path; });
        }
        else
        {
            control->LocalStage([&]
                                { DNDS_check_throw_info(entries.count("cauchy_simulation_format") && entries.count("domains_json"),
                                                        "checkpoint lacks a domain geometry manifest"); });
            std::string encoded;
            serializer->ReadString("domains_json", encoded);
            control->LocalStage([&]
                                {
                const auto domains = Json::parse(encoded);
                DNDS_check_throw_info(domains.is_array() && domains.size() == paths.size(), "checkpoint geometry domain count differs");
                for (size_t domain = 0; domain < paths.size(); ++domain)
                {
                    DNDS_check_throw_info(domains.at(domain).at("name") == config.Domains()[domain].placement.name,
                                          "checkpoint geometry domain name/order differs");
                    paths[domain] = (std::filesystem::path(path).parent_path() /
                                     domains.at(domain).at("file").get<std::string>()).string();
                } });
        }
        CheckpointGeometry source;
        if (config.Domains().front().settings.immersedWall.enabled)
        {
            DNDS_check_throw_info(entries.count("accepted_time"), "immersed checkpoint lacks its accepted clock");
            serializer->ReadReal("accepted_time", source.time);
            DNDS_check_throw_info(std::isfinite(source.time) && source.time >= 0, "invalid immersed restart time");
        }
        if (entries.count("tree_overset_json"))
        {
            std::string encoded;
            serializer->ReadString("tree_overset_json", encoded);
            serializer->ReadReal("accepted_time", source.time);
            control->LocalStage([&]
                                {
                DNDS_check_throw_info(config.TreeOverset() && std::isfinite(source.time) && source.time>=0,
                                      "unexpected overset checkpoint or bad clock");
                source.resume=std::make_shared<OversetResume>();
                source.resume->header=Json::parse(encoded);
                source.resume->domains.resize(paths.size());
                DNDS_check_throw_info(source.resume->header.at("format")==1 && source.resume->header.at("time")==source.time,
                                      "unsupported overset history or inconsistent accepted time"); });
        }
        DNDS_check_throw_info(!config.TreeOverset() || !config.TreeOverset()->motionInterval || source.resume,
                              "moving restart requires the admitted overset interval");
        serializer->CloseFile();
        source.paths = std::move(paths);
        source.group = config.TreeOverset();
        source.material = std::move(material);
        return source;
    }

    namespace
    {
        using Archives = Geom::Cartesian::CartesianArchiveBatch;

        /// File-only provider. Preserve the writer cuts for rank-local IBM
        /// solves when possible. A stationary center mask cannot replace
        /// the configured whole-box wall certificates.
        Archives::Slot ReadTreeRows(const DomainSettings &settings, const std::string &path,
                                    const std::shared_ptr<Runtime::CommunicationContext> &context,
                                    bool requireTree)
        {
            if (settings.immersedWall.enabled && !settings.mesh.cartesian.archive.empty())
                return {};
            const MPIInfo mpi(context->Communicator());
            MPI::LocalStage(mpi, [&]
                            { DNDS_check_throw_info(std::filesystem::is_regular_file(path), "missing domain checkpoint geometry source"); });
            auto input = std::make_shared<Serializer::SerializerH5>(mpi);
            input->OpenFile(path, true);
            const auto sections = input->ListCurrentPath();
            const bool embedded = sections.count("cartesian_tree");
            MPI::LocalStage(mpi, [&]
                            {
                DNDS_check_throw_info(embedded == bool(sections.count("cartesian_solid")), "incomplete Cartesian checkpoint geometry");
                DNDS_check_throw_info(!requireTree || embedded, "an overset restart requires the committed Cartesian tree"); });
            Archives::Slot result;
            if (embedded)
            {
                auto partition = Serializer::ArrayGlobalOffset_EvenSplit;
                if (settings.immersedWall.enabled && !settings.mesh.repartition)
                {
                    const auto previous = input->GetCurrentPath();
                    input->GoToPath("cell_ids");
                    int ranks = 0;
                    input->ReadInt("writer_ranks", ranks);
                    input->GoToPath(previous);
                    if (ranks == mpi.size)
                        partition = Serializer::ArrayGlobalOffset_Unknown;
                }
                result = Archives::Read(settings.mesh.dimension, context, input, partition);
            }
            input->CloseFile();
            return result;
        }
    }

    std::vector<std::optional<PreparedDomainGeometry>> Simulation::CheckpointGeometry::Restore(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<DomainMeshInput>> &inputs) const
    {
        const MPIInfo mpi(control->Communicator());
        std::vector<index> files, custom;
        std::vector<std::optional<DomainMeshInput>> native, configured;
        std::vector<Archives::Slot> embedded;
        std::vector<std::optional<PreparedDomainGeometry>> sources;
        std::vector<Runtime::CommunicationPolicies::Setting> policies;
        std::array<int, 3> kinds{};
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(paths.size() == inputs.size(), "checkpoint geometry slot count mismatch");
            native.resize(inputs.size());
            configured.resize(inputs.size());
            embedded.resize(inputs.size());
            sources.resize(inputs.size());
            policies.resize(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i)
                if (const auto &in = inputs[i])
                {
                    const auto &settings = in->domain.settings;
                    const bool tree = settings.mesh.kind == "cartesian";
                    policies[i] = {in->context, settings.implicit.collectiveChecks, MPI_COMM_NULL,
                                   tree ? "tree" : material ? "factory" : "native"};
                    if (tree || resume)
                        files.push_back(index(i));
                    if (tree) continue;
                    if (material)
                    {
                        DNDS_check_throw_info(settings.mesh.scale == 1 && settings.mesh.rotationZDegrees == 0,
                                              "a custom material restart factory needs identity preprocessing");
                        custom.push_back(index(i));
                    }
                    else
                    {
                        native[i].emplace(*in);
                        kinds[0] = 1;
                    }
                } });
        const auto contexts = Runtime::CommunicationPolicies::Prepare(mpi, policies);
        OMP::set_full_parallel_OMP();
        Geom::Setup::PrepareGroups(mpi, files, [&](index id)
                                   {
            const auto &in = *inputs[id];
            const auto &domain = in.domain;
            const auto &name = domain.placement.name;
            const auto &ctx = contexts[id];
            const MPIInfo member(ctx->Communicator());
            const bool background = resume && name == group->background;
            const double start = MPI_Wtime();
            if (background || (resume && std::any_of(group->foreground.begin(), group->foreground.end(),
                                                       [&](const auto &fg) { return fg.domain == name; })))
            {
                MPI::LocalStage(member, [&] {
                    DNDS_check_throw_info(std::filesystem::is_regular_file(paths[id]), "missing overset checkpoint shard");
                });
                resume->domains[id].emplace(ReadOversetShard(paths[id], member, background && group->backgroundMinActiveIntervals));
            }
            if (domain.settings.mesh.kind == "cartesian")
            {
                embedded[id] = ReadTreeRows(domain.settings, paths[id], ctx, background);
                if (embedded[id])
                    kinds[1] = 1;
                else
                {
                    configured[id].emplace(in);
                    kinds[2] = 1;
                }
            }
            in.timings.meshIngress = MPI_Wtime() - start; }, "another group rejected checkpoint geometry input");
        Geom::Setup::PrepareGroups(mpi, custom, [&](index id)
                                   {
            const auto &in = *inputs[id];
            const double start = MPI_Wtime();
            sources[id].emplace(material(id, in.domain, MPIInfo(in.context->Communicator())));
            in.timings.meshIngress += MPI_Wtime() - start; }, "another group rejected the material factory");
        MPI::AllreduceInPlace<MPI::Reduction::Max>(kinds, mpi.comm);
        if (kinds[0])
        {
            auto meshes = ReadDomainMeshes(control, native);
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < native.size(); ++i)
                    if (native[i]) sources[i].emplace(std::move(meshes[i])); });
        }
        if (kinds[1])
        {
            const auto start = MPI_Wtime();
            auto restored = Archives::Restore(control, std::move(embedded));
            const auto elapsed = MPI_Wtime() - start;
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < inputs.size(); ++i)
                    if (restored.spaces[i])
                        std::visit([&](auto &space) {
                            constexpr int dim = std::is_same_v<std::decay_t<decltype(space)>, Geom::Cartesian::CartesianCellSpace<2>> ? 2 : 3;
                            auto &mask = std::get<Geom::Cartesian::CartesianSolidMask<dim>>(*restored.masks[i]);
                            sources[i].emplace(std::move(space), std::move(mask));
                            inputs[i]->timings.meshPreparation = elapsed;
                        }, *restored.spaces[i]); });
        }
        if (kinds[2])
        {
            auto fresh = ReadCartesianDomains(control, configured);
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < configured.size(); ++i)
                    if (configured[i]) sources[i].emplace(std::move(*fresh[i])); });
        }
        return sources;
    }

    PreparedDomainGeometry Simulation::CheckpointGeometry::operator()(index id, const DomainConfig &domain, const MPIInfo &mpi) const
    {
        const auto context = Runtime::CommunicationContext::Duplicate(mpi.comm);
        std::vector<std::optional<DomainMeshInput>> inputs;
        DomainSetupTimings timings;
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(id >= 0 && size_t(id) < paths.size(), "bad checkpoint geometry slot");
            inputs.resize(paths.size());
            inputs[id].emplace(DomainMeshInput{domain, context, timings, {}}); });
        auto sources = Restore(context, inputs);
        return std::move(sources[id].value());
    }
}
