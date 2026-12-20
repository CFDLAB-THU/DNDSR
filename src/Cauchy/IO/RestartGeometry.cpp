#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "DomainGeometryArchive.hpp"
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
            const auto total = CheckpointMetadata::StoredRows(input, "cell_ids");
            const auto range = EvenSplitRange(mpi.rank, mpi.size, total);
            const Serializer::ArrayGlobalOffset shard{range.second - range.first, range.first};
            auto ids = Runtime::ReadArray<index, Runtime::FixedRows<1>>(input, "cell_ids", mpi, shard);
            auto active = Runtime::ReadArray<index>(input, "overset_activity", mpi, shard);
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
        source.read = [paths = std::move(paths), resume = source.resume, group = config.TreeOverset(), material = std::move(material)](index id, const DomainConfig &domain, const MPIInfo &mpi)
        {
            const auto context = std::make_shared<Runtime::CommunicationContext>(mpi.comm);
            if (resume)
            {
                const auto &name = domain.placement.name;
                const bool bg = name == group->background;
                if (bg || std::any_of(group->foreground.begin(), group->foreground.end(), [&](const auto &fg)
                                      { return fg.domain == name; }))
                {
                    context->LocalStage([&]
                                        { DNDS_check_throw_info(std::filesystem::is_regular_file(paths.at(id)),
                                                                "missing overset checkpoint shard"); });
                    resume->domains[id].emplace(ReadOversetShard(paths[id], mpi, bg && group->backgroundMinActiveIntervals));
                }
            }
            if (domain.settings.mesh.kind == "cartesian")
            {
                context->LocalStage([&]
                                    { DNDS_check_throw_info(id >= 0 && size_t(id) < paths.size() &&
                                                                std::filesystem::is_regular_file(paths[size_t(id)]),
                                                            "missing domain checkpoint geometry source"); });
                auto input = std::make_shared<Serializer::SerializerH5>(mpi);
                input->OpenFile(paths[size_t(id)], true);
                const auto sections = input->ListCurrentPath();
                context->LocalStage([&]
                                    { DNDS_check_throw_info(bool(sections.count("cartesian_tree")) == bool(sections.count("cartesian_solid")),
                                                            "incomplete Cartesian checkpoint geometry"); });
                context->LocalStage([&]
                                    { DNDS_check_throw_info(!resume || domain.placement.name != group->background || sections.count("cartesian_tree"),
                                                            "an overset restart requires the committed Cartesian tree"); });
                if (sections.count("cartesian_tree"))
                {
                    auto partition = Serializer::ArrayGlobalOffset_EvenSplit;
                    if (domain.settings.immersedWall.enabled && !domain.settings.mesh.repartition)
                    {
                        // Rank-local ILU depends on the exact tree cuts. Even a
                        // uniform split can round a cut differently on restart.
                        const auto previous = input->GetCurrentPath();
                        input->GoToPath("cell_ids");
                        int ranks = 0;
                        input->ReadInt("writer_ranks", ranks);
                        input->GoToPath(previous);
                        if (ranks == mpi.size)
                            partition = Serializer::ArrayGlobalOffset_Unknown;
                    }
                    auto geometry = DomainGeometryArchive::ReadCartesian(domain.settings.mesh.dimension,
                                                                         context->WithPreflight(domain.settings.implicit.collectiveChecks), input, partition);
                    input->CloseFile();
                    return geometry;
                }
                input->CloseFile();
            }
            else if (material)
            {
                DNDS_check_throw_info(domain.settings.mesh.scale == 1 && domain.settings.mesh.rotationZDegrees == 0,
                                      "a custom material restart factory needs identity preprocessing");
                return material(id, domain, mpi);
            }
            DomainSetupTimings timings;
            return ReadDomainGeometry(domain, mpi, context, timings, {});
        };
        return source;
    }
}
