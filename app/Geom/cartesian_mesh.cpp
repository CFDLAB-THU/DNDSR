#include <cstdlib>
#include "Geom/Cartesian/StaticMesh.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/IO/BoundaryCGNS.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>

namespace
{
    using namespace DNDS;
    namespace C = Geom::Cartesian;
    namespace Input = Geom::CartesianInput;
    using Json = nlohmann::ordered_json;

    // The config registry reads complete objects. Complete nested defaults
    // here for a mesh-only input, including each independent array entry.
    void Complete(Json &input, const Json &defaults)
    {
        DNDS_check_throw_info(input.is_object(), "expected Cartesian configuration object");
        if (!defaults.empty())
            for (const auto &[key, value] : input.items())
                DNDS_check_throw_info(defaults.contains(key), "unknown Cartesian setting " + key);
        for (const auto &[key, value] : defaults.items())
        {
            if (!input.contains(key))
                input[key] = value;
            else if (value.is_object())
                Complete(input.at(key), value);
            else if (value.is_array())
                DNDS_check_throw_info(input.at(key).is_array() && (value.empty() || input.at(key).size() == value.size()),
                                      "invalid Cartesian array " + key);
        }
    }

    Input::CartesianMeshSettings Read(const Json &mesh)
    {
        DNDS_check_throw_info(mesh.value("kind", "cartesian") == "cartesian", "expected Cartesian mesh input");
        auto data = mesh.at("cartesian");
        Complete(data, Input::CartesianMeshSettings{});
        for (auto &source : data.at("meshSizeSources"))
            Complete(source, Input::CartesianMeshSourceSettings{});
        for (auto &region : data.at("sizeRegions"))
            Complete(region, Input::CartesianSizeRegionSettings{});
        for (auto &solid : data.at("solids"))
            Complete(solid, Input::CartesianSolidRegionSettings{});
        for (auto &body : data.at("wall").at("bodies"))
        {
            Complete(body, Input::CartesianWallBodySettings{});
            for (auto &patch : body.at("patches"))
                Complete(patch, Input::CartesianWallSelectorSettings{});
        }
        return data.get<Input::CartesianMeshSettings>();
    }

    template <int dim>
    void Generate(const Input::CartesianMeshSettings &settings, const std::string &base,
                  const std::shared_ptr<Runtime::CommunicationContext> &context, bool visualize)
    {
        auto source = C::BuildStaticMesh<dim>(settings, context, {}, std::getenv("DNDS_CAUCHY_PROFILE_CARTESIAN_SETUP") != nullptr);
        const auto &mesh = source.space.Mesh();
        const auto &tree = mesh.Topology();
        MPIInfo mpi(context->Communicator());
        auto snapshot = C::CartesianSolidSnapshot<dim>::Capture(source.space, source.solid, C::StaticBalance(settings));
        auto writer = std::make_shared<Serializer::SerializerH5>(mpi);
        writer->OpenFile(base + ".dnds.h5", false);
        snapshot.WriteTreeArchive(context, writer, "cartesian_tree");
        snapshot.WriteArchive(context, writer, "cartesian_solid");
        writer->CloseFile();
        if (!visualize)
            return;
        Runtime::Array<uint8_t> holes;
        Runtime::Array<real> sizes, kinds;
        context->LocalStage([&]
                            {
            const auto records = source.solid.ReadRecords();
            const auto n = size_t(tree.OwnedCount());
            auto one = [](size_t) { return 1; };
            holes = Runtime::BuildArrayRows<uint8_t>(n, one, [&](size_t i, auto out)
                { out[0] = !records.View()(i, 0).IsActive(); }, 1);
            kinds = Runtime::BuildArrayRows<real>(n, one, [&](size_t i, auto out)
                { out[0] = real(records.View()(i, 0).kind); }, 1);
            sizes = Runtime::BuildArrayRows<real>(n, one, [&](size_t i, auto out)
                { out[0] = std::ldexp(mesh.Root().side, -int(tree.OwnedNode(i).level)); }, 1); });
        mesh.WriteVTKHDF(base, "", 0, {{"h", sizes}, {"kind", kinds}}, holes, true, {});
    }

    void Run(int argc, char **argv)
    {
        auto context = Runtime::CommunicationContext::Duplicate(MPI_COMM_WORLD);
        int dim = 0;
        Input::CartesianMeshSettings settings;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info((argc == 3 || (argc == 4 && (std::string(argv[3]) == "--vtkhdf" || std::string(argv[3]) == "--wall"))) && *argv[2],
                                  "usage: cartesian_mesh.exe mesh.json OUTPUT_BASE [--vtkhdf|--wall]");
            Json input;
            std::ifstream(argv[1]) >> input;
            const auto &mesh = input.contains("defaults") ? input.at("defaults").at("mesh") : input;
            dim = mesh.at("dimension").get<int>();
            DNDS_check_throw_info(dim == 2 || dim == 3, "expected dimension 2 or 3");
            settings = Read(mesh);
            const std::filesystem::path base(argv[2]);
            for (const auto &path : {base.string() + ".dnds.h5", base.string() + ".vtkhdf"})
                if (std::filesystem::exists(path))
                {
                    for(const auto &source:settings.meshSizeSources)
                        DNDS_check_throw_info(!std::filesystem::exists(source.file) || !std::filesystem::equivalent(path,source.file),
                                              "mesh output aliases a passive source");
                    DNDS_check_throw_info(!std::filesystem::equivalent(path, argv[1]) &&
                        (settings.wall.file.empty() || !std::filesystem::equivalent(path, settings.wall.file)) &&
                        (settings.archive.empty() || !std::filesystem::equivalent(path, settings.archive)),
                        "mesh output aliases an input file");
                }
            if (!MPIInfo(MPI_COMM_WORLD).rank && base.has_parent_path())
                std::filesystem::create_directories(base.parent_path()); });
        Geom::Setup::AgreeControl(context, Json::array({dim, argv[2], argc == 4 ? argv[3] : ""}).dump());
        if (argc == 4 && std::string(argv[3]) == "--wall")
        {
            context->Preflight(!settings.wall.file.empty(), "--wall requires a wall input");
            auto wall = C::ReadCartesianWallSource(dim, settings.wall, context);
            Geom::WriteBoundaryArchive(wall, std::string(argv[2]) + ".dnds.h5");
            return;
        }
        if (dim == 2)
            Generate<2>(settings, argv[2], context, argc == 4);
        else
            Generate<3>(settings, argv[2], context, argc == 4);
    }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int status = 0;
    try
    {
        Run(argc, argv);
    }
    catch (const std::exception &error)
    {
        if (!DNDS::MPIInfo(MPI_COMM_WORLD).rank)
            std::cerr << error.what() << std::endl;
        status = 1;
    }
    DNDS::MPI::Finalize();
    return status;
}
