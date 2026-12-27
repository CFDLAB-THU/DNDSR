#include "Geom/IO/BoundaryCGNS.hpp"
#include "Geom/IO/BoundaryIngress.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Boundary/BoundaryGeometryData.hpp"
#include "Geom/IO/NativeMeshArchive.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace DNDS::Geom
{
    void Detail::CheckWallLabels(const NativeOwnedMeshData &owned, const Runtime::Array<index> &labels)
    {
        const auto &ids = owned.ids.at(EntityKind::Cell);
        DNDS_check_throw_info(labels.RowCount() == ids.RowCount(), "wall label and cell partitions differ");
        const auto label = labels.Read();
        const auto id = ids.Read();
        for (index row = 0; row < labels.RowCount(); ++row)
            DNDS_check_throw_info(label.View().RowSize(row) == 6 && id.View().RowSize(row) == 1 &&
                                      label.View()(row, 0) == id.View()(row, 0),
                                  "wall label does not match persistent cell identity");
    }

    std::vector<std::optional<BoundaryArchiveImage>> BoundaryArchiveImage::Capture(
        const MPIInfo &control, const std::vector<std::optional<BoundaryGeometry>> &walls)
    {
        std::vector<std::optional<BoundaryArchiveImage>> images;
        std::vector<MPI::GroupDescription> descriptions;
        MPI::LocalStage(control, [&]
                        {
            images.resize(walls.size());
            descriptions.resize(walls.size());
            for (size_t i = 0; i < walls.size(); ++i)
                if (const auto &wall = walls[i])
                {
                    auto &image = images[i].emplace();
                    image.context = wall->DistributionContext();
                    DNDS_check_throw_info(image.context, "wall archive requires distributed geometry");
                    const MPIInfo mpi(image.context->Communicator());
                    auto &inventory = descriptions[i];
                    inventory.members = mpi.size;
                    inventory.leader = mpi.rank == 0;
                    image.owned = NativeMeshAssembler::CaptureLocal(*wall->Mesh().CurrentNativeState(), mpi, inventory.bytes,
                                                                  NativeMeshAssembler::CaptureScope::Primary);
                    image.labels = wall->CellLabels();
                    Detail::CheckWallLabels(image.owned, image.labels);
                    image.metadata = Detail::EncodeWallMetadata(*wall);
                    inventory.bytes += image.metadata;
                } });
        MPI::AgreeGroupDescriptions(control, descriptions);
        return images;
    }

    void WriteBoundaryArchive(const BoundaryGeometry &wall, const std::string &path)
    {
        const auto context = wall.DistributionContext();
        DNDS_check_throw_info(context, "wall archive requires distributed geometry");
        const auto images = BoundaryArchiveImage::Capture(MPIInfo(context->Communicator()), {wall});
        images.front()->Write(path);
    }

    void BoundaryArchiveImage::Write(const std::string &path) const
    {
        const MPIInfo mpi(context->Communicator());
        Runtime::Detail::IOAgree(path, mpi, false);
        auto serializer = std::make_shared<Serializer::SerializerH5>(mpi);
        serializer->OpenFile(path, false);
        WriteNativeMeshArchive(owned, mpi, serializer, "meshPart");
        serializer->CreatePath("wall");
        serializer->GoToPath("wall");
        serializer->WriteString("metadata_json", metadata);
        serializer->WriteString("mesh_namespace", owned.identity.meshNamespace);
        serializer->WriteIndex("writer_ranks", mpi.size);
        Runtime::WriteArray(labels, serializer, "cell_labels", mpi);
        serializer->CloseFile();
    }

    Detail::WallArchiveInput Detail::ReadWallArchiveRows(MPIInfo mpi, const std::string &path, const BoundaryCGNSOptions &options,
                                                         const std::shared_ptr<Runtime::CommunicationContext> &control)
    {
        auto serializer = std::make_shared<Serializer::SerializerH5>(mpi);
        control->LocalStage([&]
                            {
            std::ifstream probe(path,std::ios::binary);
            DNDS_check_throw_info(probe.good(),"wall archive is not readable"); });
        serializer->OpenFile(path, true);
        const auto groups = serializer->ListCurrentPath();
        control->Preflight(groups.count("meshPart") && groups.count("wall"), "expected a bare-wall archive with meshPart and wall");
        serializer->GoToPath("wall");
        const auto fields = serializer->ListCurrentPath();
        control->Preflight(fields.count("metadata_json") && fields.count("mesh_namespace") &&
                               fields.count("writer_ranks") && fields.count("cell_labels"),
                           "missing required wall archive field");
        std::string metadata, meshNamespace;
        index writerRanks = 0;
        serializer->ReadString("metadata_json", metadata);
        serializer->ReadString("mesh_namespace", meshNamespace);
        serializer->ReadIndex("writer_ranks", writerRanks);
        auto data = std::make_shared<Detail::BoundaryGeometryData>();
        control->LocalStage([&]
                            {
            DNDS_check_throw_info(writerRanks > 0, "invalid wall archive writer count");
            Detail::DecodeWallMetadata(metadata, *data, options);
            data->distribution = control; });
        const bool recut = options.repartition || writerRanks != mpi.size;
        const auto partition = recut ? Serializer::ArrayGlobalOffset_EvenSplit : Serializer::ArrayGlobalOffset_Unknown;
        data->cellLabels = Runtime::ReadArray<index>(serializer, "cell_labels", mpi, partition);
        serializer->GoToPath("/");
        auto rows = ReadNativeArchiveRows(mpi, serializer, "meshPart", partition);
        serializer->CloseFile();
        return {std::move(data), std::move(rows), std::move(meshNamespace), recut};
    }

}
