#include "CartesianTreeMesh.hpp"
#include "CartesianTreeArchive.tpp"
#include "CartesianTreeOutput.tpp"

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    TreeArchiveDetail::Rows<dim> TreeArchiveDetail::ReadRows(
        const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer,
        const std::string &name, Serializer::ArrayGlobalOffset partition)
    {
        ArchiveProtocol::Arguments(mpi, serializer, name);
        Runtime::Detail::SerializerPath path(serializer);
        std::string encoded;
        ArchiveProtocol::IO(mpi, serializer, [&]
                            {
            serializer->GoToPath(name);
            serializer->ReadString("metadata_json", encoded);
            if (serializer->IsPerRank())
            {
                int rank = -1;
                serializer->ReadInt("writer_rank", rank);
                DNDS_check_throw_info(rank == mpi.rank, "tree archive rank file differs");
            } });
        Runtime::Detail::IOAgree(encoded, mpi, false);
        unsigned height = 0;
        uint64_t generation = 0;
        DyadicTree::SfcOrdering order{};
        DyadicTree::BalanceMode mode{};
        CartesianRoot<dim> root;
        PeriodicAxes<dim> periodic;
        std::array<int32_t, 2 * dim> zones{};
        ArchiveProtocol::Local(mpi, [&]
                               {
            const auto m = nlohmann::json::parse(encoded);
            DNDS_check_throw_info(m.at("schema") == "DNDS.CartesianTreeMesh" && (m.at("version") == 1 || m.at("version") == 2) &&
                m.at("dimension") == dim && m.at("key_layout") == "uint32 anchors[dimension],level" &&
                m.at("hole_convention") == "0=active,1=hole", "unsupported Cartesian tree archive schema");
            const unsigned mask = m.at("version") == 1 ? 0u : unsigned(ArchiveProtocol::Integer(m.at("periodic_mask"), (1u << dim) - 1));
            for (int axis = 0; axis < dim; ++axis) periodic.enabled[axis] = bool(mask & (1u << axis));
            height = unsigned(ArchiveProtocol::Integer(m.at("height"), DyadicTree::DyadicTopology<dim>::MaxHeight));
            generation = ArchiveProtocol::Integer(m.at("generation"), UINT64_MAX);
            order = DyadicTree::SfcOrdering(ArchiveProtocol::Integer(m.at("ordering"), 1));
            const auto value = ArchiveProtocol::Integer(m.at("balance"), 3);
            DNDS_check_throw_info(value >= 1, "invalid Cartesian balance mode");
            mode = DyadicTree::BalanceMode(value);
            root.origin = m.at("origin").template get<Point<dim>>();
            root.axes = m.at("axes").template get<std::array<Point<dim>, dim>>();
            root.side = m.at("side").template get<double>();
            root.Validate();
            DNDS_check_throw_info(m.at("boundary_zones").is_array() && m.at("boundary_zones").size() == 2 * dim,
                                  "invalid Cartesian boundary-zone array");
            for (size_t i = 0; i < zones.size(); ++i)
                zones[i] = int32_t(ArchiveProtocol::Integer(m.at("boundary_zones")[i], INT32_MAX));
            if (serializer->IsPerRank())
                DNDS_check_throw_info(ArchiveProtocol::Integer(m.at("writer_ranks"), INT_MAX) == uint64_t(mpi.size) &&
                    partition == Serializer::ArrayGlobalOffset_Unknown, "per-rank tree archive requires matching partitions"); });
        auto keys = ArchiveProtocol::ReadRows<uint32_t>(mpi, serializer, "leaf_keys", partition, dim + 1);
        auto mask = ArchiveProtocol::ReadRows<uint8_t>(mpi, serializer, "holes", partition, 1);
        ArchiveProtocol::Local(mpi, [&]
                               {
            DNDS_check_throw_info(mask.RowCount() == keys.RowCount(), "tree archive mask row count differs");
            const auto read = mask.Read();
            for (index row = 0; row < mask.RowCount(); ++row)
                DNDS_check_throw_info(read.View()(row, 0) <= 1, "tree archive hole flags must be binary"); });
        return {height, generation, order, mode, root, periodic, zones, std::move(keys), std::move(mask)};
    }

    template TreeArchiveDetail::Rows<2> TreeArchiveDetail::ReadRows(const MPIInfo &, Serializer::SerializerBaseSSP, const std::string &, Serializer::ArrayGlobalOffset);
    template TreeArchiveDetail::Rows<3> TreeArchiveDetail::ReadRows(const MPIInfo &, Serializer::SerializerBaseSSP, const std::string &, Serializer::ArrayGlobalOffset);
    template void CartesianTreeMesh<2>::WriteArchive(Serializer::SerializerBaseSSP, const std::string &,
                                                     const Runtime::Array<uint8_t> &, DyadicTree::BalanceMode) const;
    template CartesianTreeMesh<2> CartesianTreeMesh<2>::ReadArchive(std::shared_ptr<Runtime::CommunicationContext>,
                                                                    Serializer::SerializerBaseSSP, const std::string &,
                                                                    Runtime::Array<uint8_t> &, Serializer::ArrayGlobalOffset,
                                                                    DyadicTree::BalanceMode *);
    template void CartesianTreeMesh<2>::WriteVTKHDF(std::string, std::string, double, const VTKHDFArrayList &,
                                                    const Runtime::Array<uint8_t> &, bool, const VTKHDFSettings &,
                                                    std::shared_ptr<Runtime::CommunicationContext>) const;
    template void CartesianTreeMesh<3>::WriteArchive(Serializer::SerializerBaseSSP, const std::string &,
                                                     const Runtime::Array<uint8_t> &, DyadicTree::BalanceMode) const;
    template CartesianTreeMesh<3> CartesianTreeMesh<3>::ReadArchive(std::shared_ptr<Runtime::CommunicationContext>,
                                                                    Serializer::SerializerBaseSSP, const std::string &,
                                                                    Runtime::Array<uint8_t> &, Serializer::ArrayGlobalOffset,
                                                                    DyadicTree::BalanceMode *);
    template void CartesianTreeMesh<3>::WriteVTKHDF(std::string, std::string, double, const VTKHDFArrayList &,
                                                    const Runtime::Array<uint8_t> &, bool, const VTKHDFSettings &,
                                                    std::shared_ptr<Runtime::CommunicationContext>) const;
}
