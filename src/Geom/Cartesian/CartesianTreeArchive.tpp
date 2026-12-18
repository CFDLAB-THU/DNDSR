#pragma once

#include "CartesianTreeArchiveData.hpp"

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    void CartesianTreeMesh<dim>::WriteArchive(Serializer::SerializerBaseSSP serializer,
        const std::string &name, const Runtime::Array<uint8_t> &holes, DyadicTree::BalanceMode balance) const
    {
        const auto &tree = Topology();
        const MPIInfo mpi(tree.Context()->Communicator());
        ArchiveProtocol::Arguments(mpi, serializer, name);
        std::string encoded;
        ArchiveProtocol::Local(mpi, [&]
        {
            DNDS_check_throw_info(int(balance) >= 1 && int(balance) <= 3, "invalid archived balance mode");
            DNDS_check_throw_info(holes.GetDevice() == Runtime::Device::Host() && holes.RowCount() == tree.OwnedCount() &&
                !holes.Layout().IsVariable() && holes.Layout().Width() == 1, "tree archive needs owned scalar holes");
            const auto read = holes.Read();
            for (index row = 0; row < holes.RowCount(); ++row)
                DNDS_check_throw_info(read.View()(row, 0) <= 1, "tree archive hole flags must be binary");
            encoded = TreeArchiveDetail::Metadata<dim>(tree.Topology().Height(), tree.Codec().Ordering(), balance,
                tree.Generation(), Root(), BoundaryZones(), Periodic().Mask(), mpi.size);
        });
        Runtime::Detail::IOAgree(encoded, mpi, false);
        DNDS_check_throw_info(Periodic().IsBalanced(tree, balance), "cannot archive a tree violating its declared balance");
        TreeArchiveDetail::WriteCaptured(mpi, serializer, name, encoded, tree.OwnedKeys(), holes);
    }

    template <int dim>
    CartesianTreeMesh<dim> CartesianTreeMesh<dim>::ReadArchive(std::shared_ptr<Runtime::CommunicationContext> context,
        Serializer::SerializerBaseSSP serializer, const std::string &name, Runtime::Array<uint8_t> &holes,
        Serializer::ArrayGlobalOffset partition, DyadicTree::BalanceMode *balance)
    {
        DNDS_check_throw_info(context, "tree archive read needs a communication context");
        const MPIInfo mpi(context->Communicator());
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
            }
        });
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
                    partition == Serializer::ArrayGlobalOffset_Unknown, "per-rank tree archive requires matching partitions");
        });
        auto keys = ArchiveProtocol::ReadRows<uint32_t>(mpi, serializer, "leaf_keys", partition, dim + 1);
        auto mask = ArchiveProtocol::ReadRows<uint8_t>(mpi, serializer, "holes", partition, 1);
        ArchiveProtocol::Local(mpi, [&]
        {
            DNDS_check_throw_info(mask.RowCount() == keys.RowCount(), "tree archive mask row count differs");
            const auto read = mask.Read();
            for (index row = 0; row < mask.RowCount(); ++row)
                DNDS_check_throw_info(read.View()(row, 0) <= 1, "tree archive hole flags must be binary");
        });
        auto tree = Tree::FromOwnedArray(context, height, order, std::move(keys), generation);
        DNDS_check_throw_info(periodic.IsBalanced(tree, mode), "archived tree violates declared balance");
        auto mesh = Build(std::move(tree), root, nullptr, zones, periodic);
        holes = std::move(mask);
        if (balance) *balance = mode;
        return mesh;
    }
}
