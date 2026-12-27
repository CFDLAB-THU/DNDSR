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
        auto rows = TreeArchiveDetail::ReadRows<dim>(mpi, serializer, name, partition);
        auto tree = Tree::FromOwnedArray(context, rows.height, rows.order, std::move(rows.keys), rows.generation);
        DNDS_check_throw_info(rows.periodic.IsBalanced(tree, rows.mode), "archived tree violates declared balance");
        auto mesh = Build(std::move(tree), rows.root, nullptr, rows.zones, rows.periodic);
        holes = std::move(rows.holes);
        if (balance) *balance = rows.mode;
        return mesh;
    }
}
