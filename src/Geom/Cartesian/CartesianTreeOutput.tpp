#pragma once

#include "Geom/IO/ArchiveProtocol.hpp"
#include "Geom/IO/VTKHDFOutput.hpp"

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    void CartesianTreeMesh<dim>::WriteVTKHDF(std::string filename, std::string series, double time,
        const VTKHDFArrayList &cellArrays, const Runtime::Array<uint8_t> &holes,
        bool includeHoles, const VTKHDFSettings &settings,
        std::shared_ptr<Runtime::CommunicationContext> outputContext) const
    {
        const auto &tree = Topology();
        const auto context = outputContext ? std::move(outputContext) : tree.Context();
        const MPIInfo mpi(context->Communicator());
        context->LocalStage([&]
        {
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(MPI_Comm_compare(mpi.comm, tree.Context()->Communicator(), &relation) == MPI_SUCCESS &&
                (relation == MPI_IDENT || relation == MPI_CONGRUENT), "Cartesian output communicator must retain the mesh rank order");
        });
        constexpr index corners = 1 << dim;
        NativeMeshOutput output;
        const index cells = tree.OwnedCount(), points = CheckedSize::Multiply(cells, corners);
        const auto offsets = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{uint64_t(cells)});
        // Only O(P) counts are replicated, never keys or explicit coordinates.
        index global = 0, offset = 0;
        ArchiveProtocol::Local(mpi, [&]
        {
            for (int rank = 0; rank < mpi.size; ++rank)
            {
                if (rank < mpi.rank) offset = CheckedSize::Add(offset, index(offsets[size_t(rank)][0]));
                global = CheckedSize::Add(global, index(offsets[size_t(rank)][0]));
            }
        });
        output.cellOffset = offset;
        output.nodeOffset = CheckedSize::Multiply(offset, corners);
        output.globalCells = global;
        output.globalNodes = output.globalConnectivity = CheckedSize::Multiply(global, corners);
        std::vector<uint8_t> flags, hidden;
        ArchiveProtocol::Local(mpi, [&]
        {
            DNDS_check_throw_info(holes.GetDevice() == Runtime::Device::Host() && holes.RowCount() == cells &&
                !holes.Layout().IsVariable() && holes.Layout().Width() == 1, "Cartesian output needs owned scalar holes");
            const auto read = holes.Read();
            flags.resize(size_t(cells));
            hidden.resize(size_t(cells));
            output.coordinates = Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(points), 3));
            output.pointSourceRows.resize(size_t(points));
            output.connectivity.resize(size_t(points));
            output.offsets.resize(size_t(cells + 1));
            output.types.assign(size_t(cells), dim == 2 ? 9 : 12);
            auto coordinates = output.coordinates.Write();
            const auto coordinateRows = coordinates.View<Runtime::FixedRows<3, 3>>();
            constexpr unsigned permutation[]{0, 1, 3, 2, 4, 5, 7, 6};
            Eigen::Matrix<real, dim, dim> axes;
            for (int row = 0; row < dim; ++row)
                for (int axis = 0; axis < dim; ++axis)
                    axes(row, axis) = Root().axes[row][axis];
            // Reverse one logical direction to preserve VTK orientation under a reflection.
            const unsigned flip = axes.determinant() < 0 ? 1u : 0u;
            const auto scale = std::ldexp(1., -int(tree.Topology().Height()));
            for (index row = 0; row < cells; ++row)
            {
                flags[size_t(row)] = read.View()(row, 0);
                DNDS_check_throw_info(flags[size_t(row)] <= 1, "Cartesian output holes must be binary");
                hidden[size_t(row)] = flags[size_t(row)] ? 32 : 0; // vtkDataSetAttributes::HIDDENCELL
                const auto key = tree.OwnedNode(row);
                const auto side = tree.Topology().Side(key);
                for (index corner = 0; corner < corners; ++corner)
                {
                    Point<dim> normalized{};
                    for (int axis = 0; axis < dim; ++axis)
                        normalized[axis] = (key.anchor[axis] + (((permutation[corner] ^ flip) >> axis) & 1u) * double(side)) * scale;
                    const auto world = Root().World(normalized);
                    const auto point = row * corners + corner;
                    for (int axis = 0; axis < 3; ++axis) coordinateRows(point, axis) = axis < dim ? world[axis] : 0;
                    output.pointSourceRows[size_t(point)] = point;
                    output.connectivity[size_t(point)] = output.nodeOffset + point;
                }
                output.offsets[size_t(row)] = output.nodeOffset + row * corners;
            }
            output.offsets.back() = output.nodeOffset + points;
        });
        Runtime::Detail::IOAgree(includeHoles ? "include" : "hide", mpi, false);
        VTKHDFExtraFields extra;
        extra.cellArrays = cellArrays;
        extra.cellBytes.emplace_back("Hole", SpanView<const uint8_t>(flags.data(), flags.size()));
        if (!includeHoles) extra.cellBytes.emplace_back("vtkGhostType", SpanView<const uint8_t>(hidden.data(), hidden.size()));
        Geom::WriteVTKHDF(output, mpi, 0, std::move(filename), std::move(series), time, settings, extra);
    }
}
