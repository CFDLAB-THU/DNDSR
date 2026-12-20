#pragma once

#include "Geom/IO/VTKHDFTypes.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <array>

namespace DNDS::Geom
{
    /// One byte-aligned slab of a single VTK tree in breadth-first, x-fast order.
    struct HyperTreeGridSlab
    {
        std::array<int, 3> dimensions{2, 2, 1};
        std::array<std::array<double, 2>, 3> coordinates{};
        std::vector<index> levelCounts;
        index total{}, offset{};
        std::vector<uint8_t> descriptors, mask, holes;
        std::vector<int32_t> owners;
        VTKHDFArrayList fields;
    };

    void WriteHyperTreeGridSlab(const HyperTreeGridSlab &slab, const MPIInfo &mpi,
                                std::string filename, const std::string &series, double time,
                                bool includeHoles, const VTKHDFSettings &settings);
}
