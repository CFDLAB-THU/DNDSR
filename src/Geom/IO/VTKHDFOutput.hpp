#pragma once

#include "NativeMeshOutput.hpp"
#include "VTKHDFTypes.hpp"
#include <functional>

namespace DNDS::Geom
{
    /// Common collective VTKHDF writer for owned output buffers. The caller
    /// keeps source fields and coordinates read-stable throughout the call.
    /// File order may be fixed independently of the compute partition.
    void WriteVTKHDF(const NativeMeshOutput &mesh, const MPIInfo &mpi, int master,
                     std::string filename, std::string series, double time, const VTKHDFSettings &settings,
                     const VTKHDFExtraFields &extra = {},
                     int cellScalars = 0, int cellVectors = 0, int pointScalars = 0, int pointVectors = 0,
                     const std::function<std::string(int)> &cellNames = {},
                     const std::function<real(int, index)> &cellData = {},
                     const std::function<std::string(int)> &cellVectorNames = {},
                     const std::function<real(int, index, rowsize)> &cellVectorData = {},
                     const std::function<std::string(int)> &pointNames = {},
                     const std::function<real(int, index)> &pointData = {},
                     const std::function<std::string(int)> &pointVectorNames = {},
                     const std::function<real(int, index, rowsize)> &pointVectorData = {});
}
