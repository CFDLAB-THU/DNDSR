#pragma once

#include "DNDS/MPI/MPI.hpp"
#include "DNDS/Serializer/HDF5Access.hpp"
#include "DNDS/Serializer/HDF5Compression.hpp"

namespace DNDS::Cauchy
{
    /// Check explicit and legacy settings without probing the writer environment.
    inline Serializer::HDF5Compression ConfiguredHDFCompression(int deflate, bool bitshuffleLZ4, std::string_view filter, int level)
    {
        return {deflate, bitshuffleLZ4, filter == "auto" ? "none" : filter, level};
    }

    struct HDFOutputSelection
    {
        index chunkSize;
        std::string_view filter;
    };

    /// Select the best encoder available to every rank of the actual writer.
    inline HDFOutputSelection SelectHDFOutput(MPI_Comm comm, index chunkSize, int deflate, bool bitshuffleLZ4, std::string_view filter)
    {
        if (filter != "auto")
            return {chunkSize, filter};
        if (deflate > 0 || bitshuffleLZ4)
            return {chunkSize, "none"};
        if (chunkSize == 0)
            return {0, "none"};
#ifdef H5_HAVE_PARALLEL_FILTERED_WRITES
        int available[2]{};
        {
            const Serializer::HDF5Access access(Serializer::HDF5Mutex());
            available[0] = Serializer::HDF5Compression::CanEncode(Serializer::HDF5Compression::zstdFilter);
            available[1] = Serializer::HDF5Compression::CanEncode(Serializer::HDF5Compression::bitshuffleFilter);
        }
        MPI::Allreduce(MPI_IN_PLACE, available, 2, MPI_INT, MPI_MIN, comm);
        if (available[0])
            return {chunkSize, "zstd"};
        if (available[1])
            return {chunkSize, "bitshuffleLZ4"};
#else
        (void)comm;
#endif
        return {0, "none"};
    }
}
