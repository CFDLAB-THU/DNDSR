#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianSolidNumericsFixture.hpp"
#include <cuda_runtime.h>

namespace CartesianSolidNumericsTest
{
    int ordinal = 0;
    R::Device TestDevice() { return R::Device::CUDA(ordinal); }
}
int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int devices = 0;
    int available = cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
    CartesianSolidNumericsTest::ordinal = devices == 1 ? 0 : mpi.rank;
    available = available && CartesianSolidNumericsTest::ordinal < devices;
    MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!available || cudaSetDevice(CartesianSolidNumericsTest::ordinal) != cudaSuccess)
    {
        DNDS::MPI::Finalize();
        return 2;
    }
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
