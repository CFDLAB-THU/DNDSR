#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include <cuda_runtime.h>

namespace CartesianLinearTest
{
    int deviceOrdinal = 0;
    DNDS::Runtime::Device TestDevice() { return DNDS::Runtime::Device::CUDA(deviceOrdinal); }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int devices = 0;
    int available = cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
    CartesianLinearTest::deviceOrdinal = devices == 1 ? 0 : mpi.rank;
    available = available && CartesianLinearTest::deviceOrdinal < devices;
    MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!available)
    {
        DNDS::MPI::Finalize();
        return 2;
    }
    if (cudaSetDevice(CartesianLinearTest::deviceOrdinal) != cudaSuccess)
    {
        DNDS::MPI::Finalize();
        return 3;
    }
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
