#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianReconstructionAMGFixture.hpp"
#include <cuda_runtime.h>

namespace CartesianSolidNumericsTest
{
    R::Device TestDevice() { return R::Device::CUDA(0); }
}
int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int devices = 0;
    if (mpi.size != 1 || !DNDS::Algebra::AmgXPreconditioner::Available() ||
        cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1 || cudaSetDevice(0) != cudaSuccess)
    {
        DNDS::MPI::Finalize();
        return 2;
    }
    const int result = doctest::Context(argc, argv).run();
    DNDS::MPI::Finalize();
    return result;
}
