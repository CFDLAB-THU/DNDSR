#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianVolumeCases.hpp"

namespace CartesianVolumeTest
{
    R::Device TestDevice() { return R::Device::CUDA(0); }
}
int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int devices = 0;
    int ready = cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0 && cudaSetDevice(0) == cudaSuccess;
    MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    int result = ready ? doctest::Context(argc, argv).run() : 1;
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
