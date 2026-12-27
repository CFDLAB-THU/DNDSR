// Optional PMPI interposer for single-process Compute Sanitizer diagnostics.
// Establish the application's CUDA context before MPI registers pinned memory.
// Keep CUDA-aware MPI enabled and forward the original thread-level request.
#include <cuda_runtime_api.h>
#include <mpi.h>

#include <cstdio>

namespace
{
    bool SelectSingleDevice()
    {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count != 1 || cudaSetDevice(0) != cudaSuccess)
        {
            std::fputs("CUDA diagnostic requires one usable visible device\n", stderr);
            return false;
        }
        std::fputs("CUDA diagnostic selected visible device 0 before MPI startup\n", stderr);
        return true;
    }
}

extern "C" int MPI_Init_thread(int *argc, char ***argv, int required, int *provided)
{
    return SelectSingleDevice() ? PMPI_Init_thread(argc, argv, required, provided) : MPI_ERR_OTHER;
}

extern "C" int MPI_Init(int *argc, char ***argv)
{
    return SelectSingleDevice() ? PMPI_Init(argc, argv) : MPI_ERR_OTHER;
}
