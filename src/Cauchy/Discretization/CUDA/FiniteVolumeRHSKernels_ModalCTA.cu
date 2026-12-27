#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Polynomial_Impl.cuh"

namespace DNDS::Cauchy::CUDA::Detail
{
    template <int Modes>
    void LaunchModalCTA128(const RHSFaceLaunch &launch)
    {
        static_assert(Modes == 9 || Modes == 19);
        DNDS_check_throw_info(launch.controls.blockSize == 128 && launch.controls.mapping == RHSFaceMapping::CTASegments,
                              "CUDA modal CTA route requires a 128-thread segmented launch");
        LaunchRHSShape<5, Modes, 3, 128>(launch);
    }
    template void LaunchModalCTA128<9>(const RHSFaceLaunch &);
    template void LaunchModalCTA128<19>(const RHSFaceLaunch &);
}
