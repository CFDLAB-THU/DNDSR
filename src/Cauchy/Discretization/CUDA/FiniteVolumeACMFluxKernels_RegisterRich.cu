#include "Cauchy/Discretization/CUDA/FiniteVolumeACMFluxKernels_Impl.cuh"

namespace DNDS::Cauchy::CUDA::Detail
{
    namespace
    {
        // A distinct field type prevents CUDA device-link coalescing with the
        // lower-register catalog specialization. No extra members or storage.
        struct RegisterRichSSTP2Fields : ACMPolynomialFields<6, 9, 3>
        {
        };
    }

    void LaunchACMSSTP2RegisterRich(const RHSFaceLaunch &launch)
    {
        DNDS_check_throw_info(launch.controls.blockSize == 128,
                              "register-rich ACM face route requires 128 threads");
        LaunchACMRHSShape<6, 9, 3, RHSFaceMapping::CTASegments, RegisterRichSSTP2Fields>(launch);
    }
}
