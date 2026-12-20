#include "CartesianTreeModalFixture.hpp"

namespace
{
    namespace M = CartesianTreeModalTest;

    template <int dim>
    void Profiles()
    {
        if (M::TestDevice() == M::R::Device::Host())
            return;
        M::Fixture<dim> fixture(true, M::Solid::Low);
        const M::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
        for (bool acm : {false, true})
        {
            M::Mode mode;
            mode.degree = 2;
            mode.sweeps = 0;
            mode.viscous = true;
            auto settings = M::Settings(fixture.geometry, acm, mode);
            settings.numerics.viscousGradient = "polynomial";
            auto sweepMode = mode;
            sweepMode.sweeps = 1;
            auto automatic = M::Settings(fixture.geometry, acm, sweepMode);
            automatic.numerics.viscousGradient = "polynomial";
            automatic.execution.reconstructionKernel = "auto";
            automatic.execution.fieldGrouping = "coupled";
            const auto hostSweep = M::Run(source, fixture.geometry, automatic, acm, sweepMode, 0, M::Seed::Analytic);
            M::Compare(M::Run(source, fixture.geometry, automatic, acm, sweepMode, 2, M::Seed::Analytic), hostSweep, true, 2e-8);
            const auto expected = M::Run(source, fixture.geometry, settings, acm, mode, 0, M::Seed::Analytic);
            for (const char *mapping : {"thread", "ctaSegments"})
                for (const char *reduction : {"serial", "segmented", "boundedTree", "warpTree"})
                {
                    if (acm && std::string(reduction) != "serial")
                        continue; // The unstructured ACM backend has the same contract.
                    INFO("dimension=", dim, ", acm=", acm, ", mapping=", mapping, ", reduction=", reduction);
                    auto profile = settings;
                    profile.execution.kernels.rhsMapping = mapping;
                    profile.execution.kernels.rhsReduction = reduction;
                    M::Compare(M::Run(source, fixture.geometry, profile, acm, mode, 2, M::Seed::Analytic), expected, true, 2e-8);
                }
            if (acm)
                continue;
            for (int variant = 0; variant < 2; ++variant)
            {
                auto profile = settings;
                profile.execution.kernels.rhsMapping = variant ? "ctaSegments" : "thread";
                profile.execution.kernels.rhsHoistFaceRows = !variant;
                profile.execution.kernels.rhsDoubleBuffer = variant;
                M::Compare(M::Run(source, fixture.geometry, profile, false, mode, 2, M::Seed::Analytic), expected, true, 2e-8);
            }
#ifdef DNDS_CAUCHY_CUDA_REDUCED_PRECISION
            // Exercise actual modal polynomial loads and nonlinear fluxes,
            // rather than merely admitting a selector on an empty/P0 kernel.
            for (const char *arithmetic : {"fp32"
#    ifdef DNDS_USE_CCCL_COMPUTE
                                           ,
                                           "f32f32"
#    endif
                 })
                for (int target = 0; target < 3; ++target)
                {
                    auto profile = settings;
                    profile.execution.kernels.rhsMapping = "thread";
                    profile.execution.kernels.rhsReduction = "serial";
                    if (target == 0)
                        profile.execution.kernels.polynomialArithmetic = arithmetic;
                    if (target == 1)
                        profile.execution.kernels.fluxArithmetic = arithmetic;
                    if (target == 2)
                    {
                        profile.execution.kernels.dissipationArithmetic = arithmetic;
                        profile.numerics.flux = "Roe_M1";
                    }
                    const auto oracle = M::Run(source, fixture.geometry, [&]
                                               {
                        auto full = profile;
                        full.execution.kernels.polynomialArithmetic = "fp64";
                        full.execution.kernels.fluxArithmetic = "fp64";
                        full.execution.kernels.dissipationArithmetic = "fp64";
                        return full; }(), false, mode, 0, M::Seed::Analytic);
                    M::Compare(M::Run(source, fixture.geometry, profile, false, mode, 2, M::Seed::Analytic), oracle, true, 3e-5);
                }
#endif
        }
    }
}

TEST_CASE("Cartesian modal CUDA RHS honors the unstructured launch and arithmetic profiles in 2D")
{
    Profiles<2>();
}

TEST_CASE("Cartesian modal CUDA RHS honors the unstructured launch and arithmetic profiles in 3D")
{
    Profiles<3>();
}
