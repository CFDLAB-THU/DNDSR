#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"

namespace DNDS::Cauchy
{
    void FiniteVolume::Data::BuildSourceQuadrature()
    {
        quadrature.constitutive = equation.HasRANS() ||
                                  (settings.equation.source == "chemical" && equation.Mixture().SpeciesNumber() > 1);
        quadrature.source = quadrature.constitutive || settings.bodyForcing.enabled;
        if (quadrature.constitutive && reconstruction && !quadrature.volumeSampling)
            quadrature.volumeSampling.emplace(metrics, *reconstruction, settings.numerics.RHSIntegrationOrder(), equation.HasRANS() ? 1 : 0);
    }
}
