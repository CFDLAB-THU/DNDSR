#pragma once

#include "CFV/Detail/DistributedInterfaceSamplingView.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"

namespace DNDS::CFV::CPU
{
    /// Independent query rows; no allocation, leases or communication in the loop.
    void EvaluateDirectDonors(const Detail::DirectDonorSamplingView &request);
    template <int dim>
    void EvaluateDirectDonors(const Detail::DirectDonorSamplingView &request, const CartesianFiniteVolumeView<dim> &metric);
}
