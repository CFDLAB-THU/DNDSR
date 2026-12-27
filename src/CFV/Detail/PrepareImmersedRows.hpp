#pragma once

#include "ImmersedRows.hpp"
#include "CFV/Plans/CartesianNumericalTopology.hpp"

namespace DNDS::CFV::Detail
{
    template <int dim>
    struct CartesianReconstructionBankView;
    template <int dim>
    ImmersedRows PrepareImmersedGradient(const CartesianNumericalTopologyView<dim> &topology,
                                         const ImmersedConstraints &wall, real relative, real areaPower,
                                         real distancePower, const std::vector<int> &excluded);
    template <int dim>
    ImmersedRows PrepareImmersedModal(const CartesianNumericalTopologyView<dim> &topology,
                                      const ImmersedConstraints &wall, const CartesianReconstructionBankView<dim> &bank,
                                      real relative, real absolute);
}
