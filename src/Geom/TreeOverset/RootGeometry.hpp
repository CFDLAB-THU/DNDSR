#pragma once

#include "Geom/Cartesian/RootQueryGeometry.hpp"

namespace DNDS::Geom::TreeOverset
{
    template <int dim>
    using RootGeometry = Cartesian::RootQueryGeometry<dim>;
}
