#pragma once

#include "CartesianGeometry.hpp"
#include "Geom/Setup/RecordBatch.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Matching collective. Geometric equality identifies both signed zeros.
    /// Store positive zero so all owners also serialize the same frame.
    template <int dim>
    CartesianRoot<dim> AgreeRoot(const std::shared_ptr<Runtime::CommunicationContext> &context, CartesianRoot<dim> root)
    {
        context->LocalStage([&]
                            { root.Validate(); });
        std::array<double, dim * dim + dim + 1> lower{};
        size_t slot = 0;
        auto append = [&](double &value)
        {
            if (value == 0.)
                value = 0.;
            lower[slot++] = value;
        };
        for (auto &value : root.origin)
            append(value);
        for (auto &row : root.axes)
            for (auto &value : row)
                append(value);
        append(root.side);
        auto upper = lower;
        MPI::AllreduceInPlace<MPI::Reduction::Min>(lower, context->Communicator());
        MPI::AllreduceInPlace<MPI::Reduction::Max>(upper, context->Communicator());
        context->Preflight(lower == upper, "Cartesian root differs between ranks");
        return root;
    }
}
