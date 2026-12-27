#pragma once

#include "StaticMesh.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Coordinate all stationary wall repairs on the control communicator.
    /// Missing slots are nonmembers; zero-row members still participate.
    class StationaryRefinementBatch
    {
    public:
        template <int dim>
        struct Input
        {
            StaticMesh<dim> &mesh;
            const CartesianInput::CartesianMeshSettings &settings;
            Diagnostics::SetupProgress progress;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        static void Run(const std::shared_ptr<Runtime::CommunicationContext> &control,
                        const std::vector<Slot> &slots);
    };

    /// Refine failed IBM interior faces of a stationary single-body mesh.
    /// Keep the source owner of every descendant until certificates are rebuilt.
    template <int dim>
    void RefineStationaryWall(StaticMesh<dim> &mesh, const CartesianInput::CartesianMeshSettings &settings,
                              Diagnostics::SetupProgress progress = {});
}
