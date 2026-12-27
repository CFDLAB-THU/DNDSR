#pragma once

#include "StaticMesh.hpp"
#include "Geom/IO/BoundaryIngress.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Local request description shared by construction and wall-only export.
    BoundaryFileInput WallFile(int dim, const CartesianInput::CartesianWallSettings &settings,
                               const std::shared_ptr<Runtime::CommunicationContext> &context,
                               std::optional<BoundarySymmetry> symmetry);

    /// Control-wide Cartesian ingress. Slots preserve domain order, including
    /// nonmembers, and each result retains the member's own communication
    /// context. Inputs remain valid until all candidate meshes are admitted.
    class StaticMeshBatch
    {
    public:
        struct Input
        {
            int dimension;
            const CartesianInput::CartesianMeshSettings &settings;
            std::shared_ptr<Runtime::CommunicationContext> context;
            Diagnostics::SetupProgress progress{};
            bool profile = false;
            SourceMotion motion{};
            real minimumPassiveCap = 0;
        };
        using Slot = std::optional<Input>;
        using Result = std::optional<std::variant<StaticMesh<2>, StaticMesh<3>>>;
        static std::vector<Result> Build(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                         const std::vector<Slot> &inputs);
    };
}
