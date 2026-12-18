#pragma once

#include "VTKHDFOutput.hpp"
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/Serializer/SerializerBase.hpp"

namespace DNDS::Geom
{
    /// Fixed reference geometry and output order for a rigid P1 mesh. Current
    /// compute ownership may change: Runtime ID transfers restore reference
    /// cell/node order before writing. No global entity map is replicated.
    /// CPU, nonperiodic reference meshes; capture a new output after remeshing.
    /// Setup/Prepare calls are serialized by the caller.
    class PosedMeshOutput
    {
        struct State;
        std::shared_ptr<State> _state;
        explicit PosedMeshOutput(std::shared_ptr<State> state) : _state(std::move(state)) {}

    public:
        class Frame
        {
            friend class PosedMeshOutput;
            std::shared_ptr<State> _state;
            ElementsGeometry::RigidPose _pose;
            Runtime::Array<uint8_t> _holes;
            VTKHDFArrayList _cells, _nodes;
            Frame(std::shared_ptr<State> state, ElementsGeometry::RigidPose pose, Runtime::Array<uint8_t> holes,
                  VTKHDFArrayList cells, VTKHDFArrayList nodes)
                : _state(std::move(state)), _pose(std::move(pose)), _holes(std::move(holes)),
                  _cells(std::move(cells)), _nodes(std::move(nodes)) {}

        public:
            const auto &Holes() const { return _holes; }
            const auto &CellArrays() const { return _cells; }
            const auto &PointArrays() const { return _nodes; }
            const auto &Pose() const { return _pose; }
            /// The reference locator names the once-written UnstructuredMesh
            /// archive with the capture's owned order. No geometry is repeated.
            void WriteArchive(Serializer::SerializerBaseSSP serializer, const std::string &name,
                              const std::string &referenceLocator, double time) const;
            /// Shared reference Points/topology plus fields and pose metadata.
            /// Use DNDSR's posed reader/filter to apply the pose; ordinary VTKHDF
            /// readers display the reference coordinates. Hole=1 remains data.
            void WriteVTKHDF(std::string filename, std::string series, double time, bool includeHoles = true,
                             VTKHDFSettings settings = {}) const;
        };
        static PosedMeshOutput Capture(UnstructuredMesh &reference);
        Frame Prepare(UnstructuredMesh &current, const ElementsGeometry::RigidPose &pose,
                      const Runtime::Array<uint8_t> &holes, const VTKHDFArrayList &cellArrays = {},
                      const VTKHDFArrayList &pointArrays = {});
    };
}
