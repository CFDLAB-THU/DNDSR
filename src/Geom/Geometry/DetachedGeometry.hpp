#pragma once

#include "Geom/Unstructured/UnstructuredMeshState.hpp"

namespace DNDS::Geom
{
    /// Transform owned and ghost coordinates, wall vectors and periodic
    /// frames on detached storage. Callers must first agree the map across
    /// the mesh group. No mutation or generation change of the source.
    std::shared_ptr<const UnstructuredMeshState> TransformNativeGeometry(
        const UnstructuredMeshState &current, const Eigen::Matrix3d &rotation, real scale);
}
