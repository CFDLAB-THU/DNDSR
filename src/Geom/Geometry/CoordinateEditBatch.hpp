#pragma once

#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom
{
    /// Owner-authoritative coordinate edits on independent mesh memberships.
    /// Empty slots denote nonmembers; callbacks run in owned-node order.
    struct CoordinateEditBatch
    {
        enum class Method
        {
            Callback,
            NearPlane,
            Rigid,
            Affine,
            Boundary
        };

        struct Input
        {
            UnstructuredMesh &mesh;
            std::function<tPoint(const tPoint &)> transform;
            Method method = Method::Callback;
            int components = 0;
            real threshold = 0;
            Eigen::Matrix3d linear = Eigen::Matrix3d::Identity();
            tPoint offset = tPoint::Zero();
            std::function<int(t_index)> componentForZone;
            bool volumeBoundary = false;
        };

        static void Apply(const std::shared_ptr<Runtime::CommunicationContext> &control,
                          const std::vector<std::optional<Input>> &inputs);
    };
}
