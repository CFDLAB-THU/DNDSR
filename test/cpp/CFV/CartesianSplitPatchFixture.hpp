#pragma once

#include "doctest.h"
#include "CartesianFVFixture.hpp"
#include "DNDS/MPI/MPI.hpp"

namespace CartesianFVTest
{
    /// Split the six face neighbors of level-two cell (1,1,1). Its own
    /// 24 incident patches exercise the maximum face-balanced stencil.
    inline C::CartesianCellSpace<3> FullySplitSpace()
    {
        const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
        auto tree = D::DistributedDyadicTree<3>::Uniform(context, 3, 2, D::SfcOrdering::Hilbert);
        std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
        for (I row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            int distance = 0;
            for (int axis = 0; axis < 3; ++axis)
                distance += std::abs(int(key.anchor[axis] / 2) - 1);
            refine[size_t(row)] = distance == 1;
        }
        tree = tree.RefineOwned(refine);
        const std::array<int32_t, 6> zones{7, 8, 9, 10, 11, 12};
        const auto mesh = C::CartesianTreeMesh<3>::Build(tree, C::CartesianRoot<3>{}, nullptr, zones);
        const auto read = mesh.AcquireRead();
        I fullySplit = 0;
        for (I cell = 0; cell < tree.OwnedCount(); ++cell)
            if (read.HostView().CellFaces(cell).size() == 24)
                ++fullySplit;
        REQUIRE(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(fullySplit, MPI_COMM_WORLD) == 1);
        return C::CartesianCellSpace<3>::Build(mesh);
    }
}
