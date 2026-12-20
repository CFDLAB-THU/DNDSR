#pragma once

#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "CFV/Detail/ReconstructionDeviceView.hpp"
#include "CFV/Math/WBAPScalar.hpp"

namespace DNDS::CFV::Detail
{
    /// The same arithmetic is executed by one CPU worker or one CUDA block.
    /// Six scratch rows belong to the worker, never to a persistent mesh cell.
    struct CartesianLimiterTeam
    {
        index lane = 0, lanes = 1;
        DNDS_DEVICE_CALLABLE void Sync() const
        {
#ifdef __CUDA_ARCH__
            __syncthreads();
#endif
        }
    };
    template <int dim>
    struct CartesianLimiterView
    {
        Geom::Cartesian::CartesianMeshKernelView<dim> mesh;
        Geom::TreeOverset::ActiveCellFacesView activeFaces;
        CartesianReconstructionBankView<dim> bank;
        Runtime::ArrayView<const index> selected;
        Runtime::PairReadView<real> input;
        Runtime::ArrayView<real> output, scratch;
        DeviceCharacteristicView transform;
        DevicePeriodicBlocks vectors;
        Runtime::ArrayView<const real> indicator;
        index count = 0, components = 0, begin = 0, orderModes = 0;
        real threshold = 0, centerWeight = 1, epsilon = 0;
        bool all = true;

        DNDS_DEVICE_CALLABLE bool Limit(index work, index worker, CartesianLimiterTeam team) const
        {
            const index cell = all ? work : selected(work, 0), n = bank.modes;
            const CartesianNumericalTopologyView<dim> topology{mesh, activeFaces};
            if (!topology.IsActive(cell))
                return true;
            const index row = 6 * worker, entries = orderModes * components;
            bool validResult = true;
            for (index i = team.lane; i < components * n; i += team.lanes)
            {
                const real value = input(cell, i);
                validResult = validResult && std::isfinite(value);
                output(cell, i) = value;
            }
            team.Sync();
            if (indicator.RowCount())
            {
                const real activation = indicator(cell, 0);
                if (!std::isfinite(activation))
                    return false;
                if (activation < threshold)
                    return validResult;
            }
            for (index i = team.lane; i < entries; i += team.lanes)
            {
                scratch(row + 3, i) = centerWeight;
                scratch(row + 4, i) = centerWeight;
                scratch(row + 5, i) = 1;
            }
            team.Sync();
            CartesianReconstructionCellTemplate entry;
#ifdef __CUDA_ARCH__
            // Derive the integer signature once per block, not once per lane.
            __shared__ index selectedIndices[3];
            __shared__ real selectedMeasure;
            if (team.lane == 0)
            {
                const auto selectedEntry = bank.Select(topology, cell);
                selectedIndices[0] = selectedEntry.raw;
                selectedIndices[1] = selectedEntry.canonical;
                selectedIndices[2] = selectedEntry.inverse;
                selectedMeasure = selectedEntry.measure;
            }
            team.Sync();
            entry = {selectedIndices[0], selectedIndices[1], selectedIndices[2], selectedMeasure};
#else
            entry = bank.Select(topology, cell);
#endif
            const auto faces = topology.Faces(cell);
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                const index face = faces[slot], opposite = topology.Other(cell, face, rowsize(slot));
                const bool mirror = opposite == UnInitIndex;
                const auto parent = mesh.FaceInParent(face, topology.Back(cell, face, rowsize(slot)) ? 0 : 1);
                if (mirror && !bank.Mirror(topology.Zone(cell, face, rowsize(slot))))
                    continue;
                const index neighbor = mirror ? cell : opposite;
                const index ordinal = bank.RawFaceOrdinal(entry, topology, cell, face, rowsize(slot));
                for (index i = team.lane; i < entries; i += team.lanes)
                {
                    const index mode = i % orderModes, component = i / orderModes;
                    scratch(row, i) = input(cell, component * n + begin + mode);
                    real value = 0;
                    for (index j = 0; j < n; ++j)
                        value += bank.Secondary(entry, ordinal, begin + mode, j) * input(neighbor, component * n + j);
                    scratch(row + 1, i) = value;
                }
                team.Sync();
                if (mirror)
                {
                    const unsigned axis = parent.boxSide / 2;
                    for (index i = team.lane; i < entries; i += team.lanes)
                    {
                        const index mode = i % orderModes, component = i / orderModes, first = vectors.First(component);
                        real value = scratch(row + 1, i);
                        if (first >= 0)
                        {
                            value = 0;
                            const index physical = component - first;
                            const real ni = physical < dim ? mesh.root.axes[physical][axis] : 0;
                            for (index d = 0; d < 3; ++d)
                            {
                                const real nj = d < dim ? mesh.root.axes[d][axis] : 0;
                                value += scratch(row + 1, (first + d) * orderModes + mode) * ((physical == d ? 1. : 0.) - 2 * ni * nj);
                            }
                        }
                        scratch(row + 2, i) = value;
                    }
                    team.Sync();
                    for (index i = team.lane; i < entries; i += team.lanes)
                        scratch(row + 1, i) = scratch(row + 2, i);
                    team.Sync();
                }
                if (transform.count)
                {
                    for (int source = 0; source < 2; ++source)
                    {
                        for (index i = team.lane; i < orderModes * transform.count; i += team.lanes)
                        {
                            const index mode = i % orderModes, component = i / orderModes;
                            real value = 0;
                            for (index j = 0; j < transform.count; ++j)
                                value += scratch(row + source, (transform.first + j) * orderModes + mode) *
                                         transform.forward(face, j * transform.count + component);
                            scratch(row + 2, i) = value;
                        }
                        team.Sync();
                        for (index i = team.lane; i < orderModes * transform.count; i += team.lanes)
                            scratch(row + source, transform.first * orderModes + i) = scratch(row + 2, i);
                        team.Sync();
                    }
                }
                for (index i = team.lane; i < entries; i += team.lanes)
                    scratch(row + 2, i) = Math::WBAPBiway(scratch(row, i), scratch(row + 1, i));
                team.Sync();
                if (transform.count)
                {
                    for (index i = team.lane; i < orderModes * transform.count; i += team.lanes)
                    {
                        const index mode = i % orderModes, component = i / orderModes;
                        real value = 0;
                        for (index j = 0; j < transform.count; ++j)
                            value += scratch(row + 2, (transform.first + j) * orderModes + mode) *
                                     transform.inverse(face, j * transform.count + component);
                        scratch(row + 1, i) = value;
                    }
                    team.Sync();
                    for (index i = team.lane; i < orderModes * transform.count; i += team.lanes)
                        scratch(row + 2, transform.first * orderModes + i) = scratch(row + 1, i);
                    team.Sync();
                }
                for (index i = team.lane; i < entries; i += team.lanes)
                {
                    const real value = scratch(row + 2, i);
                    validResult = validResult && std::isfinite(value);
                    if (value == 0)
                        scratch(row + 5, i) = 0;
                    else
                    {
                        const index mode = i % orderModes, component = i / orderModes;
                        const real ratio = Math::WBAPClampedRatio(input(cell, component * n + begin + mode), value, epsilon);
                        const real r2 = ratio * ratio;
                        scratch(row + 3, i) += r2 * ratio;
                        scratch(row + 4, i) += r2 * r2;
                    }
                }
                team.Sync();
            }
            for (index i = team.lane; i < entries; i += team.lanes)
            {
                const index mode = i % orderModes, component = i / orderModes, column = component * n + begin + mode;
                const real value = scratch(row + 5, i) == 0 ? 0 : input(cell, column) * scratch(row + 3, i) / scratch(row + 4, i);
                validResult = validResult && std::isfinite(value);
                output(cell, column) = value;
            }
            team.Sync();
            return validResult;
        }
    };
    void LaunchCartesianLimiter(Runtime::ExecutionContext, CartesianLimiterView<2>, Runtime::ArrayView<int>, index workers);
    void LaunchCartesianLimiter(Runtime::ExecutionContext, CartesianLimiterView<3>, Runtime::ArrayView<int>, index workers);
}
