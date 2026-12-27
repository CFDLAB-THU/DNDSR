#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Staging.hpp"
#include <cuda_runtime.h>

namespace DNDS::Cauchy::CUDA::Detail
{
    /// Borrow the usual coefficient bank. A complete four-lane interior
    /// segment can also share the constant part of its quadrature records.
    /// All shuffles finish before a numerical failure can retire a lane.
    template <int Modes>
    struct CartesianModalCTAOperands : ModalCTAOperands<Modes>
    {
        using ModalCTAOperands<Modes>::ModalCTAOperands;
        using ModalCTAOperands<Modes>::face;
        using ModalCTAOperands<Modes>::parents;
        using Geometry = CartesianRHSGeometry<3>;

        struct Header
        {
            index column;
            // Six sides, five patch choices per side and four points.
            // These are small basis-table offsets, independent of mesh IDs.
            int row[2];
            int zoneSlot, zoneId;
            real normal[3], distance, jacobian, inverseScale[2];
        };

        index first = UnInitIndex;
        Header shared;
        DNDS_HD_INLINE bool HasSharedGeometry() const { return first != UnInitIndex; }

        __device__ __forceinline__ void BindGeometry(const Geometry &g, const RHSKernelControls &controls,
                                                     const RHSFaceSegment &segment, int tiles, index begin)
        {
            // Alignment by four implies containment in one warp. These tests
            // depend only on the segment, so every lane in the mask joins.
            if (tiles != 1 || segment.points != 4 || segment.lanes != 4 || (segment.firstLane & 3) ||
                segment.firstLane + 4 > int(blockDim.x) || controls.frame.moving || controls.primitiveGradient ||
                parents[0] == UnInitIndex || parents[1] == UnInitIndex ||
                g.stencil.routing(face, 0).internalInterfaceSide >= 0 || !g.hasBasis)
                return;

            first = begin;
            Header source{};
            if (int(threadIdx.x) == segment.firstLane)
            {
                // Staging resolved both active parents. Reuse the canonical
                // side and the stencil's normal and penalty operations.
                const auto &route = g.stencil.routing(face, 0);
                DNDS_HD_assert(g.stencil.EvaluationSide(face, parents) == 0 && !g.stencil.metric.periodic.Rotates(face));
                source.column = g.stencil.columns(face, 0);
                source.zoneSlot = route.zoneSlot;
                source.zoneId = route.zone;
                const auto normal = g.stencil.FluxFaceNormal(face, 0);
                for (int d = 0; d < 3; ++d)
                    source.normal[d] = normal[d];
                source.distance = g.stencil.metric.geometry.GetFacePenaltyDistance(face, first, parents);
                source.jacobian = g.stencil.metric.geometry.mesh.FaceJacobian(face);
                DNDS_HD_assert(g.basis.facePoints == 4 && g.basis.modes == Modes &&
                               g.basis.cachedDerivatives >= (controls.viscous ? 4 : 1));
                for (int side = 0; side < 2; ++side)
                {
                    DNDS_HD_assert(g.basis.IsActive(parents[side]));
                    source.row[side] = int(g.basis.CachedFaceRow(parents[side], face, 0, side));
                    source.inverseScale[side] = 2 / g.basis.mesh.CellSide(parents[side]);
                }
            }
            const unsigned mask = 15u << (segment.firstLane & 31);
            const auto broadcast = [mask](auto value)
            { return __shfl_sync(mask, value, 0, 4); };
            shared.column = broadcast(source.column);
            shared.zoneSlot = broadcast(source.zoneSlot);
            shared.zoneId = broadcast(source.zoneId);
            for (int d = 0; d < 3; ++d)
                shared.normal[d] = broadcast(source.normal[d]);
            shared.distance = broadcast(source.distance);
            shared.jacobian = broadcast(source.jacobian);
            for (int side = 0; side < 2; ++side)
            {
                shared.row[side] = broadcast(source.row[side]);
                shared.inverseScale[side] = broadcast(source.inverseScale[side]);
            }
        }

        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord InteriorSample(index auxiliary, index point) const
        {
            FiniteVolumeDetail::SampleRecord sample{};
            sample.cell = parents[0];
            sample.other = parents[1];
            sample.face = face;
            sample.point = point;
            sample.side = 0;
            sample.zoneSlot = shared.zoneSlot;
            sample.zoneId = shared.zoneId;
            sample.auxiliaryFace = auxiliary;
            sample.jacobianColumn = shared.column;
            sample.boundaryPoint = UnInitIndex;
            sample.viscousDistance = shared.distance;
            sample.rotation[0] = sample.rotation[4] = sample.rotation[8] = 1;
            for (int d = 0; d < 3; ++d)
                sample.normal[d] = shared.normal[d];
            return sample;
        }

        DNDS_HD_INLINE CFV::Math::CartesianBasisRow<3> InteriorBasis(const Geometry &g, index point, int side) const
        {
            const index row = shared.row[side] + (point - first);
            return {g.basis.referenceFaceBasis[row].data(), Modes, shared.inverseScale[side]};
        }

        DNDS_HD_INLINE real InteriorWeight(const Geometry &g, index point) const
        {
            return shared.jacobian * g.stencil.metric.geometry.faceRule(point - first, 3);
        }
    };
}
