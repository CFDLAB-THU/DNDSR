#pragma once

#include "CFV/Plans/GradientPlan.hpp"
#include "CFV/Detail/GradientKernels.hpp"
#include "CFV/Plans/CartesianNumericalTopology.hpp"
#include "CFV/Plans/CartesianRadialGeometry.hpp"
#include "CFV/Math/SmallFilteredInverse.hpp"

namespace DNDS::CFV::Detail
{
    /// Immutable shared class weights. Boundary faces are addressing metadata;
    /// there are no cell weights, matrices, metrics or cached template IDs.
    struct CartesianGradientData
    {
        Runtime::Array<uint32_t> signatures;
        Runtime::Array<real> weights;
        /// Boundary addressing is [face, active cell, original incidence slot].
        Runtime::Array<LocalIndex> boundaryFaces;
        /// Finite sorted zone palette: [zone, exclusion/mirror flags].
        Runtime::Array<int32_t> boundaryPolicies;
        std::array<std::array<real, 3>, 3> inverseAxes{};
        bool identityAxes = true;
        bool axisymmetric = false;
        GradientMethod method = GradientMethod::GreenGauss;
        LeastSquaresWeights leastSquares;
        real relativeCutoff = 0;
        int dimension = 0;
        const void *publicationIdentity = nullptr;
        const void *activityIdentity = nullptr;
        CartesianGradientData Placed(Runtime::Device, Runtime::ExecutionContext) const;
        ReconstructionStorageReport StorageReport() const;
    };

    template <int dim>
    CartesianGradientData BuildCartesianGradient(const CartesianNumericalTopologyView<dim> &,
                                                 GradientMethod, real, LeastSquaresWeights,
                                                 const std::vector<int> &, const std::vector<int> &, bool = false);

    /// Root periodicity translates coordinates but never rotates vectors.
    struct CartesianTranslationVectorFrame
    {
        DNDS_DEVICE_CALLABLE bool Rotates(index) const { return false; }
        DNDS_DEVICE_CALLABLE Geom::tGPoint OtherRotation(index, int) const { return Geom::tGPoint::Identity(); }
    };

    template <int dim>
    struct CartesianGradientView
    {
        static constexpr int Capacity = 2 * dim * (1 << (dim - 1));
        static constexpr int KeyWidth = 1 + Capacity;
        using Key = std::array<uint32_t, KeyWidth>;
        Geom::Cartesian::CartesianMeshKernelView<dim> mesh;
        Geom::TreeOverset::ActiveCellFacesView activeFaces;
        Runtime::ArrayView<const uint32_t> signatures;
        Runtime::ArrayView<const real> weights;
        Runtime::ArrayView<const LocalIndex> boundaryFaces;
        Runtime::ArrayView<const int32_t> boundaryPolicies;
        std::array<std::array<real, 3>, 3> inverseAxes{};
        bool identityAxes = true;
        bool axisymmetric = false;
        GradientMethod method = GradientMethod::GreenGauss;
        LeastSquaresWeights leastSquares;
        real relativeCutoff = 0;
        static constexpr int dimension = dim;
        CartesianTranslationVectorFrame periodic;
        struct RadialWeights
        {
            std::array<real, 3 * Capacity> values{};
            bool valid = false;
        };
        /// Bounded worker-local stencil, discarded after this cell. Radius/h
        /// is continuous and is deliberately absent from the shared class key.
        DNDS_DEVICE_CALLABLE RadialWeights PrepareRadialWeights(index cell) const
        {
            RadialWeights result;
            if constexpr (dim != 2)
                return result;
            const auto faces = Faces(cell);
            const int count = int(faces.size());
            if (!count || count > Capacity)
                return result;
            const auto center = CartesianCellBarycenter<dim>(mesh, cell, true);
            const real volume = mesh.CellVolume(cell) * mesh.CellCenter(cell)[1];
            real design[Capacity * dim]{}, initial[dim * Capacity]{}, scales[Capacity]{};
            for (rowsize slot = 0; slot < count; ++slot)
            {
                const index face = faces[slot], other = Other(cell, face, slot);
                const unsigned side = Back(cell, face, slot) ? 0 : 1;
                const auto rawPoint = mesh.FacePointInParent(face, side, {});
                Geom::tPoint point = Geom::tPoint::Zero(), neighbor = Geom::tPoint::Zero(), normal = Geom::tPoint::Zero();
                for (int d = 0; d < dim; ++d)
                    point[d] = rawPoint[d];
                if (other == UnInitIndex)
                    neighbor = point;
                else
                {
                    const auto bary = CartesianCellBarycenter<dim>(mesh, other, true);
                    Geom::Cartesian::Point<dim> coordinate;
                    for (int d = 0; d < dim; ++d)
                        coordinate[d] = bary[d];
                    const auto mapped = mesh.MapNeighborPoint(face, side, coordinate);
                    for (int d = 0; d < dim; ++d)
                        neighbor[d] = mapped[d];
                }
                const auto axis = mesh.IntegrationFaceKey(face).axis;
                const auto map = mesh.FaceInParent(face, side);
                for (int d = 0; d < dim; ++d)
                    normal[d] = (map.boxSide % 2 ? 1 : -1) * mesh.root.axes[d][axis];
                const auto displacement = neighbor - center;
                const real length = displacement.norm();
                const real area = mesh.FaceSide(face) * point[1];
                if (!(length > 0) || !std::isfinite(length) || !std::isfinite(area) || area < 0)
                    return result;
                real scale = 1, fraction = 1;
                if (method == GradientMethod::LeastSquares)
                {
                    scale = other == UnInitIndex && (BoundaryFlags(cell, face, slot) & 1u) ? 0 : (leastSquares.areaPower == 0 ? 1 : std::pow(area, .5 * leastSquares.areaPower)) * (leastSquares.distancePower == 0 ? 1 : std::pow(length, .5 * leastSquares.distancePower));
                    if (!std::isfinite(scale) || scale < 0)
                        return result;
                }
                if (other != UnInitIndex)
                {
                    const real own = std::abs((point - center).dot(normal)), donor = std::abs((neighbor - point).dot(normal));
                    if (!(own + donor > 0))
                        return result;
                    fraction = method == GradientMethod::GGMP ? .5 : own / (own + donor);
                }
                scales[slot] = scale;
                for (int d = 0; d < dim; ++d)
                {
                    design[slot + count * d] = scale * displacement[d];
                    initial[d + dim * slot] = area / volume * fraction * normal[d];
                }
            }
            Math::SmallInverseDiagnostics diagnostics;
            if (method == GradientMethod::LeastSquares)
            {
                real inverse[dim * Capacity]{};
                if (!Math::SmallFilteredInverse<Capacity, dim>(design, count, dim, inverse, relativeCutoff, 0, diagnostics) || diagnostics.rank != dim)
                    return result;
                for (int slot = 0; slot < count; ++slot)
                    for (int d = 0; d < dim; ++d)
                        result.values[3 * slot + d] = inverse[d + dim * slot] * scales[slot];
            }
            else
            {
                real correction[dim * dim]{}, inverse[dim * dim]{};
                for (int j = 0; j < dim; ++j)
                    for (int i = 0; i < dim; ++i)
                        for (int slot = 0; slot < count; ++slot)
                            correction[i + dim * j] += initial[i + dim * slot] * design[slot + count * j];
                if (!Math::SmallFilteredInverse<dim>(correction, dim, dim, inverse, relativeCutoff, 0, diagnostics))
                    return result;
                for (int slot = 0; slot < count; ++slot)
                    for (int i = 0; i < dim; ++i)
                        for (int j = 0; j < dim; ++j)
                            result.values[3 * slot + i] += inverse[i + dim * j] * initial[j + dim * slot];
            }
            for (real value : result.values)
                if (!std::isfinite(value))
                    return result;
            result.valid = true;
            return result;
        }
        DNDS_DEVICE_CALLABLE CartesianNumericalTopologyView<dim> Topology() const { return {mesh, activeFaces}; }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const { return activeFaces.IsActive(cell); }
        DNDS_DEVICE_CALLABLE unsigned BoundaryFlags(index cell, index face, rowsize slot) const
        {
            const int32_t zone = Topology().Zone(cell, face, slot);
            index first = 0, end = boundaryPolicies.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                if (boundaryPolicies(middle, 0) < zone)
                    first = middle + 1;
                else
                    end = middle;
            }
            return first < boundaryPolicies.RowCount() && boundaryPolicies(first, 0) == zone
                       ? unsigned(boundaryPolicies(first, 1))
                       : 0;
        }

        /// Relative level and tangential quadrant identify the complete finite
        /// 2:1 face geometry. Numerical boundary and exclusion are separate
        /// bits: a solid wall can occupy any conforming split-face patch.
        DNDS_DEVICE_CALLABLE uint32_t Token(index cell, index face, rowsize slot) const
        {
            const auto key = mesh.CellKey(cell);
            const auto patch = mesh.IntegrationFaceKey(face);
            const auto topology = Topology();
            const auto parent = mesh.FaceInParent(face, topology.Back(cell, face, slot) ? 0 : 1);
            const index other = topology.RawOther(cell, face, slot);
            const bool rootBoundary = other == UnInitIndex;
            const bool boundary = topology.Other(cell, face, slot) == UnInitIndex;
            const auto neighbor = rootBoundary ? key : mesh.CellKey(other);
            const int difference = int(neighbor.level) - int(key.level);
            uint32_t mask = 0;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != patch.axis)
                {
                    bool positive = !rootBoundary && difference == 1 && patch.anchor[axis] > key.anchor[axis];
                    if (!rootBoundary && difference == -1)
                    {
                        const int64_t a = 2 * int64_t(key.anchor[axis]) + (int64_t(1) << (mesh.height - key.level));
                        const int64_t b = 2 * int64_t(neighbor.anchor[axis]) + (int64_t(1) << (mesh.height - neighbor.level));
                        positive = b > a;
                    }
                    if (positive)
                        mask |= 1u << tangent;
                    ++tangent;
                }
            return uint32_t(patch.axis) | (uint32_t(parent.boxSide % 2) << 2) |
                   ((rootBoundary ? 3u : uint32_t(difference + 1)) << 3) | (mask << 5) |
                   (boundary ? 1u << 7 : 0) |
                   (boundary && (BoundaryFlags(cell, face, slot) & 1u) ? 1u << 8 : 0);
        }
        DNDS_DEVICE_CALLABLE Key MakeKey(index cell) const
        {
            Key key{};
            const auto faces = Faces(cell);
            DNDS_HD_assert(faces.size() <= Capacity);
            key[0] = uint32_t(faces.size());
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                const auto token = Token(cell, faces[slot], rowsize(slot));
                index position = slot;
                while (position > 0 && key[size_t(position)] > token)
                {
                    key[size_t(position + 1)] = key[size_t(position)];
                    --position;
                }
                key[size_t(position + 1)] = token;
            }
            return key;
        }
        DNDS_DEVICE_CALLABLE index Select(index cell) const
        {
            const auto key = MakeKey(cell);
            index first = 0, end = signatures.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                int comparison = 0;
                for (int j = 0; j < KeyWidth && comparison == 0; ++j)
                    comparison = signatures(middle, j) < key[j] ? -1 : signatures(middle, j) > key[j] ? 1
                                                                                                      : 0;
                if (comparison < 0)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < signatures.RowCount());
            for (int j = 0; j < KeyWidth; ++j)
                DNDS_HD_assert(signatures(first, j) == key[j]);
            return first;
        }
        DNDS_DEVICE_CALLABLE index BoundaryRow(index cell, index face, rowsize slot) const
        {
            if (BoundaryFlags(cell, face, slot) & 1u)
                return -1;
            index first = 0, end = boundaryFaces.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                if (boundaryFaces(middle, 0) < face)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < boundaryFaces.RowCount() && boundaryFaces(first, 0) == face);
            return first;
        }
        DNDS_DEVICE_CALLABLE real Weight(index selected, index cell, index face, rowsize slot, int direction) const
        {
            const auto token = Token(cell, face, slot);
            index ordinal = 0;
            while (ordinal < signatures(selected, 0) && signatures(selected, ordinal + 1) != token)
                ++ordinal;
            DNDS_HD_assert(ordinal < signatures(selected, 0));
            return weights(selected, 3 * ordinal + direction) / mesh.CellSide(cell);
        }
        DNDS_DEVICE_CALLABLE auto Faces(index cell) const { return Topology().Faces(cell); }
        DNDS_DEVICE_CALLABLE index Other(index cell, index face, rowsize slot) const { return Topology().Other(cell, face, slot); }
        DNDS_DEVICE_CALLABLE bool Back(index cell, index face, rowsize slot) const { return Topology().Back(cell, face, slot); }
        DNDS_DEVICE_CALLABLE bool Mirror(index cell, index face, rowsize slot, index &) const { return BoundaryFlags(cell, face, slot) & 2u; }
        DNDS_DEVICE_CALLABLE Geom::tGPoint Reflection(index face) const
        {
            const auto axis = mesh.IntegrationFaceKey(face).axis;
            Geom::tGPoint result = Geom::tGPoint::Identity();
            for (int i = 0; i < dim; ++i)
                for (int j = 0; j < dim; ++j)
                    result(i, j) -= 2 * mesh.root.axes[i][axis] * mesh.root.axes[j][axis];
            return result;
        }
        DNDS_DEVICE_CALLABLE Geom::tPoint Displacement(index cell, index face, rowsize slot) const
        {
            // Integer-local reference coordinates avoid subtracting translated
            // world positions near a small leaf.
            const auto reference = mesh.FaceReferenceInParent(face, Topology().Back(cell, face, slot) ? 0 : 1, {});
            Geom::tPoint result = Geom::tPoint::Zero();
            const real half = .5 * mesh.CellSide(cell);
            for (int i = 0; i < dim; ++i)
                for (int j = 0; j < dim; ++j)
                    result[i] += mesh.root.axes[i][j] * half * reference[j];
            if (axisymmetric)
            {
                const auto center = mesh.CellCenter(cell);
                const auto bary = CartesianCellBarycenter<dim>(mesh, cell, true);
                for (int d = 0; d < dim; ++d)
                    result[d] -= bary[d] - center[d];
            }
            return result;
        }
    };

    inline constexpr index CartesianGradientThreads = 128;
    /// Setup-time capped worker pool; it is reused across limiter submissions.
    /// Available CUDA SMs and owned work bound its size, never field values.
    index CartesianGradientWorkerCount(Runtime::Device, index ownedCells);

    template <int dim>
    void LaunchCartesianGradient(Runtime::ExecutionContext, CartesianGradientView<dim>, LocalRowSelection,
                                 GradientVectorRanges, GradientField, GradientInput, GradientOutput, GradientOutput, bool);
    template <int dim>
    void LaunchCartesianGradientConversion(Runtime::ExecutionContext, CartesianGradientView<dim>,
                                           GradientInput, GradientOutput, index, index, bool, index, index);
    template <int dim>
    void LaunchCartesianGradientLimiter(Runtime::ExecutionContext, CartesianGradientView<dim>, LocalRowSelection,
                                        GradientVectorRanges, GradientLimiterValues, GradientOutput, GradientOutput,
                                        Runtime::ArrayView<int>, bool);

    void SubmitCartesianGradient(std::shared_ptr<const CartesianGradientData>, const FiniteVolumePlan &,
                                 const CellRegionRows &, Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                 const FVField &, const Runtime::Array<real> &, FVField &, FVField *,
                                 const GradientWorkspace &, ReconstructionRegion);
    void SubmitCartesianGradientConversion(std::shared_ptr<const CartesianGradientData>, const FiniteVolumePlan &,
                                           Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                           const FVField &, FVField &, index, bool, bool, index, index);
    void SubmitCartesianGradientLimiter(std::shared_ptr<const CartesianGradientData>, const FiniteVolumePlan &,
                                        const CellRegionRows &, Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                        const FVField &, FVField &, GradientWorkspace &, GradientFaceCharacteristicTransformRef,
                                        ReconstructionRegion, LimiterIndicatorRef, real, real);
    void SubmitCartesianGradientValidateCharacteristics(std::shared_ptr<const CartesianGradientData>, const FiniteVolumePlan &,
                                                        Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                                        const GradientFaceCharacteristicTransform &, GradientWorkspace &);
}
