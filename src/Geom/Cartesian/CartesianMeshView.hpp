#pragma once

#include "CartesianGeometry.hpp"
#include "PeriodicAxesPolicy.hpp"
#include "Geom/Access/MeshView.hpp"
#include "Geom/Access/GeometryRows.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Level and height are bounded by DyadicTopology::MaxHeight (31 in 2D,
    /// 21 in 3D). Every scale is exactly representable as a normal binary64.
    /// Avoid the general exponent-range handling in the device ldexp path.
    DNDS_HD_INLINE double ScaleDown(double value, unsigned level)
    {
#ifdef __CUDA_ARCH__
        return value * __hiloint2double(int((1023u - level) << 20), 0);
#else
        return std::ldexp(value, -int(level));
#endif
    }

    /// Arithmetic common to complete and cell-only publications. This
    /// short-lived adapter borrows the original key table and root frame.
    template <int dim>
    struct CartesianCellMap
    {
        const GeometryRows<uint32_t, dim + 1> &cellKeys;
        const CartesianRoot<dim> &root;
        unsigned height;
        DNDS_HD_INLINE DyadicTree::DyadicNodeKey<dim> CellKey(index cell) const
        {
            DyadicTree::DyadicNodeKey<dim> key;
            const auto row = cellKeys[cell];
            DNDS_HD_assert(row.data());
            for (int axis = 0; axis < dim; ++axis)
                key.anchor[axis] = row[axis];
            key.level = uint8_t(row[dim]);
            return key;
        }
        DNDS_HD_INLINE double CellSide(index cell) const { return ScaleDown(root.side, cellKeys(cell, dim)); }
        DNDS_HD_INLINE double CellJacobian(index cell) const { return ScaleDown(CellVolume(cell), dim); }
        DNDS_HD_INLINE Point<dim> CellPoint(index cell, const Point<dim> &reference) const
        {
            const auto key = CellKey(cell);
            const double half = ScaleDown(.5, key.level);
            Point<dim> point;
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = ScaleDown(double(key.anchor[axis]), height) + half * (1 + reference[axis]);
            return root.World(point);
        }
        DNDS_HD_INLINE double CellVolume(index cell) const
        {
            const double side = CellSide(cell);
            double measure = 1;
            for (int axis = 0; axis < dim; ++axis)
                measure *= side;
            return measure;
        }
        DNDS_HD_INLINE Point<dim> CellCenter(index cell) const
        {
            const auto key = CellKey(cell);
            const double scale = ScaleDown(1., height), half = ScaleDown(.5, key.level);
            Point<dim> point;
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = key.anchor[axis] * scale + half;
            return root.World(point);
        }
    };

    DNDS_HD_INLINE FaceParentMap ReadFaceParentMap(const GeometryRows<index, 2> &faceCells,
                                                   const GeometryRows<uint8_t, 4> &parentMaps,
                                                   index face, unsigned parentSlot)
    {
        DNDS_HD_assert(parentSlot < 2 && faceCells(face, parentSlot) != UnInitIndex);
        return {parentMaps(face, 2 * parentSlot), parentMaps(face, 2 * parentSlot + 1), int8_t(parentSlot ? -1 : 1)};
    }

    /// Borrowed arithmetic descriptor for CPU and CUDA. Retain its read scope.
    /// CellFaces is complete for owned cells; ghost keys/metrics are available
    /// for face neighbors. Wider reconstruction closure is a separate request.
    template <int dim>
    struct CartesianMeshKernelView
    {
        GeometryRows<uint32_t, dim + 1> cellKeys{};
        GeometryRows<uint32_t, dim + 2> faceKeys{};
        IncidenceRows<index> cellFaces{};
        GeometryRows<index, 2> faceCells{}, cellOwners{};
        GeometryRows<uint8_t, 2 * dim + 1> sideOffsets{};
        GeometryRows<uint8_t, 4> parentMaps{};
        GeometryRows<int32_t, 1> faceOwners{};
        GeometryRows<int8_t, 1> normalSigns{};
        GeometryRows<ElemInfo, 1> faceInfo{};
        CartesianRoot<dim> root;
        unsigned height = 0;
        index ownedCells = 0, localCells = 0, ownedFaces = 0, localFaces = 0;
        uint64_t generation = 0;
        const void *publicationIdentity = nullptr;
        IncidenceRows<NodePeriodicBits> cellFaceBits{};
        PeriodicAxes<dim> periodic{};
        /// Compact numerical rows may be followed by geometry-only parents.
        bool projectedCells = false;

        /// Cell-only operators borrow just the numerical prefix. Geometric
        /// face parents after that prefix remain addressable by the mesh.
        GeometryRows<uint32_t, dim + 1> NumericalKeys() const
        {
            auto keys = cellKeys;
            if (projectedCells)
            {
                DNDS_check_throw_info(keys.RowCount() >= localCells, "projected Cartesian key table is incomplete");
                keys.rows = localCells;
            }
            return keys;
        }

        /// Validate placement and extents once on the host before submission.
        /// Valid topology and root geometry are established by mesh preparation.
        void ValidateDevice(Runtime::Device expected) const
        {
            Runtime::ValidateViewDevices(expected, cellKeys, faceKeys, cellFaces, faceCells,
                                         cellOwners, sideOffsets, parentMaps, faceOwners, normalSigns, faceInfo);
            DNDS_check_throw_info(publicationIdentity && ownedCells >= 0 && localCells >= ownedCells &&
                                      ownedFaces >= 0 && localFaces >= ownedFaces &&
                                      (projectedCells ? cellKeys.RowCount() >= localCells : cellKeys.RowCount() == localCells) && cellFaces.RowCount() == ownedCells &&
                                      cellOwners.RowCount() == localCells && sideOffsets.RowCount() == ownedCells &&
                                      faceKeys.RowCount() == localFaces && faceCells.RowCount() == localFaces &&
                                      parentMaps.RowCount() == localFaces && faceOwners.RowCount() == localFaces &&
                                      normalSigns.RowCount() == localFaces && faceInfo.RowCount() == localFaces,
                                  "invalid Cartesian mesh descriptor extent or identity");
            if (periodic.Mask())
            {
                cellFaceBits.ValidateDevice(expected);
                DNDS_check_throw_info(cellFaceBits.RowCount() == ownedCells,
                                      "invalid Cartesian periodic incidence extent");
            }
        }

        /// Canonical FV incidence projection. Root faces carry configured BC
        /// zones; periodic self incidences retain their original slot bits. The parent-map extension remains
        /// available through FaceInCell for integration/reference geometry.
        DNDS_HD_INLINE CellFaceIncidenceView Incidence() const
        {
            CellFaceIncidenceView result;
            result.cellFaces.owned = cellFaces;
            result.faceCells = SplitFaces(faceCells.DynamicView());
            result.faceInfo = SplitFaces(faceInfo.DynamicView());
            result.periodic = periodic.Mask() != 0;
            if (result.periodic)
                result.cellFaceBits.owned = cellFaceBits;
            return result;
        }

        DNDS_HD_INLINE auto CellFaces(index cell) const { return cellFaces[cell]; }
        DNDS_HD_INLINE auto FaceCells(index face) const { return faceCells[face]; }
        DNDS_HD_INLINE int GetFaceZone(index face) const { return faceInfo(face, 0).zone; }
        DNDS_HD_INLINE Runtime::RowSpan<const index> FacesOnBoxSide(index cell, unsigned side) const
        {
            DNDS_HD_assert(side < 2u * dim);
            const auto row = cellFaces[cell];
            const auto first = sideOffsets(cell, side), end = sideOffsets(cell, side + 1);
            return {row.data() + first, index(end - first), row.ElementStride()};
        }
        DNDS_HD_INLINE index OtherCell(index cell, index face) const
        {
            const auto parents = faceCells[face];
            DNDS_HD_assert(parents[0] == cell || parents[1] == cell);
            return parents[parents[0] == cell ? 1 : 0];
        }
        /// A material row can occur twice on a self-periodic face. Only the
        /// original cell-face slot identifies the selected parent unambiguously.
        DNDS_HD_INLINE unsigned FaceParentSlot(index cell, index rawSlot) const
        {
            DNDS_HD_assert(cell >= 0 && cell < ownedCells && rawSlot >= 0 && rawSlot < index(CellFaces(cell).size()));
            const auto face = CellFaces(cell)[rawSlot];
            return IncidenceParentSlot(FaceCells(face), cell, rowsize(rawSlot), periodic.Mask() != 0, cellFaceBits);
        }
        DNDS_HD_INLINE FaceParentMap FaceInParent(index face, unsigned parentSlot) const
        {
            return ReadFaceParentMap(faceCells, parentMaps, face, parentSlot);
        }
        DNDS_HD_INLINE FaceParentMap FaceInCell(index cell, index face) const
        {
            const auto parents = faceCells[face];
            DNDS_HD_assert((parents[0] == cell || parents[1] == cell) && !(parents[0] == cell && parents[1] == cell));
            return FaceInParent(face, parents[0] == cell ? 0u : 1u);
        }
        DNDS_HD_INLINE FaceParentMap FaceInCell(index cell, index face, index rawSlot) const
        {
            DNDS_HD_assert(CellFaces(cell)[rawSlot] == face);
            return FaceInParent(face, FaceParentSlot(cell, rawSlot));
        }
        DNDS_HD_INLINE index OtherCell(index cell, index face, index rawSlot) const
        {
            DNDS_HD_assert(CellFaces(cell)[rawSlot] == face);
            return FaceCells(face)[1 - FaceParentSlot(cell, rawSlot)];
        }
        DNDS_HD_INLINE bool IsPeriodicFace(index face) const
        {
            const auto key = IntegrationFaceKey(face);
            return periodic.enabled[key.axis] && key.anchor[key.axis] == 0 && faceCells(face, 1) != UnInitIndex;
        }
        /// Integer root-period image taking the OTHER parent into this
        /// parent's physical frame; not a wrapped coordinate or a rotation.
        DNDS_HD_INLINE typename PeriodicAxes<dim>::Image NeighborImage(index face, unsigned parentSlot) const
        {
            DNDS_HD_assert(parentSlot < 2);
            typename PeriodicAxes<dim>::Image result{};
            if (IsPeriodicFace(face))
                result[IntegrationFaceKey(face).axis] = parentSlot == 0 ? 1 : -1;
            return result;
        }
        DNDS_HD_INLINE std::array<int64_t, dim> NeighborLatticeShift(index face, unsigned parentSlot) const
        {
            const auto image = NeighborImage(face, parentSlot);
            std::array<int64_t, dim> result{};
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = int64_t(uint64_t(1) << height) * image[axis];
            return result;
        }
        DNDS_HD_INLINE Point<dim> NeighborTranslation(index face, unsigned parentSlot) const
        {
            return periodic.Translation(root, NeighborImage(face, parentSlot));
        }
        DNDS_HD_INLINE Point<dim> MapNeighborPoint(index face, unsigned parentSlot, Point<dim> point) const
        {
            const auto shift = NeighborTranslation(face, parentSlot);
            for (int axis = 0; axis < dim; ++axis)
                point[axis] += shift[axis];
            return point;
        }
        DNDS_HD_INLINE CartesianCellMap<dim> CellMap() const & { return {cellKeys, root, height}; }
        CartesianCellMap<dim> CellMap() const && = delete;
        DNDS_HD_INLINE DyadicTree::DyadicNodeKey<dim> CellKey(index cell) const { return CellMap().CellKey(cell); }
        DNDS_HD_INLINE FaceKey<dim> IntegrationFaceKey(index face) const
        {
            FaceKey<dim> key;
            const auto row = faceKeys[face];
            DNDS_HD_assert(row.data());
            for (int axis = 0; axis < dim; ++axis)
                key.anchor[axis] = row[axis];
            key.level = uint8_t(row[dim]);
            key.axis = uint8_t(row[dim + 1]);
            return key;
        }
        /// Exact face lattice in the selected material parent's frame; use
        /// this for certified geometric queries instead of translating doubles.
        DNDS_HD_INLINE FaceKey<dim> IntegrationFaceKeyInParent(index face, unsigned parentSlot) const
        {
            DNDS_HD_assert(parentSlot < 2 && FaceCells(face)[parentSlot] != UnInitIndex);
            auto key = IntegrationFaceKey(face);
            if (IsPeriodicFace(face) && parentSlot == 0)
                key.anchor[key.axis] = uint32_t(uint64_t(1) << height);
            return key;
        }
        DNDS_HD_INLINE double CellSide(index cell) const { return CellMap().CellSide(cell); }
        DNDS_HD_INLINE double CellJacobian(index cell) const { return CellMap().CellJacobian(cell); }
        DNDS_HD_INLINE double FaceSide(index face) const { return ScaleDown(root.side, faceKeys(face, dim)); }
        DNDS_HD_INLINE double FaceJacobian(index face) const
        {
            const double half = .5 * FaceSide(face);
            return dim == 2 ? half : half * half;
        }
        DNDS_HD_INLINE Point<dim> CellPoint(index cell, const Point<dim> &reference) const { return CellMap().CellPoint(cell, reference); }
        DNDS_HD_INLINE Point<dim> CellReference(index cell, const Point<dim> &world) const
        {
            const auto key = CellKey(cell);
            auto reference = root.Normalized(world);
            for (int axis = 0; axis < dim; ++axis)
                reference[axis] = std::ldexp(reference[axis] - ScaleDown(double(key.anchor[axis]), height), key.level + 1) - 1;
            return reference;
        }
        DNDS_DEVICE_CALLABLE Box<dim> CellBounds(index cell) const
        {
            Box<dim> result;
            for (int axis = 0; axis < dim; ++axis)
            {
                result.lower[axis] = std::numeric_limits<double>::infinity();
                result.upper[axis] = -std::numeric_limits<double>::infinity();
            }
            for (unsigned corner = 0; corner < (1u << dim); ++corner)
            {
                Point<dim> reference;
                for (int axis = 0; axis < dim; ++axis)
                    reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                const auto world = CellPoint(cell, reference);
                for (int axis = 0; axis < dim; ++axis)
                {
                    result.lower[axis] = std::fmin(result.lower[axis], world[axis]);
                    result.upper[axis] = std::fmax(result.upper[axis], world[axis]);
                }
            }
            return result;
        }

        /// Increasing root axes define the patch coordinates, independently
        /// of the outward normal sign and of the SFC orientation.
        DNDS_DEVICE_CALLABLE std::array<Point<dim>, dim - 1> FaceTangents(index face) const
        {
            const auto normal = IntegrationFaceKey(face).axis;
            DNDS_HD_assert(normal < dim);
            std::array<Point<dim>, dim - 1> tangents;
            for (int tangent = 0; tangent < dim - 1; ++tangent)
            {
                const int axis = tangent + (tangent >= normal);
                for (int i = 0; i < dim; ++i)
                    tangents[tangent][i] = root.axes[i][axis];
            }
            return tangents;
        }
        DNDS_DEVICE_CALLABLE Point<dim> FacePoint(index face, const Point<dim - 1> &reference) const
        {
            const auto key = IntegrationFaceKey(face);
            DNDS_HD_assert(key.axis < dim);
            const double half = ScaleDown(.5, key.level);
            Point<dim> point;
            point[key.axis] = ScaleDown(double(key.anchor[key.axis]), height);
            for (int tangent = 0; tangent < dim - 1; ++tangent)
            {
                const int axis = tangent + (tangent >= key.axis);
                point[axis] = ScaleDown(double(key.anchor[axis]), height) + half * (1 + reference[tangent]);
            }
            return root.World(point);
        }
        DNDS_DEVICE_CALLABLE Point<dim> FaceReferenceInParent(index face, unsigned parentSlot, const Point<dim - 1> &reference) const
        {
            const auto map = FaceInParent(face, parentSlot);
            const int normal = map.boxSide / 2;
            DNDS_HD_assert(normal < dim);
            Point<dim> result;
            result[normal] = map.boxSide % 2 ? 1 : -1;
            for (int tangent = 0; tangent < dim - 1; ++tangent)
            {
                double value = reference[tangent];
                if (map.subface)
                    value = .5 * (value + (((map.subface - 1) >> tangent) & 1 ? 1 : -1));
                result[tangent + (tangent >= normal)] = value;
            }
            return result;
        }
        /// Canonical FacePoint is on the lower key plane. Numerical face
        /// points use the actual material boundary of the selected parent.
        DNDS_DEVICE_CALLABLE Point<dim> FacePointInParent(index face, unsigned parentSlot, const Point<dim - 1> &reference) const
        {
            DNDS_HD_assert(parentSlot < 2 && FaceCells(face)[parentSlot] != UnInitIndex);
            auto point = FacePoint(face, reference);
            if (IsPeriodicFace(face) && parentSlot == 0)
            {
                const auto shift = NeighborTranslation(face, 0);
                for (int axis = 0; axis < dim; ++axis)
                    point[axis] += shift[axis];
            }
            return point;
        }
        DNDS_HD_INLINE Point<dim> FaceReferenceInCell(index cell, index face, const Point<dim - 1> &reference) const
        {
            (void)FaceInCell(cell, face);
            return FaceReferenceInParent(face, FaceCells(face)[0] == cell ? 0u : 1u, reference);
        }
        DNDS_HD_INLINE Point<dim> FaceReferenceInCell(index cell, index face, index rawSlot, const Point<dim - 1> &reference) const
        {
            DNDS_HD_assert(CellFaces(cell)[rawSlot] == face);
            return FaceReferenceInParent(face, FaceParentSlot(cell, rawSlot), reference);
        }
        DNDS_HD_INLINE Point<dim> OutwardNormal(index cell, index face) const
        {
            const auto map = FaceInCell(cell, face);
            Point<dim> result;
            for (int i = 0; i < dim; ++i)
                result[i] = (map.boxSide % 2 ? 1 : -1) * root.axes[i][map.boxSide / 2];
            return result;
        }
        DNDS_DEVICE_CALLABLE Point<dim> CenterDisplacement(index from, index to) const
        {
            const auto a = CellKey(from), b = CellKey(to);
            const double halfDifference = ScaleDown(.5, b.level) - ScaleDown(.5, a.level);
            Point<dim> result{};
            for (int axis = 0; axis < dim; ++axis)
            {
                const int64_t delta = int64_t(b.anchor[axis]) - int64_t(a.anchor[axis]);
                const double length = root.side * (ScaleDown(double(delta), height) + halfDifference);
                for (int i = 0; i < dim; ++i)
                    result[i] += root.axes[i][axis] * length;
            }
            return result;
        }
        DNDS_DEVICE_CALLABLE Point<dim> NeighborCenterDisplacement(index cell, index rawSlot) const
        {
            const auto face = CellFaces(cell)[rawSlot];
            const auto parent = FaceParentSlot(cell, rawSlot);
            const auto other = FaceCells(face)[1 - parent];
            DNDS_HD_assert(other != UnInitIndex);
            const auto a = CellKey(cell), b = CellKey(other);
            const auto shift = NeighborLatticeShift(face, parent);
            const double halfDifference = ScaleDown(.5, b.level) - ScaleDown(.5, a.level);
            Point<dim> result{};
            for (int axis = 0; axis < dim; ++axis)
            {
                const int64_t delta = int64_t(b.anchor[axis]) - int64_t(a.anchor[axis]) + shift[axis];
                const double length = root.side * (ScaleDown(double(delta), height) + halfDifference);
                for (int i = 0; i < dim; ++i)
                    result[i] += root.axes[i][axis] * length;
            }
            return result;
        }
        DNDS_HD_INLINE Point<dim> OutwardNormal(index cell, index face, index rawSlot) const
        {
            const auto map = FaceInCell(cell, face, rawSlot);
            Point<dim> result{};
            for (int i = 0; i < dim; ++i)
                result[i] = (map.boxSide % 2 ? 1 : -1) * root.axes[i][map.boxSide / 2];
            return result;
        }
        DNDS_HD_INLINE double NormalDistance(index cell, index face) const
        {
            const auto other = OtherCell(cell, face);
            return .5 * (CellSide(cell) + (other == UnInitIndex ? 0 : CellSide(other)));
        }
        DNDS_HD_INLINE double CellVolume(index cell) const { return CellMap().CellVolume(cell); }
        DNDS_HD_INLINE Point<dim> CellCenter(index cell) const { return CellMap().CellCenter(cell); }
        /// A normal needs only the signed column of the root frame. Permit
        /// boundary-only readers to omit the remaining topology and metrics.
        DNDS_HD_INLINE static Point<dim> OrientedNormal(const CartesianRoot<dim> &frame, unsigned direction, int sign)
        {
            DNDS_HD_assert(direction < dim);
            Point<dim> normal;
            for (int axis = 0; axis < dim; ++axis)
                normal[axis] = sign * frame.axes[axis][direction];
            return normal;
        }
        DNDS_HD_INLINE FaceMetric<dim> FaceGeometry(index face) const
        {
            const auto key = IntegrationFaceKey(face);
            return Metric(key, normalSigns(face, 0));
        }
        DNDS_HD_INLINE FaceMetric<dim> BoxSideGeometry(index cell, unsigned side) const
        {
            DNDS_HD_assert(side < 2u * dim);
            const auto cellKey = CellKey(cell);
            FaceKey<dim> key{cellKey.anchor, cellKey.level, uint8_t(side / 2)};
            if (side % 2)
                key.anchor[side / 2] += uint32_t(uint64_t(1) << (height - key.level));
            return Metric(key, side % 2 ? 1 : -1);
        }

    private:
        template <class T>
        DNDS_HD_INLINE Runtime::PairReadView<T> SplitFaces(Runtime::ArrayView<const T> full) const
        {
            // Face publications use dense row-major tables. No metadata or
            // values are copied; the read scope retains both subviews.
            auto owned = full, ghost = full;
            owned.rows = ownedFaces;
            ghost.rows = localFaces - ownedFaces;
            if (ghost.data)
                ghost.data += ownedFaces * ghost.stride;
            return {owned, ghost};
        }
        DNDS_DEVICE_CALLABLE FaceMetric<dim> Metric(const FaceKey<dim> &key, int sign) const
        {
            FaceMetric<dim> metric;
            Point<dim> point;
            const double scale = ScaleDown(1., height), width = ScaleDown(1., key.level);
            for (int axis = 0; axis < dim; ++axis)
            {
                point[axis] = key.anchor[axis] * scale + (axis == key.axis ? 0 : .5 * width);
            }
            metric.normal = OrientedNormal(root, key.axis, sign);
            metric.center = root.World(point);
            metric.measure = 1;
            for (int axis = 1; axis < dim; ++axis)
                metric.measure *= root.side * width;
            return metric;
        }
    };

    /// Checked CPU entry points over the same arithmetic used by device kernels.
    /// Existing host consumers retain their recoverable argument checks.
    template <int dim>
    struct CartesianMeshView : CartesianMeshKernelView<dim>
    {
        using Kernel = CartesianMeshKernelView<dim>;
        CartesianMeshView() = default;
        explicit CartesianMeshView(Kernel view) : Kernel(std::move(view)) {}

        Runtime::RowSpan<const index> FacesOnBoxSide(index cell, unsigned side) const
        {
            DNDS_check_throw_info(side < 2u * dim, "Cartesian box side out of range");
            return Kernel::FacesOnBoxSide(cell, side);
        }
        using Kernel::FaceInCell;
        using Kernel::FaceReferenceInCell;
        using Kernel::OtherCell;
        using Kernel::OutwardNormal;
        FaceParentMap FaceInCell(index cell, index face) const
        {
            const auto parents = this->faceCells[face];
            DNDS_check_throw_info((parents[0] == cell || parents[1] == cell) && !(parents[0] == cell && parents[1] == cell),
                                  "Cartesian face parent is absent or ambiguous; provide the original incidence slot");
            return Kernel::FaceInCell(cell, face);
        }
        index OtherCell(index cell, index face) const
        {
            const auto parents = this->faceCells[face];
            DNDS_check_throw_info(parents[0] == cell || parents[1] == cell, "cell is not a Cartesian face parent");
            return Kernel::OtherCell(cell, face);
        }
        FaceMetric<dim> BoxSideGeometry(index cell, unsigned side) const
        {
            DNDS_check_throw_info(side < 2u * dim, "Cartesian box side out of range");
            return Kernel::BoxSideGeometry(cell, side);
        }
        Point<dim> FaceReferenceInCell(index cell, index face, const Point<dim - 1> &reference) const
        {
            (void)FaceInCell(cell, face);
            return Kernel::FaceReferenceInCell(cell, face, reference);
        }
        Point<dim> OutwardNormal(index cell, index face) const
        {
            (void)FaceInCell(cell, face);
            return Kernel::OutwardNormal(cell, face);
        }
        double NormalDistance(index cell, index face) const
        {
            // Distance does not depend on which self-periodic incidence is
            // selected; only membership is required.
            (void)OtherCell(cell, face);
            return Kernel::NormalDistance(cell, face);
        }
    };
}
