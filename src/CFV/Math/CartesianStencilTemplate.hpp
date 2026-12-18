#pragma once

#include "CFV/Math/TaylorBasis.hpp"
#include "Geom/Cartesian/CartesianGeometry.hpp"
#include <algorithm>
#include <optional>
#include <tuple>
#include <vector>

namespace DNDS::CFV::Math
{
    /// Scalar operator classes transform with their face normal. World-fixed
    /// anisotropic data needs a restricted symmetry/configuration in the bank.
    enum class CartesianFaceRole : uint8_t
    {
        Interior,
        DomainBoundary,
        PhysicalSolid
    };

    /// Coordinates are twice xi, where the receiving cell is xi in [-1,1]^d.
    /// Thus face centers have normal +/-2 and tangent 0 (whole) or +/-1 (half).
    /// A solid face retains its inactive neighbor's geometry, never a receiver.
    struct CartesianStencilFace
    {
        uint8_t axis = 0, patchLevel = 0;
        int8_t side = 1, neighborLevel = 0;
        std::array<int8_t, 3> patchCenter{}, neighborCenter{};
        CartesianFaceRole role = CartesianFaceRole::Interior;
        uint8_t boundaryClass = 0;
        /// The periodic image has the same material coefficient row. Its B
        /// contribution is folded into A before any spectral truncation.
        bool self = false;

        bool operator==(const CartesianStencilFace &other) const
        {
            return std::tie(axis, side, patchLevel, patchCenter, neighborLevel, neighborCenter, role, boundaryClass, self) ==
                   std::tie(other.axis, other.side, other.patchLevel, other.patchCenter, other.neighborLevel, other.neighborCenter, other.role, other.boundaryClass, other.self);
        }
        bool operator<(const CartesianStencilFace &other) const
        {
            return std::tie(axis, side, patchLevel, patchCenter, neighborLevel, neighborCenter, role, boundaryClass, self) <
                   std::tie(other.axis, other.side, other.patchLevel, other.patchCenter, other.neighborLevel, other.neighborCenter, other.role, other.boundaryClass, other.self);
        }
    };

    /// y[a] = sign[a] * x[source[a]]. Root-to-world rotation is separate.
    template <int dim>
    struct CartesianAxisSymmetry
    {
        static_assert(dim == 2 || dim == 3);
        std::array<uint8_t, dim> source{};
        std::array<int8_t, dim> sign{};

        void Validate() const
        {
            unsigned used = 0;
            for (int axis = 0; axis < dim; ++axis)
            {
                DNDS_check_throw_info(source[axis] < dim && (sign[axis] == -1 || sign[axis] == 1), "invalid Cartesian signed axis map");
                DNDS_check_throw_info(!(used & (1u << source[axis])), "Cartesian axis map repeats an axis");
                used |= 1u << source[axis];
            }
        }
        template <class Scalar>
        DNDS_DEVICE_CALLABLE std::array<Scalar, 3> Apply(const std::array<Scalar, 3> &point) const
        {
            std::array<Scalar, 3> result{};
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = Scalar(sign[axis]) * point[source[axis]];
            return result;
        }
        CartesianAxisSymmetry Inverse() const
        {
            Validate();
            CartesianAxisSymmetry result;
            for (int axis = 0; axis < dim; ++axis)
            {
                result.source[source[axis]] = uint8_t(axis);
                result.sign[source[axis]] = sign[axis];
            }
            return result;
        }
        /// Deterministic setup enumeration: identity permutation/signs first.
        static std::vector<CartesianAxisSymmetry> All()
        {
            CartesianAxisSymmetry entry;
            for (int axis = 0; axis < dim; ++axis)
                entry.source[axis] = uint8_t(axis);
            std::vector<CartesianAxisSymmetry> result;
            do
            {
                for (unsigned mask = 0; mask < (1u << dim); ++mask)
                {
                    for (int axis = 0; axis < dim; ++axis)
                        entry.sign[axis] = (mask & (1u << axis)) ? -1 : 1;
                    result.push_back(entry);
                }
            } while (std::next_permutation(entry.source.begin(), entry.source.end()));
            return result;
        }
    };

    /// Bounded value key, independent of cell ID, absolute level, root pose,
    /// SFC, rank and h. Derive transiently from existing geometry; do not store
    /// one key/ID per cell. Bank configuration owns numerical/BC palette data.
    template <int dim>
    struct CartesianStencilSignature
    {
        static_assert(dim == 2 || dim == 3);
        static constexpr unsigned PatchesPerSide = 1u << (dim - 1);
        static constexpr unsigned Capacity = 2 * dim * PatchesPerSide;
        static constexpr unsigned MaxBoundaryClasses = 255;
        std::array<CartesianStencilFace, Capacity> faces{};
        uint8_t size = 0;

        bool operator==(const CartesianStencilSignature &other) const
        {
            return size == other.size && std::equal(faces.begin(), faces.begin() + size, other.faces.begin());
        }
        bool operator<(const CartesianStencilSignature &other) const
        {
            return std::lexicographical_compare(faces.begin(), faces.begin() + size, other.faces.begin(), other.faces.begin() + other.size);
        }

        /// Validate one local record and return its half-patch coverage bits.
        static unsigned ValidateFace(const CartesianStencilFace &face, unsigned boundaryClasses)
        {
            DNDS_check_throw_info(boundaryClasses <= MaxBoundaryClasses, "invalid Cartesian stencil palette");
            DNDS_check_throw_info(face.axis < dim && (face.side == -1 || face.side == 1) && face.patchLevel <= 1,
                                  "invalid Cartesian stencil patch");
            DNDS_check_throw_info(face.role == CartesianFaceRole::Interior || face.role == CartesianFaceRole::DomainBoundary ||
                                      face.role == CartesianFaceRole::PhysicalSolid,
                                  "unsupported Cartesian stencil boundary role");
            DNDS_check_throw_info(face.role == CartesianFaceRole::Interior ? face.boundaryClass == 0 : face.boundaryClass > 0 && face.boundaryClass <= boundaryClasses, "Cartesian stencil BC class outside finite palette");
            DNDS_check_throw_info(!face.self || (face.role == CartesianFaceRole::Interior && face.neighborLevel == 0 && face.patchLevel == 0),
                                  "Cartesian self image requires a whole interior patch of the same level");
            unsigned patch = 0, tangent = 0;
            for (int axis = 0; axis < 3; ++axis)
            {
                if (axis >= dim)
                {
                    DNDS_check_throw_info(face.patchCenter[axis] == 0 && face.neighborCenter[axis] == 0, "Cartesian stencil leaves its dimension");
                    continue;
                }
                if (axis == face.axis)
                    DNDS_check_throw_info(face.patchCenter[axis] == 2 * face.side, "Cartesian patch is not on its cell side");
                else
                {
                    DNDS_check_throw_info(face.patchLevel ? std::abs(int(face.patchCenter[axis])) == 1 : face.patchCenter[axis] == 0,
                                          "invalid Cartesian tangential patch position");
                    if (face.patchCenter[axis] > 0)
                        patch |= 1u << tangent;
                    ++tangent;
                }
            }
            if (face.role == CartesianFaceRole::DomainBoundary)
                DNDS_check_throw_info(face.patchLevel == 0 && face.neighborLevel == 0 &&
                                          face.neighborCenter == (std::array<int8_t, 3>{}),
                                      "domain boundary has neighbor geometry");
            else
            {
                DNDS_check_throw_info(face.neighborLevel >= -1 && face.neighborLevel <= 1 &&
                                          face.patchLevel == (face.neighborLevel == 1),
                                      "Cartesian face violates 2:1 balance");
                for (int axis = 0; axis < dim; ++axis)
                    if (axis == face.axis)
                        DNDS_check_throw_info(face.neighborCenter[axis] == face.side * (face.neighborLevel == 1 ? 3 : face.neighborLevel == 0 ? 4
                                                                                                                                              : 6),
                                              "Cartesian neighbor has incorrect normal offset");
                    else
                        DNDS_check_throw_info(face.neighborLevel == -1 ? std::abs(int(face.neighborCenter[axis])) == 2 : face.neighborCenter[axis] == face.patchCenter[axis], "Cartesian neighbor has incorrect tangent offset");
            }
            return face.patchLevel ? 1u << patch : (1u << PatchesPerSide) - 1;
        }

        /// Checked CPU setup; complete sides, exact 2:1 geometry and BC classes.
        /// This verifies local face geometry, not global tree realizability or
        /// the completeness of a wider reconstruction stencil.
        void Validate(unsigned boundaryClasses) const
        {
            DNDS_check_throw_info(size <= Capacity && boundaryClasses <= MaxBoundaryClasses, "invalid Cartesian stencil extent/palette");
            std::array<unsigned, 2 * dim> coverage{};
            const unsigned full = (1u << PatchesPerSide) - 1;
            for (unsigned row = 0; row < size; ++row)
            {
                const auto &face = faces[row];
                const unsigned mask = ValidateFace(face, boundaryClasses);
                auto &sideCoverage = coverage[2 * face.axis + (face.side > 0)];
                DNDS_check_throw_info(!(sideCoverage & mask), "duplicate or overlapping Cartesian face patches");
                sideCoverage |= mask;
            }
            for (auto side : coverage)
                DNDS_check_throw_info(side == full, "Cartesian stencil has incomplete face coverage");
        }

        static CartesianStencilSignature FromFaces(const CartesianStencilFace *input, size_t count, unsigned boundaryClasses)
        {
            DNDS_check_throw_info(count <= Capacity && (input || !count), "invalid Cartesian stencil input extent");
            CartesianStencilSignature result;
            result.size = uint8_t(count);
            for (size_t row = 0; row < count; ++row)
                result.faces[row] = input[row];
            result.Validate(boundaryClasses);
            std::sort(result.faces.begin(), result.faces.begin() + result.size);
            return result;
        }

        /// Integer-only adapter for nonperiodic retained Geom keys.
        static CartesianStencilFace FaceFromKeys(const Geom::DyadicTree::DyadicNodeKey<dim> &cell,
                                                 const Geom::Cartesian::FaceKey<dim> &patch,
                                                 const std::optional<Geom::DyadicTree::DyadicNodeKey<dim>> &neighbor,
                                                 CartesianFaceRole role, uint8_t boundaryClass, unsigned height)
        {
            return FaceFromImages(cell, patch, neighbor, role, boundaryClass, height, {}, {}, false);
        }

        /// Translate bounded material keys into the receiver's local support.
        /// Signed image offsets preserve exact lattice arithmetic without
        /// creating invalid out-of-root DyadicNodeKeys.
        static CartesianStencilFace FaceFromImages(const Geom::DyadicTree::DyadicNodeKey<dim> &cell,
                                                   const Geom::Cartesian::FaceKey<dim> &patch,
                                                   const std::optional<Geom::DyadicTree::DyadicNodeKey<dim>> &neighbor,
                                                   CartesianFaceRole role, uint8_t boundaryClass, unsigned height,
                                                   const std::array<int, dim> &neighborImage,
                                                   const std::array<int, dim> &faceImage, bool self)
        {
            const Geom::DyadicTree::DyadicTopology<dim> topology(height);
            const auto width = int64_t(topology.Side(cell));
            DNDS_check_throw_info(patch.axis < dim && patch.level <= height &&
                                      (patch.level == cell.level || patch.level == cell.level + 1),
                                  "invalid Cartesian face key for cell");
            const int64_t patchWidth = int64_t(1) << (height - patch.level);
            CartesianStencilFace result;
            result.axis = patch.axis;
            result.patchLevel = uint8_t(patch.level - cell.level);
            result.role = role;
            result.boundaryClass = boundaryClass;
            result.self = self;
            DNDS_check_throw_info(bool(neighbor) == (role != CartesianFaceRole::DomainBoundary), "Cartesian face role/neighbor mismatch");
            DNDS_check_throw_info(!self || (neighbor && *neighbor == cell && neighborImage[patch.axis] != 0),
                                  "Cartesian self face requires a translated image of its material cell");
            int64_t neighborWidth = 0;
            if (neighbor)
            {
                neighborWidth = int64_t(topology.Side(*neighbor));
                const int difference = int(neighbor->level) - int(cell.level);
                DNDS_check_throw_info(difference >= -1 && difference <= 1, "Cartesian neighbor violates 2:1 balance");
                result.neighborLevel = int8_t(difference);
                DNDS_check_throw_info(patch.level == std::max(cell.level, neighbor->level), "Cartesian patch level differs from its parents");
            }
            for (int axis = 0; axis < dim; ++axis)
            {
                DNDS_check_throw_info(neighborImage[axis] >= -1 && neighborImage[axis] <= 1 && faceImage[axis] >= -1 && faceImage[axis] <= 1 &&
                                          (axis == patch.axis || (!neighborImage[axis] && !faceImage[axis])) &&
                                          (neighbor || (!neighborImage[axis] && !faceImage[axis])),
                                      "invalid Cartesian face image offset");
                const int64_t extent = int64_t(topology.LatticeSize());
                const int64_t center = 2 * int64_t(cell.anchor[axis]) + width;
                const int64_t faceCenter = 2 * (int64_t(patch.anchor[axis]) + int64_t(faceImage[axis]) * extent) + (axis == patch.axis ? 0 : patchWidth);
                const int64_t offset = 2 * (faceCenter - center);
                DNDS_check_throw_info(offset % width == 0 && offset / width >= -2 && offset / width <= 2,
                                      "Cartesian patch outside cell reference box");
                result.patchCenter[axis] = int8_t(offset / width);
                if (neighbor)
                {
                    const int64_t delta = 2 * (2 * (int64_t(neighbor->anchor[axis]) + int64_t(neighborImage[axis]) * extent) + neighborWidth - center);
                    DNDS_check_throw_info(delta % width == 0 && delta / width >= -6 && delta / width <= 6,
                                          "Cartesian neighbor outside local face support");
                    result.neighborCenter[axis] = int8_t(delta / width);
                }
            }
            DNDS_check_throw_info(std::abs(int(result.patchCenter[patch.axis])) == 2, "Cartesian patch not on cell boundary");
            result.side = result.patchCenter[patch.axis] > 0 ? 1 : -1;
            if (!neighbor)
                DNDS_check_throw_info(patch.anchor[patch.axis] == 0 || patch.anchor[patch.axis] == topology.LatticeSize(),
                                      "unpaired Cartesian face is not a root boundary");
            (void)ValidateFace(result, MaxBoundaryClasses);
            return result;
        }

        CartesianStencilSignature Transformed(const CartesianAxisSymmetry<dim> &symmetry, unsigned boundaryClasses) const
        {
            Validate(boundaryClasses);
            symmetry.Validate();
            CartesianStencilSignature result = *this;
            for (unsigned row = 0; row < size; ++row)
            {
                auto &target = result.faces[row];
                const auto &source = faces[row];
                target.patchCenter = symmetry.Apply(source.patchCenter);
                target.neighborCenter = symmetry.Apply(source.neighborCenter);
                for (int axis = 0; axis < dim; ++axis)
                    if (symmetry.source[axis] == source.axis)
                    {
                        target.axis = uint8_t(axis);
                        target.side = int8_t(symmetry.sign[axis] * source.side);
                    }
            }
            std::sort(result.faces.begin(), result.faces.begin() + size);
            return result;
        }
    };

    template <int dim>
    struct CartesianCanonicalStencil
    {
        CartesianStencilSignature<dim> signature;
        CartesianAxisSymmetry<dim> toCanonical;
    };

    /// Run once for each distinct raw signature during shared bank preparation,
    /// not 8/48 times per cell in numerical kernels. Equal-key ties use the first
    /// deterministic group element; a stencil stabilizer need not be trivial.
    template <int dim>
    CartesianCanonicalStencil<dim> CanonicalizeCartesianStencil(const CartesianStencilSignature<dim> &input, unsigned boundaryClasses)
    {
        input.Validate(boundaryClasses);
        const auto group = CartesianAxisSymmetry<dim>::All();
        CartesianCanonicalStencil<dim> result{input.Transformed(group.front(), boundaryClasses), group.front()};
        for (size_t entry = 1; entry < group.size(); ++entry)
        {
            auto candidate = input.Transformed(group[entry], boundaryClasses);
            if (candidate < result.signature)
                result = {std::move(candidate), group[entry]};
        }
        return result;
    }

    /// p_original(x) = p_canonical(Q*x). Includes constant mode zero; arrays
    /// use existing canonical total-degree Taylor order. Scalar equation fields
    /// are independent of this spatial map; physical vector components are not
    /// rotated here. Ordinary cube zero-mean modes obey the same signed map.
    struct CartesianTaylorModeMap
    {
        std::array<uint8_t, 20> target{};
        std::array<int8_t, 20> sign{};
        uint8_t size = 0;

        template <class Scalar>
        DNDS_DEVICE_CALLABLE std::array<Scalar, 20> ToCanonical(const std::array<Scalar, 20> &original) const
        {
            std::array<Scalar, 20> result{};
            for (int mode = 0; mode < size; ++mode)
                result[target[mode]] = Scalar(sign[mode]) * original[mode];
            return result;
        }
        template <class Scalar>
        DNDS_DEVICE_CALLABLE std::array<Scalar, 20> ToOriginal(const std::array<Scalar, 20> &canonical) const
        {
            std::array<Scalar, 20> result{};
            for (int mode = 0; mode < size; ++mode)
                result[mode] = Scalar(sign[mode]) * canonical[target[mode]];
            return result;
        }
    };

    template <int dim>
    CartesianTaylorModeMap MakeCartesianTaylorModeMap(const CartesianAxisSymmetry<dim> &symmetry, int degree)
    {
        symmetry.Validate();
        DNDS_check_throw_info(degree >= 1 && degree <= 3, "Cartesian mode maps require degree one through three");
        const TaylorBasis basis(dim, degree);
        CartesianTaylorModeMap result;
        result.size = uint8_t(basis.Size());
        for (int mode = 0; mode < basis.Size(); ++mode)
        {
            const auto &alpha = basis.MultiIndex(mode);
            std::array<int, 3> transformed{};
            int sign = 1;
            for (int axis = 0; axis < dim; ++axis)
            {
                transformed[axis] = alpha[symmetry.source[axis]];
                if (transformed[axis] % 2)
                    sign *= symmetry.sign[axis];
            }
            int target = 0;
            while (target < basis.Size() && basis.MultiIndex(target) != transformed)
                ++target;
            DNDS_check_throw_info(target < basis.Size(), "canonical Taylor order is not closed under axis symmetry");
            result.target[mode] = uint8_t(target);
            result.sign[mode] = int8_t(sign);
        }
        return result;
    }
}
