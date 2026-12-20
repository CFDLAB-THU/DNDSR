#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "CFV/Math/CartesianStencilTemplate.hpp"
#include <set>

namespace M = DNDS::CFV::Math;
namespace G = DNDS::Geom;

namespace
{
    template <int dim>
    struct StencilFixture
    {
        using Node = G::DyadicTree::DyadicNodeKey<dim>;
        struct Patch
        {
            G::Cartesian::FaceKey<dim> face;
            std::optional<Node> neighbor;
            M::CartesianFaceRole role = M::CartesianFaceRole::Interior;
            uint8_t boundaryClass = 0;
        };
        static constexpr unsigned Height = 6;
        Node cell;
        std::vector<Patch> patches;

        explicit StencilFixture(int refinement)
        {
            cell.anchor.fill(16);
            cell.level = 3;
            for (int axis = 0; axis < dim; ++axis)
                for (int side : {-1, 1})
                {
                    const bool fine = refinement > 0 && axis == 0 && side == 1;
                    const bool coarse = refinement < 0 && axis == 1 && side == -1;
                    const unsigned count = fine ? (1u << (dim - 1)) : 1;
                    for (unsigned piece = 0; piece < count; ++piece)
                    {
                        Patch entry;
                        entry.face = {cell.anchor, uint8_t(fine ? 4 : 3), uint8_t(axis)};
                        entry.face.anchor[axis] += side > 0 ? 8 : 0;
                        Node other = cell;
                        other.level = uint8_t(fine ? 4 : coarse ? 2
                                                                : 3);
                        other.anchor[axis] = uint32_t(int(cell.anchor[axis]) + (side > 0 ? 8 : coarse ? -16
                                                                                           : fine     ? -4
                                                                                                      : -8));
                        unsigned bit = 0;
                        for (int tangent = 0; tangent < dim; ++tangent)
                            if (tangent != axis)
                            {
                                const unsigned offset = fine && (piece & (1u << bit)) ? 4 : 0;
                                other.anchor[tangent] += offset;
                                entry.face.anchor[tangent] += offset;
                                ++bit;
                            }
                        entry.neighbor = other;
                        if ((fine && piece < 2) || (axis == 1 && side == 1))
                        {
                            entry.role = M::CartesianFaceRole::PhysicalSolid;
                            entry.boundaryClass = uint8_t(fine ? 3 + piece : 2);
                        }
                        patches.push_back(entry);
                    }
                }
        }

        auto Signature() const
        {
            using Signature = M::CartesianStencilSignature<dim>;
            std::vector<M::CartesianStencilFace> faces;
            for (const auto &patch : patches)
                faces.push_back(Signature::FaceFromKeys(cell, patch.face, patch.neighbor, patch.role, patch.boundaryClass, Height));
            return Signature::FromFaces(faces.data(), faces.size(), 7);
        }

        /// Independent action on absolute integer boxes/patches, rather than
        /// transforming the production relative-coordinate signature.
        StencilFixture Mapped(const M::CartesianAxisSymmetry<dim> &map) const
        {
            auto result = *this;
            auto node = [&](const Node &source)
            {
                Node target = source;
                const uint32_t width = 1u << (Height - source.level);
                for (int axis = 0; axis < dim; ++axis)
                    target.anchor[axis] = map.sign[axis] > 0 ? source.anchor[map.source[axis]] : (1u << Height) - source.anchor[map.source[axis]] - width;
                return target;
            };
            result.cell = node(cell);
            for (size_t row = 0; row < patches.size(); ++row)
            {
                const auto &source = patches[row];
                auto &target = result.patches[row];
                const uint32_t width = 1u << (Height - source.face.level);
                for (int axis = 0; axis < dim; ++axis)
                {
                    const bool normal = map.source[axis] == source.face.axis;
                    if (normal)
                        target.face.axis = uint8_t(axis);
                    target.face.anchor[axis] = map.sign[axis] > 0 ? source.face.anchor[map.source[axis]] : (1u << Height) - source.face.anchor[map.source[axis]] - (normal ? 0 : width);
                }
                if (source.neighbor)
                    target.neighbor = node(*source.neighbor);
            }
            return result;
        }
    };

    template <int dim>
    void CheckSignatures()
    {
        const auto group = M::CartesianAxisSymmetry<dim>::All();
        CHECK(group.size() == (dim == 2 ? 8 : 48));
        std::set<std::pair<std::array<uint8_t, dim>, std::array<int8_t, dim>>> unique;
        for (const auto &symmetry : group)
        {
            CHECK_NOTHROW(symmetry.Validate());
            CHECK(unique.insert({symmetry.source, symmetry.sign}).second);
            const std::array<int, 3> point{3, -7, dim == 3 ? 11 : 0};
            CHECK(symmetry.Inverse().Apply(symmetry.Apply(point)) == point);
        }
        for (int refinement : {-1, 0, 1})
        {
            const StencilFixture<dim> fixture(refinement);
            const auto raw = fixture.Signature();
            const auto canonical = M::CanonicalizeCartesianStencil(raw, 7);
            CHECK(raw.Transformed(canonical.toCanonical, 7) == canonical.signature);
            for (const auto &symmetry : group)
            {
                const auto independentlyMapped = fixture.Mapped(symmetry).Signature();
                CHECK(independentlyMapped == raw.Transformed(symmetry, 7));
                CHECK(M::CanonicalizeCartesianStencil(independentlyMapped, 7).signature == canonical.signature);
                CHECK(independentlyMapped.Transformed(symmetry.Inverse(), 7) == raw);
            }
        }
        const auto uniform = StencilFixture<dim>(0).Signature();
        const auto coarse = StencilFixture<dim>(-1).Signature();
        auto fine = StencilFixture<dim>(1).Signature();
        CHECK_FALSE(M::CanonicalizeCartesianStencil(uniform, 7).signature == M::CanonicalizeCartesianStencil(coarse, 7).signature);
        CHECK_FALSE(M::CanonicalizeCartesianStencil(uniform, 7).signature == M::CanonicalizeCartesianStencil(fine, 7).signature);
        CHECK(fine.size == 2 * dim - 1 + (1u << (dim - 1)));
        const auto originalFine = fine;
        for (auto &face : fine.faces)
            if (face.boundaryClass == 3)
                face.boundaryClass = 7;
        CHECK_FALSE(M::CanonicalizeCartesianStencil(originalFine, 7).signature == M::CanonicalizeCartesianStencil(fine, 7).signature);

        // Root pose has no place in the integer signature. The same cell keys
        // may describe different physical geometry without multiplying classes.
        G::Cartesian::CartesianRoot<dim> first, second;
        second.origin.fill(13);
        second.side = 7;
        second.axes[0][0] = second.axes[1][1] = 0;
        second.axes[0][1] = -1;
        second.axes[1][0] = 1;
        CHECK_NOTHROW(second.Validate());
        G::Cartesian::Point<dim> point{};
        point.fill(0.3125);
        CHECK(first.World(point) != second.World(point));
        CHECK(StencilFixture<dim>(1).Signature() == originalFine);
    }

    double Monomial(const std::array<int, 3> &powers, const std::array<double, 3> &point)
    {
        double result = 1;
        for (int axis = 0; axis < 3; ++axis)
            for (int repeat = 0; repeat < powers[axis]; ++repeat)
                result *= point[axis];
        return result;
    }
    double CubeMean(const std::array<int, 3> &powers)
    {
        double result = 1;
        for (int exponent : powers)
        {
            if (exponent % 2)
                return 0;
            result /= exponent + 1;
        }
        return result;
    }
    template <int dim>
    void CheckModes()
    {
        for (int degree = 1; degree <= 3; ++degree)
        {
            const M::TaylorBasis basis(dim, degree);
            for (const auto &symmetry : M::CartesianAxisSymmetry<dim>::All())
            {
                const auto map = M::MakeCartesianTaylorModeMap(symmetry, degree);
                CHECK(map.size == basis.Size());
                const std::array<double, 3> point{0.125, -0.375, dim == 3 ? 0.625 : 0};
                std::array<double, 3> mapped{};
                for (int axis = 0; axis < dim; ++axis)
                    mapped[axis] = symmetry.sign[axis] * point[symmetry.source[axis]];
                for (int source = 0; source < basis.Size(); ++source)
                {
                    std::array<double, 20> coefficients{};
                    coefficients[source] = 1;
                    const auto canonical = map.ToCanonical(coefficients);
                    CHECK(map.ToOriginal(canonical) == coefficients);
                    double polynomial = 0, reconstruction = 0;
                    for (int mode = 0; mode < basis.Size(); ++mode)
                    {
                        polynomial += canonical[mode] * Monomial(basis.MultiIndex(mode), mapped);
                        reconstruction += canonical[mode] * (Monomial(basis.MultiIndex(mode), mapped) - CubeMean(basis.MultiIndex(mode)));
                    }
                    CHECK(polynomial == doctest::Approx(Monomial(basis.MultiIndex(source), point)).epsilon(2e-14));
                    CHECK(reconstruction == doctest::Approx(Monomial(basis.MultiIndex(source), point) - CubeMean(basis.MultiIndex(source))).epsilon(2e-14));
                }
            }
        }
    }
}

TEST_CASE("Cartesian face signatures are invariant under all square/cube symmetries")
{
    CheckSignatures<2>();
    CheckSignatures<3>();
}

TEST_CASE("Cartesian Taylor coefficient maps preserve individual and zero-mean modes")
{
    CheckModes<2>();
    CheckModes<3>();
}

TEST_CASE("Cartesian signatures reject incomplete patches invalid geometry and unbounded palettes")
{
    using Signature = M::CartesianStencilSignature<2>;
    const auto valid = StencilFixture<2>(1).Signature();
    auto invalid = valid;
    --invalid.size;
    CHECK_THROWS(invalid.Validate(7));
    invalid = valid;
    invalid.faces[1] = invalid.faces[0];
    CHECK_THROWS(invalid.Validate(7));
    invalid = valid;
    invalid.faces[0].neighborLevel = 2;
    CHECK_THROWS(invalid.Validate(7));
    invalid = valid;
    invalid.faces[0].neighborCenter[2] = 1;
    CHECK_THROWS(invalid.Validate(7));
    invalid = valid;
    invalid.faces[0].side = 0;
    CHECK_THROWS(invalid.Validate(7));
    invalid = valid;
    invalid.faces[0].boundaryClass = 1;
    CHECK_THROWS(invalid.Validate(7));
    CHECK_THROWS(valid.Validate(256));
    CHECK_THROWS(valid.Validate(1));
    CHECK_THROWS(Signature::FromFaces(nullptr, 1, 7));
    auto symmetry = M::CartesianAxisSymmetry<2>::All().front();
    symmetry.source[1] = 0;
    CHECK_THROWS(symmetry.Validate());
    symmetry = M::CartesianAxisSymmetry<2>::All().front();
    symmetry.sign[0] = 0;
    CHECK_THROWS(symmetry.Validate());
    symmetry = M::CartesianAxisSymmetry<2>::All().front();
    CHECK_THROWS(M::MakeCartesianTaylorModeMap(symmetry, 0));
    CHECK_THROWS(M::MakeCartesianTaylorModeMap(symmetry, 4));

    const G::DyadicTree::DyadicNodeKey<2> root{};
    std::vector<M::CartesianStencilFace> boundaries;
    for (int axis = 0; axis < 2; ++axis)
        for (int side = 0; side < 2; ++side)
        {
            G::Cartesian::FaceKey<2> face{{0, 0}, 0, uint8_t(axis)};
            face.anchor[axis] = side ? 64 : 0;
            boundaries.push_back(Signature::FaceFromKeys(root, face, {}, M::CartesianFaceRole::DomainBoundary, 1, 6));
        }
    CHECK_NOTHROW(Signature::FromFaces(boundaries.data(), boundaries.size(), 1));
    auto internal = StencilFixture<2>(0);
    CHECK_THROWS(Signature::FaceFromKeys(internal.cell, internal.patches[0].face, {}, M::CartesianFaceRole::DomainBoundary, 1, 6));
    auto badNeighbor = *internal.patches[0].neighbor;
    badNeighbor.level = 1;
    badNeighbor.anchor = {0, 0};
    CHECK_THROWS(Signature::FaceFromKeys(internal.cell, internal.patches[0].face, badNeighbor, M::CartesianFaceRole::Interior, 0, 6));
}
