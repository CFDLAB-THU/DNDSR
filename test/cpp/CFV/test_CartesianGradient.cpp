#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianGradientFixture.hpp"
#include "CFV/Plans/CartesianRadialGeometry.hpp"

namespace CartesianGradientTest
{
    R::Device TestDevice() { return R::Device::Host(); }
}
namespace
{
    namespace F = DNDS::CFV;
    namespace T = CartesianFVTest;
    namespace C = T::C;
    namespace D = T::D;
    namespace R = T::R;
    using I = DNDS::index;

    template <int dim>
    C::CartesianTreeMesh<dim> DisplacementMesh(bool periodic, bool largeTranslation)
    {
        const auto context = R::CommunicationContext::Duplicate(MPI_COMM_SELF);
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 6, periodic ? 0 : 1, D::SfcOrdering::Morton);
        if (!periodic)
        {
            std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
            for (I row = 0; row < tree.OwnedCount(); ++row)
                refine[size_t(row)] = tree.OwnedNode(row).anchor[0] == 0;
            tree = tree.RefineOwned(refine).Balance(6);
        }
        C::CartesianRoot<dim> root;
        root.side = 2;
        root.origin.fill(largeTranslation ? 1e12 : 3.25);
        const double angle = .37;
        root.axes[0][0] = std::cos(angle);
        root.axes[0][1] = -std::sin(angle);
        root.axes[1][0] = std::sin(angle);
        root.axes[1][1] = std::cos(angle);
        C::PeriodicAxes<dim> axes;
        if (periodic)
            axes.enabled.fill(true);
        return C::CartesianTreeMesh<dim>::Build(std::move(tree), root, nullptr, {}, axes);
    }

    template <int dim>
    void CheckDisplacements(bool periodic, bool largeTranslation, bool radial)
    {
        const auto owner = DisplacementMesh<dim>(periodic, largeTranslation);
        const auto read = owner.AcquireRead();
        const auto mesh = read.View();
        const auto generic = mesh.Incidence();
        I whole = 0, split = 0, positive = 0, negative = 0, self = 0;
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
        {
            const auto key = mesh.CellKey(cell);
            const double h = mesh.CellSide(cell);
            for (I slot = 0; slot < I(mesh.CellFaces(cell).size()); ++slot)
            {
                const auto face = mesh.CellFaces(cell)[slot];
                const unsigned parent = mesh.FaceParentSlot(cell, slot);
                CHECK(mesh.GetFaceZone(face) == generic.GetFaceZone(face));
                CHECK((parent == 0) == generic.CellIsFaceBack(cell, face, DNDS::rowsize(slot)));
                CHECK(mesh.FaceCells(face)[1 - parent] == generic.CellFaceOther(cell, face, DNDS::rowsize(slot)));
                const auto patch = mesh.IntegrationFaceKey(face);
                // Derive patch and cell centers separately from lattice keys,
                // in normalized root coordinates. The periodic lower-plane
                // representation needs one root period for canonical parent 0.
                std::array<double, dim> local{};
                const double cellHalf = std::ldexp(.5, -int(key.level));
                const double faceHalf = std::ldexp(.5, -int(patch.level));
                for (int axis = 0; axis < dim; ++axis)
                {
                    const double cellCenter = std::ldexp(double(key.anchor[axis]), -int(mesh.height)) + cellHalf;
                    double patchCenter = std::ldexp(double(patch.anchor[axis]), -int(mesh.height));
                    if (axis != patch.axis)
                        patchCenter += faceHalf;
                    if (periodic && axis == patch.axis && patch.anchor[axis] == 0 && parent == 0)
                        patchCenter += 1;
                    local[axis] = mesh.root.side * (patchCenter - cellCenter);
                }
                const bool isSplit = patch.level > key.level;
                whole += !isSplit;
                split += isSplit;
                if (isSplit)
                {
                    for (int axis = 0; axis < dim; ++axis)
                        if (axis != patch.axis)
                        {
                            CHECK(std::abs(local[axis]) == doctest::Approx(h / 4).epsilon(1e-14));
                            positive += local[axis] > 0;
                            negative += local[axis] < 0;
                        }
                }
                else
                {
                    for (int axis = 0; axis < dim; ++axis)
                        if (axis != patch.axis)
                            CHECK(local[axis] == doctest::Approx(0).scale(1));
                }
                CHECK(std::abs(local[patch.axis]) == doctest::Approx(h / 2).epsilon(1e-14));
                const auto displacement = F::CartesianFaceDisplacement<dim>(mesh, cell, face, parent, radial);
                const auto center = mesh.CellCenter(cell);
                for (int world = 0; world < dim; ++world)
                {
                    double expected = 0;
                    for (int axis = 0; axis < dim; ++axis)
                        expected += mesh.root.axes[world][axis] * local[axis];
                    if (radial)
                        for (int axis = 0; axis < dim; ++axis)
                            expected -= h * h / (12 * center[1]) * mesh.root.axes[world][axis] * mesh.root.axes[1][axis];
                    CHECK(displacement[world] == doctest::Approx(expected).epsilon(3e-13).scale(1));
                    if (!largeTranslation && !radial)
                    {
                        const auto point = mesh.FacePointInParent(face, parent, {});
                        CHECK(displacement[world] == doctest::Approx(point[world] - center[world]).epsilon(3e-13).scale(1));
                    }
                }
                if (periodic && mesh.FaceCells(face)[0] == cell && mesh.FaceCells(face)[1] == cell)
                {
                    ++self;
                    const auto reverse = F::CartesianFaceDisplacement<dim>(mesh, cell, face, 1 - parent, false);
                    const auto plain = F::CartesianFaceDisplacement<dim>(mesh, cell, face, parent, false);
                    for (int world = 0; world < dim; ++world)
                        CHECK(plain[world] == doctest::Approx(-reverse[world]).epsilon(3e-13).scale(1));
                }
            }
        }
        REQUIRE(whole > 0);
        if (periodic)
            REQUIRE(self == 2 * dim);
        else
        {
            REQUIRE(split > 0);
            REQUIRE(positive > 0);
            REQUIRE(negative > 0);
        }
    }
}

TEST_CASE("Cartesian face displacement follows local patch geometry under translation rotation periodicity and radial weighting")
{
    CheckDisplacements<2>(false, false, false);
    CheckDisplacements<3>(false, false, false);
    CheckDisplacements<2>(false, true, false);
    CheckDisplacements<3>(false, true, false);
    CheckDisplacements<2>(false, false, true);
    CheckDisplacements<2>(true, false, false);
    CheckDisplacements<3>(true, false, false);
    CheckDisplacements<2>(true, false, true);
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
