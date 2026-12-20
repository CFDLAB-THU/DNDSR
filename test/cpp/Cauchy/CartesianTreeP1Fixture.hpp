#pragma once

#include "CartesianTreeCellFixture.hpp"

namespace CartesianTreeP1Test
{
    using namespace CartesianTreeCellTest;

    enum class Profile
    {
        Smooth,
        Affine,
        Couette,
        Jump,
        Rest
    };
    struct Mode
    {
        std::string gradient = "leastSquares", limiter = "none";
        bool characteristics = false, compact = false, positivity = false;
        bool viscous = false, polynomialViscosity = false, noSlip = false;
    };
    struct Record
    {
        std::vector<Matrix> residual, gradient;
        std::vector<std::pair<I, double>> positivity;
        std::vector<I> characteristicFallbacks;
    };

    /// Finer independent geometry for an interior oracle. The usual small
    /// fixture remains the real-unstructured paired and wall-ownership test.
    template <int dim>
    struct InteriorFixture
    {
        T::CartesianCellSpace<dim> space;
        T::CartesianSolidMask<dim> mask;
        Geometry geometry;
        InteriorFixture(bool adaptive, bool rotated, D::SfcOrdering order)
            : space(Build(adaptive, rotated, order)), mask(Fixture<dim>::BuildMask(space, Solid::None, 0)),
              geometry(Fixture<dim>::BuildGeometry(space, Solid::None, 0)) {}
        static T::CartesianCellSpace<dim> Build(bool adaptive, bool rotated, D::SfcOrdering order)
        {
            const auto base = Fixture<dim>::BuildSpace(false, rotated, false, adaptive ? 2 : 3, order, false);
            if (!adaptive)
                return base;
            const auto &tree = base.Mesh().Topology();
            std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
            for (I row = 0; row < tree.OwnedCount(); ++row)
                refine[size_t(row)] = tree.OwnedNode(row).anchor[0] < 16;
            const auto refined = tree.RefineOwned(refine).Balance(5);
            return T::CartesianCellSpace<dim>::Build(T::CartesianTreeMesh<dim>::Build(
                refined, base.Mesh().Root(), nullptr, base.Mesh().BoundaryZones()));
        }
    };

    Matrix AffineDerivative(int dim, bool acm, int pass);
    Eigen::VectorXd Sample(const Geometry &, I cell, bool acm, Profile, int pass);
    C::DomainSettings P1Settings(const Geometry &, bool acm, Mode);
    Record Run(const C::PreparedDomainGeometry &, const Geometry &, C::DomainSettings,
               bool acm, int backend, Profile profile = Profile::Smooth, bool meanGradients = false, bool derivedCache = false);
    Geometry StoredGeometry(const C::FiniteVolume &, const Geometry &);
    void Compare(const Record &, const Record &, double tolerance = 3e-10);
    void CompareActive(const Record &tree, const Record &stored, const Geometry &, const Geometry &, double tolerance = 3e-10);
    void CheckAffineGradients(const Record &, const Geometry &, bool acm, bool requireTransition);
    void CheckAffineResidual(const Record &, const Geometry &, bool acm);
    void CheckCouette(const Record &viscous, const Record &inviscid, const Geometry &, bool acm);
}
