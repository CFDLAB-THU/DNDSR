#pragma once

#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/OptionalRef.hpp"

#include "Geom/Cartesian/ImmersedSurface.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Geometry-only input for a sampled, oriented immersed body. The caller
    /// owns the surfaces and provides physical poses and conservative travel.
    struct ImmersedGeometryBody
    {
        OptionalRef<const ImmersedSurface> surface;
        RigidPose pose;
    };

    struct ImmersedGeometryPhase
    {
        /// Index into the body catalog, or -1 for a fluid center.
        std::vector<int> owner;
    };

    /// One classification transaction on a candidate tree. Independent
    /// samples and bodies submit their imported point queries together.
    /// The ordered catalog and poses must agree on all tree ranks.
    class ImmersedClassification
    {
        struct Imported;

    public:
        template <int dim>
        static std::vector<ImmersedGeometryPhase> Run(
            const CartesianCellSpace<dim> &space,
            const std::vector<std::vector<ImmersedGeometryBody>> &samples,
            const std::vector<real> &travel, real support);
    };

    template <int dim>
    ImmersedGeometryPhase ClassifyImmersedGeometry(const CartesianCellSpace<dim> &space,
                                                   const std::vector<ImmersedGeometryBody> &bodies,
                                                   real travel, real support)
    {
        auto phases = ImmersedClassification::Run(space, {bodies}, {travel}, support);
        return std::move(phases.front());
    }

    template <int dim>
    CartesianSolidMask<dim> PrepareImmersedGeometryMask(const CartesianCellSpace<dim> &space,
                                                        const std::vector<ImmersedGeometryBody> &bodies,
                                                        const ImmersedGeometryPhase &phase,
                                                        SolidGuardSettings guards)
    {
        std::vector<SolidCellRecord> records(phase.owner.size());
        OMP::ForSetupRows(0, index(records.size()), [&](index i)
                          {
            if (phase.owner[i] >= 0)
            {
                const auto &body = *bodies.at(size_t(phase.owner[i])).surface;
                records[i] = {body.Body(), body.Zone(), SolidCellKind::Hole};
            } });
        return CartesianSolidMask<dim>::PrepareImmersed(space, records, std::move(guards));
    }

    /// Geometry publication for an ordered set of poses on one candidate tree.
    /// Each sample retains its own center activity; support is their union.
    /// Surfaces are borrowed from the stationary material catalog and must
    /// outlive this preparation object. All participants construct it together.
    template <int dim>
    class ImmersedGeometry
    {
        CartesianCellSpace<dim> _space;
        std::vector<std::vector<ImmersedGeometryBody>> _bodies;
        std::vector<ImmersedGeometryPhase> _phases;
        std::vector<std::vector<uint8_t>> _activity;
        std::vector<uint8_t> _support;

    public:
        ImmersedGeometry(CartesianCellSpace<dim> space,
                         std::vector<std::vector<ImmersedGeometryBody>> bodies,
                         const std::vector<real> &travel, real supportRadius)
            : _space(std::move(space)), _bodies(std::move(bodies)),
              _support(size_t(_space.Mesh().Topology().OwnedCount()), 0)
        {
            _phases = ImmersedClassification::Run(_space, _bodies, travel, supportRadius);
            for (const auto &phase : _phases)
            {
                _activity.emplace_back(_support.size(), 0);
                OMP::ForRows(0, index(_support.size()), [&](index leaf)
                             {
                    _activity.back()[leaf] = phase.owner[leaf] < 0;
                    _support[leaf] |= _activity.back()[leaf]; });
            }
        }

        size_t Samples() const { return _phases.size(); }
        const ImmersedGeometryPhase &Phase(size_t sample) const { return _phases.at(sample); }
        const std::vector<uint8_t> &Activity(size_t sample) const { return _activity.at(sample); }
        const std::vector<uint8_t> &Support() const { return _support; }
        /// Collective publication; callers retain the returned immutable map
        /// for the entire interval and all stage operators.
        CartesianCellNumbering BuildNumbering() const
        {
            return CartesianCellNumbering::Build(_space.Cells(), _support);
        }
        CartesianSolidMask<dim> Mask(size_t sample, SolidGuardSettings guards) const
        {
            return PrepareImmersedGeometryMask(_space, _bodies.at(sample), _phases.at(sample), std::move(guards));
        }
    };

}
