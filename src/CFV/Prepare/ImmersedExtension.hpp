#pragma once

#include "Geom/Cartesian/ImmersedSurface.hpp"

namespace DNDS::CFV
{
    /// Stationary Cartesian coordinates. A zero targetSide requests a
    /// point trace. A positive one requests the mean on a full square/cube.
    struct ImmersedSite
    {
        Geom::Cartesian::WallIntercept wall;
        Geom::tPoint target = Geom::tPoint::Zero();
        real scale = 0, targetSide = 0;
        Geom::tPoint velocity = Geom::tPoint::Zero(), acceleration = Geom::tPoint::Zero();
    };

    struct ImmersedValue
    {
        Geom::tPoint velocity = Geom::tPoint::Zero();
        real pressure = 0, wallPressure = 0;
        /// Rows are velocity components, columns physical derivatives at b.
        Geom::tGPoint wallGradient = Geom::tGPoint::Zero();
        Geom::tPoint laplacian = Geom::tPoint::Zero();
    };

    struct ImmersedFitCounters
    {
        index sites = 0, uniqueDonors = 0, remoteDonors = 0;
        real worstCondition = 0, maximumAmplification = 0;
    };

    /// One-sided constant-density velocity/kinematic-pressure extension.
    /// Prepare collectively for one mask, pose and site order. Apply is
    /// collective even on ranks with no targets. No solid DOF is read.
    class ImmersedExtension
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit ImmersedExtension(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static constexpr real SupportRadius = 4;
        template <int dim>
        static ImmersedExtension Prepare(const Geom::Cartesian::CartesianCellSpace<dim> &space,
                                         const Geom::Cartesian::CellActivity &active,
                                         const std::vector<ImmersedSite> &sites);
        const ImmersedFitCounters &Counters() const;
        /// Input is dense owned [u,v,w,p]. Recompute dependent values from
        /// the current iterate, including pressure's acceleration/viscous term.
        std::vector<ImmersedValue> Apply(const Runtime::Array<real> &owned, real kinematicViscosity) const;
        /// Extend Eulerian velocity rates to a missing full box. Pass the
        /// matching state fits from Apply, including their wall gradients.
        /// The fourth slot is an ACM constraint, never a pressure derivative.
        std::vector<Geom::tPoint> ApplyMomentumRate(const Runtime::Array<real> &ownedRate,
                                                    const std::vector<ImmersedValue> &state) const;
    };
}
