#pragma once

#include "Geom/Cartesian/ImmersedSurface.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include <utility>

namespace DNDS::Runtime
{
    class PayloadPlan;
}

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

    /// Optional contiguous site ranges for observers that share a fit plan.
    /// Input ends are local exclusive offsets, including repeated offsets for
    /// empty ranges. Output counters retain an independent donor set per range.
    struct ImmersedFitGroups
    {
        std::vector<size_t> ends;
        std::vector<ImmersedFitCounters> counters;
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
                                         const std::vector<ImmersedSite> &sites,
                                         const Geom::Cartesian::CartesianCellNumbering *numbering = nullptr,
                                         ImmersedFitGroups *groups = nullptr);
        const ImmersedFitCounters &Counters() const;
        /// Each donor slot refers to one row of this immutable route.
        const Runtime::PayloadPlan &DonorPlan() const;
        /// Pure local fits from rows already received in DonorPlan order.
        std::vector<ImmersedValue> ApplyReady(const Runtime::Array<real> &values, real kinematicViscosity) const;
        std::vector<Geom::tPoint> ApplyMomentumRateReady(const Runtime::Array<real> &values,
                                                         const std::vector<ImmersedValue> &state) const;
        /// Input is dense owned [u,v,w,p]. Recompute dependent values from
        /// the current iterate, including pressure's acceleration/viscous term.
        std::vector<ImmersedValue> Apply(const Runtime::Array<real> &owned, real kinematicViscosity) const;
        /// Exchange both inputs together. The momentum fit consumes the
        /// gradient of this same state after the donor rows have arrived.
        std::pair<std::vector<ImmersedValue>, std::vector<Geom::tPoint>> ApplyWithMomentumRate(
            const Runtime::Array<real> &owned, const Runtime::Array<real> &ownedRate, real kinematicViscosity) const;
        /// Extend Eulerian velocity rates to a missing full box. Pass the
        /// matching state fits from Apply, including their wall gradients.
        /// The fourth slot is an ACM constraint, never a pressure derivative.
        std::vector<Geom::tPoint> ApplyMomentumRate(const Runtime::Array<real> &ownedRate,
                                                    const std::vector<ImmersedValue> &state) const;
    };
}
