#pragma once

#include "Geom/TreeOverset/OversetTransition.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"

namespace DNDS::CFV
{
    /// A collective CPU transfer at one physical pose. Domain numbers are
    /// in Geom order (foregrounds, then background). A Cartesian-only plan
    /// has just domain zero. Integrated quantities use a common physical frame.
    struct MeanTransferCounters
    {
        index copies = 0, restrictions = 0, prolongations = 0;
        index foregroundGains = 0, backgroundGainPieces = 0, backgroundGains = 0;
        index remoteSamples = 0, samples = 0;
        index foregroundLosses = 0, backgroundLossPieces = 0, mixedParents = 0, overlapSlots = 0;
        real coordinateError = 0, closureError = 0;
    };

    /// The same rule must be installed before handoff and used after
    /// repartition. A positive order-two rule reproduces affine means on
    /// affine cells. Higher orders can be selected for Cartesian VR.
    struct TransferQuadrature
    {
        int dimension = 2, order = 2;
        std::vector<Geom::ElementsGeometry::GeometryPoint> Sites(const Geom::TreeOverset::MaterialCell &) const;
    };

    template <int dim>
    class CellAverageTransferPlan
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit CellAverageTransferPlan(std::shared_ptr<const Data> data) : _data(std::move(data)) {}
        static CellAverageTransferPlan Build(const Geom::Cartesian::CartesianTransition<dim> &,
                                             const Geom::TreeOverset::OversetTransition<dim> *,
                                             int order, const std::optional<Geom::EntitySpace> *background,
                                             bool compact, const Geom::Cartesian::CartesianCellNumbering *oldNumbering,
                                             const Geom::Cartesian::CartesianCellNumbering *newNumbering,
                                             const std::optional<Geom::EntitySpace> *nextBackground = nullptr);

    public:
        using Array = Runtime::Array<real>;
        /// Rank-local sampler. Query order is useful for analytic data on
        /// receivers. Donor order evaluates the actual source fields, one
        /// row per DonorQueryCells entry. The controller returns all donor
        /// values in one batch. Neither callback may post communication.
        enum class SampleOrder
        {
            Query,
            Donor
        };
        using Evaluator = std::function<Array(size_t, const Geom::DistributedDonorPointRoute &)>;
        static CellAverageTransferPlan Prepare(const Geom::Cartesian::CartesianTransition<dim> &change, int order = 2)
        {
            return Build(change, nullptr, order, nullptr, false, nullptr, nullptr);
        }
        static CellAverageTransferPlan Prepare(const Geom::TreeOverset::OversetTransition<dim> &change, int order = 2)
        {
            return Build(change.Background(), &change, order, nullptr, false, nullptr, nullptr);
        }
        /// When the BG solver lives on a subgroup, pass its old domain
        /// cell space on members and nullopt on other coupling ranks.
        static CellAverageTransferPlan Prepare(const Geom::TreeOverset::OversetTransition<dim> &change, int order,
                                               const std::optional<Geom::EntitySpace> &background)
        {
            return Build(change.Background(), &change, order, &background, false, nullptr, nullptr);
        }
        /// Numberings are present on BG members and null on absent coupling ranks.
        /// Destination slots outside transition activity are left zero for stage extension.
        static CellAverageTransferPlan Prepare(const Geom::Cartesian::CartesianTransition<dim> &change, int order,
                                               const Geom::Cartesian::CartesianCellNumbering *oldNumbering,
                                               const Geom::Cartesian::CartesianCellNumbering *newNumbering)
        {
            return Build(change, nullptr, order, nullptr, true, oldNumbering, newNumbering);
        }
        static CellAverageTransferPlan Prepare(const Geom::TreeOverset::OversetTransition<dim> &change, int order,
                                               const std::optional<Geom::EntitySpace> &background,
                                               const std::optional<Geom::EntitySpace> &nextBackground,
                                               const Geom::Cartesian::CartesianCellNumbering *oldNumbering,
                                               const Geom::Cartesian::CartesianCellNumbering *newNumbering)
        {
            return Build(change.Background(), &change, order, &background, true, oldNumbering, newNumbering, &nextBackground);
        }
        /// Pass host arrays in source owned order. Absent domains have no
        /// array. Without an evaluator use a bounded constant per source.
        /// Holes are never read; unfilled destination slots are zero.
        using Transform = std::function<void(size_t donor, size_t receiver, real *components)>;
        std::vector<Array> Apply(const std::vector<std::optional<Array>> &source, index width,
                                 const Evaluator &evaluate = {}, const Transform &transform = {}) const;
        /// Check each contribution in receiver coordinates before summation.
        /// A single rejected point discards the entire batch on every rank.
        /// The caller may retry with a constant donor on the same plan.
        using Admit = std::function<bool(size_t receiver, const real *components)>;
        std::optional<std::vector<Array>> TryApply(const std::vector<std::optional<Array>> &source, index width,
                                                   const Evaluator &evaluate, const Transform &transform, const Admit &admit,
                                                   SampleOrder order = SampleOrder::Query) const;
        /// Positive unnormalized volumes for material activation rows only.
        const std::vector<std::pair<index, real>> &MaterialVolumes(size_t domain) const;
        /// Transfer integer labels exactly. All active contributors to a
        /// destination must agree, including mixed parents and activation
        /// donors. Used for pressure component identity, never averaged.
        std::vector<Runtime::Array<index>> TransferLabels(
            const std::vector<std::optional<Runtime::Array<index>>> &source, index width) const;
        const MeanTransferCounters &Counters() const;
        const std::vector<uint8_t> &Active(size_t domain) const;
        const std::vector<uint8_t> &Unchanged(size_t domain) const;
        /// True only for a group-wide owner change without AMR or changed
        /// activity. Warm data on such a plan may be copied without sampling.
        bool SameSupports() const;
        Array CopyCompatible(size_t domain, const std::optional<Array> &source, index width) const;
        struct WarmField
        {
            size_t domain;
            std::optional<Array> source;
            index width;
        };
        /// Domains can have different mode counts and limiter histories.
        /// The field descriptor order is common even on nonmembers.
        std::vector<Array> CopyCompatibleBatch(const std::vector<WarmField> &) const;
    };
    extern template class CellAverageTransferPlan<2>;
    extern template class CellAverageTransferPlan<3>;
}
