#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "CFV/Detail/CartesianOperatorPreparation.hpp"

namespace DNDS::CFV::Detail
{
    class ParentColumns;
    /// One control schedule for Cartesian templates, unstructured FV
    /// gradients and variational reconstruction, including imported rows.
    class ReconstructionPreparation
    {
        struct Member;

    public:
        struct Input
        {
            const FiniteVolumePlan &metrics;
            const ReconstructionSettings &settings;
            ReconstructionCapabilities capabilities;
            Diagnostics::SetupProgress progress;
            bool packRawMatricesOnHost = false;
            OptionalRef<DerivedDataTransfer> rebuild;                           ///< Transition for a rebuild or an eligible numeric import.
            OptionalRef<real> seconds = nullptr;                                ///< Local setup only, excluding shared communication.
            OptionalRef<const VariationalReconstructionPlan> migrationSource{}; ///< Supplied only for Migrate.
        };
        using GradientInput = CartesianOperatorPreparation::Input;
        struct Operators
        {
            std::optional<GradientPlan> gradient;
            std::optional<VariationalReconstructionPlan> reconstruction;
        };

        /// Supply both tables in placement order on every control rank.
        /// Unstructured slots may request either operator or both on the same
        /// metrics. A Cartesian gradient optionally carries a shared VR request
        /// in its vr member. Leave both entries empty on nonmembers. Borrowed
        /// metrics, controls, migration sources and timers live through return.
        static std::vector<Operators> BuildOperators(
            const MPIInfo &control, const std::vector<std::optional<Input>> &sweeps,
            const std::vector<std::optional<GradientInput>> &gradients);

        /// Local registration shared by the standalone redistribution adapter
        /// and the placement-wide build. Keep the payload alive through exchange.
        static std::unique_ptr<ReconstructionMigration> PrepareMigration(const Input &, ParentColumns &);
        /// Already admitted metric slots in placement order. Nonmembers and
        /// domains without unstructured VR leave a slot empty. Inputs stay alive
        /// until return. Published plans include complete global diagnostics.
        static std::vector<std::optional<VariationalReconstructionPlan>> Build(
            const MPIInfo &control, const std::vector<std::optional<Input>> &slots);
    };
}
