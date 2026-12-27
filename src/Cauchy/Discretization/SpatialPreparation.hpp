#pragma once

#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include <string>

namespace DNDS::Cauchy
{
    /// Controller for independent spatial plans. A slot names an admitted
    /// domain, on every control rank in the same order. Only nonmembers
    /// omit an input. Empty owners must still declare every physical field.
    /// Results retain the plans and bindings after the input views expire.
    class SpatialPreparation final
    {
    public:
        struct Halo
        {
            const FiniteVolume &plan;
            CFV::FVField &field;
            std::string channel = "cauchy-field";
        };
        struct Reconstruction
        {
            const FiniteVolume &plan;
            EquationDofs &state;
        };
        struct Input
        {
            const FiniteVolume &plan;
            EquationDofs &state;
            std::optional<Physics::Chemistry::ChemicalWorkerPool> workers{};
            FiniteVolume::WorkspaceOptions options = FiniteVolume::WorkspaceOptions();
            /// The endpoint controller can sample accepted means while a
            /// trial still owns the terminal spatial publication.
            OptionalRef<const EquationDofs> accepted{};
        };
        struct Result
        {
            std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction;
            std::shared_ptr<FiniteVolume::Workspace> workspace;
        };

        /// Compile the existing cell routes, using the plan's precise
        /// transport and safety policy. No field payload is posted.
        static std::vector<std::vector<Runtime::TransferBinding>> BindHalos(
            const MPIInfo &control, const std::vector<std::vector<Halo>> &slots);
        /// Allocate and prepare detached coefficients for checkpoint and
        /// stage work which reuses an already bound numerical workspace.
        static std::vector<std::shared_ptr<FiniteVolume::ReconstructionState>> Reconstruct(
            const MPIInfo &control, const std::vector<std::optional<Reconstruction>> &slots);
        /// Admit equation and workspace settings together, then prepare
        /// all spatial halos in one round before exposing any result. VR
        /// sweep checks contribute local sums to the shared SpatialBatch.
        static std::vector<Result> Build(const MPIInfo &control, const std::vector<std::optional<Input>> &inputs);
        /// Only a direct FV caller needs its own norm collective. All ranks
        /// must supply matching workspaces, as for their compiled halos.
        /// Repeated use of the same workspace reuses the resident binding.
        static void BindStandaloneNorm(FiniteVolume::Workspace &);
        static std::vector<std::shared_ptr<FiniteVolume::MeanWorkspace>> BuildMeanWorkspaces(
            const MPIInfo &control, const std::vector<std::optional<Input>> &inputs);

        /// Local allocation and attachment for a standalone physical-time
        /// gradient. The caller inserts BindHalos between these operations.
        static bool UsesMeanGradientHalo(const FiniteVolume &);
        static void CollectMeanHalos(const FiniteVolume &, EquationDofs &, MeanGradients &, std::vector<Halo> &);
        static void InstallMeanHalos(MeanGradients &, std::vector<Runtime::TransferBinding>);

    private:
        friend class FiniteVolume;
        enum class Parts
        {
            Full,
            Mean,
            Workspace,
            Reconstruction
        };
        struct WallSetup
        {
            const std::vector<std::optional<Input>> &inputs;
            std::vector<Result> &results;
        };
        /// Cell fields and fitted or immersed wall payloads share a single
        /// admission. The wall payloads follow the cell fields in each slot.
        static std::vector<std::vector<Runtime::TransferBinding>> CompileHalos(
            const MPIInfo &control, const std::vector<std::vector<Halo>> &slots, std::optional<WallSetup> walls);
        static std::vector<Result> Prepare(const MPIInfo &, const std::vector<std::optional<Input>> &, Parts);
        static std::string WorkspaceControls(const Input &, bool meanOnly);
        static void CollectWorkspaceHalos(const FiniteVolume &, FiniteVolume::Workspace &, std::vector<Halo> &);
        static void InstallWorkspaceHalos(FiniteVolume::Workspace &, std::vector<Runtime::TransferBinding>);
    };
}
