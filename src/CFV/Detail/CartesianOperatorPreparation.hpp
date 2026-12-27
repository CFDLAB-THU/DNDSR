#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "CFV/Plans/GradientPlan.hpp"

namespace DNDS::CFV::Detail
{
    class InverseSummaries;
    /// Prepare independent Cartesian gradient and optional VR templates on
    /// already published metrics. Admission and inverse summaries are shared
    /// by all participating meshes, including ranks without local slots.
    class CartesianOperatorPreparation
    {
    public:
        struct VR
        {
            ReconstructionSettings settings;
            ReconstructionCapabilities capabilities;
            bool packRawMatricesOnHost = false;
            OptionalRef<DerivedDataTransfer> rebuild = nullptr; ///< Record the rebuilt shared template palette on a recut.
        };
        struct Input
        {
            const FiniteVolumePlan &metrics;
            GradientMethod method;
            real cutoff;
            LeastSquaresWeights weighting;
            std::vector<int> extrapolatedZones;
            Diagnostics::SetupProgress progress;
            OptionalRef<real> seconds = nullptr; ///< Only local template construction, excluding control decisions.
            std::optional<VR> vr{};
        };
        struct Result
        {
            GradientPlan gradient;
            std::optional<VariationalReconstructionPlan> reconstruction;
        };
        /// Preserve placement order. Supply null entries on logical nonmembers.
        /// Every metric, optional transfer and elapsed counter lives through return.
        static std::vector<std::optional<Result>> Build(const MPIInfo &control, const std::vector<std::optional<Input>> &slots);

    private:
        friend class ReconstructionPreparation;
        friend class DNDS::CFV::GradientPlan;
        friend class DNDS::CFV::VariationalReconstructionPlan;
        // Normalize the exact controls before agreeing them. Standalone and
        // grouped callers share the same local constructors and diagnostics.
        static std::string Describe(Input &);
        static Result AssembleLocal(const Input &, InverseSummaries &, size_t slot);
        static std::string DescribeVR(const FiniteVolumePlan &, VR &);
        static std::shared_ptr<ReconstructionData> AssembleVR(const FiniteVolumePlan &, const VR &);
        static std::string DescribeGradient(Input &);
        static GradientPlan AssembleGradient(const Input &);
    };
}
