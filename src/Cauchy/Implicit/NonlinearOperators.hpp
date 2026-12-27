#pragma once
#include "DNDS/Runtime/Execution/LocalCompute.hpp"

#include "Cauchy/State/EquationDofs.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/Implicit/PositivityReduction.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "DNDS/Core/OptionalRef.hpp"

namespace DNDS::Cauchy
{
    class LocalNorm;
    class IterationChecks;
    struct NonlinearPseudoTimeControls
    {
        real cfl = 1, forecastScale = 1, relax = 1;
        int compressionPower = 1;
        bool positivity = false, compressRHS = false;
    };
    struct NonlinearCorrectionControls
    {
        real scale = 1, relax = 1;
        int compressionPower = 1;
        bool positivity = true;
        real ransRelaxation = 1;
    };
    struct NonlinearCorrectionResult
    {
        AlphaStatistics alpha;
        bool frozen = true;
    };

    /** @brief Managed nonlinear arithmetic on one ordered execution stream.
     * @details This operator layer owns only immutable metrics/policies and
     * reusable bounded reduction scratch. It never owns the evolving solution
     * or commits a candidate. Submission retains every Array/metadata owner;
     * CPU-inline, CPU-worker and CUDA use the same controller call sequence.
     * Numerical leaves take views and POD policies, without MPI or leases.
     * Inactive cells contribute no reductions; defect, equation, rate and
     * inverse pseudo-time outputs are zero there (deferred alpha is one).
     * Correction candidates copy their input mean at holes, without reading
     * increments or evaluating admissibility. Component selection is separate
     * from this numerical-domain activity.
     *
     * Methods returning host values retire their compute prefix before reading
     * compact summaries. These are nonlinear acceptance/convergence boundaries,
     * not per-cell waits. Submit* methods only enqueue, and their consumer must
     * order or observe that prefix. Norm assembly returns local contributions to the controller.
     * Pressure and mean-scale submissions produce only rank-local sums. CUDA accepts
     * combined AoS perfect-gas flow5 or ACM flow4 with the supported RANS scalars.
     * CPU also supports generic layouts and mixture policies. A workspace is serialized on its bound stream.
     */
    class NonlinearOperators
    {
        struct Data;
        std::shared_ptr<Data> _data;

    public:
        /// No transfer binding or reduction provider enters this object.
        /// Cartesian pseudo-time smoothing, when configured, is prepared
        /// once at solver setup and supplied with the numerical inputs.
        NonlinearOperators(CFV::FiniteVolumePlan, AdmissibilityPolicy, Runtime::ExecutionContext,
                           std::optional<Runtime::Array<real>> smoothScale = {},
                           Runtime::MetadataBuffer<uint8_t> wallConstraints = {});
        void ValidateMeans(Runtime::LocalCompute, const EquationDofs &) const;
        void SubmitMeanCheck(Runtime::LocalCompute, const EquationDofs &, IterationChecks &) const;

        /// Return only the rank's pressure integral and volume. Publication
        /// and the gauge decision belong to the group controller.
        std::function<std::vector<real>()> SubmitLocalPressure(Runtime::LocalCompute,
                                                               const EquationDofs &, std::shared_ptr<LocalNorm>) const;
        /// Borrow the two CUDA summary scalars until the next nonlinear
        /// reduction on this stream. No device-to-host-to-device staging.
        std::pair<Runtime::Buffer, Runtime::Buffer> DeviceAlpha() const;
        /// Consume an already ordered integral on the execution stream.
        /// The controller has admitted a nonempty active volume.
        void SubmitPressureShift(Runtime::LocalCompute, EquationDofs &,
                                 real target, const Runtime::Array<real> &integral) const;
        /// Integrated residual, with raw L1 or volume-weighted L2 contributions
        /// followed by volume and, when measuring ACM, the squared spatial
        /// continuity integral independent of stage scaling/history. An empty selection means
        /// every component; otherwise it has exactly the equation width.
        std::vector<real> AssembleDefect(Runtime::LocalCompute,
                                         const EquationDofs &mean, const EquationDofs &residual, const EquationDofs &constant,
                                         EquationDofs &output, real inverseDt, real rhsScale, SpanView<const uint8_t> selection,
                                         int normOrder, bool measureNorm) const;
        /// Queue the defect, norm reduction and scalar staging. Consume the returned observation once at the stop gate.
        std::function<std::vector<real>()> SubmitDefect(Runtime::LocalCompute,
                                                        const EquationDofs &mean, const EquationDofs &residual, const EquationDofs &constant,
                                                        EquationDofs &output, real inverseDt, real rhsScale, SpanView<const uint8_t> selection,
                                                        int normOrder, bool measureNorm, std::shared_ptr<LocalNorm> partialNorm = {}, OptionalRef<IterationChecks> checks = {}) const;
        /// Raw sums of volume*abs(U_j), then volume. Component normalization
        /// and global agreement are deliberately separate from this operator.
        std::function<std::vector<real>()> SubmitLocalMeanScale(Runtime::LocalCompute,
                                                                const EquationDofs &, std::shared_ptr<LocalNorm>) const;
        std::vector<real> MeasureMeanState(Runtime::LocalCompute, const EquationDofs &) const;
        /// Local volume-weighted norm of a rate (or rate-reference). This is
        /// the DITR stopping residual / finest FAS norm, not a new iteration
        /// loop. Return raw L1 or L2-squared integrals and final volume; the
        /// caller performs domain MPI aggregation and any square root. An
        /// optional raw ACM rate adds its squared continuity integral after volume.
        std::vector<real> MeasureRateNorm(Runtime::LocalCompute,
                                          const EquationDofs &rate, int normOrder, OptionalRef<const EquationDofs> reference = {},
                                          OptionalRef<const EquationDofs> rawACMRate = {}) const;
        std::function<std::vector<real>()> SubmitRateNorm(Runtime::LocalCompute,
                                                          const EquationDofs &rate, int normOrder, OptionalRef<const EquationDofs> reference,
                                                          OptionalRef<const EquationDofs> rawACMRate, std::shared_ptr<LocalNorm> partialNorm) const;
        AlphaStatistics PreparePseudoTime(Runtime::LocalCompute,
                                          const EquationDofs &mean, EquationDofs &defect, const Runtime::Array<real> &spectral,
                                          Runtime::Array<real> &inverse, OptionalRef<Runtime::Array<real>> alpha,
                                          NonlinearPseudoTimeControls, OptionalRef<IterationChecks> checks = {}) const;
        void SubmitAgreedRHSAlpha(Runtime::LocalCompute,
                                  const Runtime::Array<real> &alpha, Runtime::Array<real> &inverse, EquationDofs &defect,
                                  real minimum, AlphaReduction, bool compressRHS) const;
        NonlinearCorrectionResult ApplyCorrection(Runtime::LocalCompute,
                                                  const EquationDofs &mean, const EquationDofs &increment, EquationDofs &candidate,
                                                  SpanView<const uint8_t> selection, NonlinearCorrectionControls, OptionalRef<IterationChecks> checks = {}) const;
        void SubmitScaleRate(Runtime::LocalCompute,
                             const EquationDofs &input, EquationDofs &output, bool multiplyVolume) const;
        void SubmitEquation(Runtime::LocalCompute,
                            const EquationDofs &mean, const EquationDofs &residual, EquationDofs &output,
                            OptionalRef<EquationDofs> rate, real inverseDt, real rhsScale) const;
    };
}
