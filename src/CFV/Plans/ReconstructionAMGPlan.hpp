#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "DNDS/Algebra/AmgXPreconditioner.hpp"

namespace DNDS::CFV
{
    /** @brief Explicit single-device AMG exploration of the projected VR system.
     * @details The operator is I-A^+B, including accumulated repeated neighbor
     * columns. One modal-block hierarchy is reused for all physical components.
     * The initial profile rejects rotated periodicity and LVR; it does not
     * silently replace their coupled operators by independent scalar systems.
     * PublicUpload uses the provider C API; NativeStorage additionally borrows
     * the prepared fine numeric allocation. Both currently synchronize at the
     * provider boundary and copy provider vectors. This is not a graph API.
     */
    enum class ReconstructionAMGStorage
    {
        PublicUpload,
        NativeStorage
    };

    /// Host projected modal operator, independent of provider availability.
    /// Block values are row-major, including one zero provider sentinel block.
    /// The explicit sparse operator owns its buffers; it borrows no geometry.
    struct ReconstructionAMGOperator
    {
        Runtime::Array<int> rowOffsets, columns;
        Runtime::Array<real> values;
        int modes = 0;
    };

    struct ReconstructionAMGWorkspace
    {
        Runtime::Array<real> defect, packedDefect, packedCorrection;
        index components = 0;
    };

    /** @brief Managed projected VR operator and fixed AMG corrections.
     * @todo DEFERRED LVR-AMG: for base A*c=b, gate D=diag(alpha_i I) and
     * frozen target t, evaluate the true residual
     * \f[r_\alpha(c)=(I-D)(b-Ac)+D(t-c).\f]
     * Reuse the base hierarchy as P0 and update c += omega*P0^{-1}*r_alpha;
     * do not solve the base equation and blend its final solution. The effective
     * operator is (I-D)*A+D, but need not be assembled. Strong-gate convergence
     * must be qualified; alpha/target remain frozen during a correction sequence.
     * @todo DEFERRED stream ordering: preallocate provider workspaces and route
     * every selected V-cycle kernel, library call and vector adaptation through
     * the supplied managed context. Current native storage still synchronizes.
     * See docs/guides/amgx.md for the mathematics and provider requirements.
     */
    class ReconstructionAMGPlan
    {
        struct Data;
        std::shared_ptr<Data> _data;

    public:
        /// Export I-Aeff^+B from a host Cartesian sweep publication. Physical
        /// boundaries use its shared finite palette and filtered inverse;
        /// periodic self couplings have already been folded into Aeff. Holes
        /// have identity rows and cannot appear in active off-diagonal columns.
        /// The current provider profile requires one rank and local columns.
        static ReconstructionAMGOperator ExportCartesianOperator(const VariationalReconstructionPlan &source);
        /** @brief Assemble the exact fixed-point matrix from a host VR plan.
         * @details Direct setup creates one row-major native modal matrix;
         * no second native GPU sweep representation is retained. Raw storage
         * is normalized with the existing filtered inverse, preserving free
         * modes. Matrix setup and hierarchy creation are synchronous. The
         * source must have sweep capability and a single-rank cell space.
         * sharedResident optionally supplies the same placed reconstruction
         * identity. Cartesian defect arithmetic retains that shared bank;
         * otherwise Prepare places it once. No Cartesian per-incidence
         * injection cache or additional sweep table is materialized.
         */
        static ReconstructionAMGPlan Prepare(const VariationalReconstructionPlan &source,
                                             Runtime::ExecutionContext context,
                                             ReconstructionAMGStorage storage = ReconstructionAMGStorage::NativeStorage,
                                             Algebra::AmgXSettings settings = {}, const FiniteVolumePlan *sharedMetrics = nullptr,
                                             const VariationalReconstructionPlan *sharedResident = nullptr);
        ReconstructionAMGWorkspace BuildWorkspace(index components) const;
        ReconstructionBoundaryValues PlaceBoundaryValues(const ReconstructionBoundaryValues &) const;
        /** @brief One fixed zero-start AMG defect correction into distinct output.
         * @details Evaluates the exact projected residual g-A*x, then applies
         * the same frozen modal hierarchy separately to each component. Native
         * combined coefficient rows remain [component][mode]; explicit device
         * gather/scatter is counted as vector adaptation, not zero-copy. Each
         * workspace/provider is serially used by its caller. Input halos may
         * be stale because this profile accepts only local neighbor columns;
         * output ghosts are not refreshed. No convergence controller is added.
         * Cartesian inactive defect rows are zero without inspecting input
         * values, and inactive output rows retain their destination bytes.
         */
        void SubmitDefectCorrection(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                    const FVField &mean, const FVField &input,
                                    const ReconstructionBoundaryValues &, FVField &output,
                                    ReconstructionAMGWorkspace &) const;
        Algebra::AmgXMemorySnapshot MemorySnapshot() const;
        /// Exact native matrix values, including one required provider sentinel.
        /// Read-only access supports independent matrix-action/oracle checks.
        const Runtime::Array<real> &MatrixValues() const;
        const Runtime::Array<int> &RowOffsets() const;
        const Runtime::Array<int> &Columns() const;
    };
}
