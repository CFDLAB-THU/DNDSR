#pragma once

// Compressible model adapter. CFV owns equation-independent gate
// stencils/penalties; this private module assembles an accepted physical P1 target.
#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"
#include "DNDS/Runtime/Execution/LocalCompute.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "CFV/Plans/LimitedVRPlan.hpp"
#include "Cauchy/Discretization/LimitedVREvaluation.hpp"

namespace DNDS::Cauchy
{
    struct FiniteVolume::LimitedVRGeometry
    {
        CFV::LimitedVRPlan gates;
        explicit LimitedVRGeometry(const Data &data);
    };
    struct FiniteVolume::LimitedVRWorkspace
    {
        std::vector<CFV::FVField> targetCoefficients;
        CFV::FVField scalars, branches, seeds, temporary;
        Runtime::Array<real> base, alpha;
        /// CUDA face sensors are gathered into owned cells without atomic
        /// scatter. Status reductions retain the first failure across leaves.
        struct DeviceStorage
        {
            Runtime::Array<real> sensors;
            Runtime::Array<NumericalStatus> ownedStatus, ghostStatus, faceStatus, partialStatus, resultStatus;
        };
        std::optional<DeviceStorage> device;
        std::optional<Runtime::Array<real>> cpuSensors;
        Runtime::Array<NumericalStatus> emptyStatus{Runtime::RowLayout::Dense(0, 1)};
        /// Private inactive rows are initialized once, then held by CFV
        /// conversion/neighborhood operations for this immutable publication.
        bool inactiveInitialized = false;
        explicit LimitedVRWorkspace(const Data &data, const EquationDofs &state);
        /// Operand leases for one local limiter evaluation. Only the outer
        /// controller orders exchanges, swaps gate generations and retires
        /// the shared status boundary. All methods here queue local work.
        struct Pass
        {
            const Data &data;
            const EquationDofs &state;
            const std::vector<CFV::FVField> &gradients;
            const CFV::FVField &rawFlowGradient;
            Runtime::Array<real> &previous;
            Runtime::LocalCompute compute;
            bool newStage;
            std::shared_ptr<FiniteVolumeStencilStorage::ReadAccess> stencil;
            std::shared_ptr<CFV::FiniteVolumeRead> metrics;
            bool refreshWeak = false;
            CFV::LimitedVRSettings seedSettings;
            int pressureLayers = 0, contactLayers = 0, weakLayers = 0;
            int CorrectionLayers() const { return std::max({pressureLayers, contactLayers, weakLayers}); }
            int Layers() const { return CorrectionLayers() + seedSettings.neighborLayers; }
            bool NeedsBranches() const { return pressureLayers || contactLayers; }
            CFV::LimitedVRTemporalUpdate Temporal() const
            {
                return {seedSettings.alphaUpdateRelaxation, seedSettings.weakAlphaUpdateRelaxation,
                        seedSettings.weakAlphaDecayRetention, newStage, refreshWeak};
            }
        };
        DNDS_LOCAL_OPERATOR void Prepare(Pass &);
        DNDS_LOCAL_OPERATOR void PrepareScalars(const Pass &);
        DNDS_LOCAL_OPERATOR void Sample(const Pass &, CFV::ReconstructionRegion);
        DNDS_LOCAL_OPERATOR void Gather(const Pass &);
        DNDS_LOCAL_OPERATOR void Seed(const Pass &, CFV::ReconstructionRegion);
        DNDS_LOCAL_OPERATOR void Merge(const Pass &);
        DNDS_LOCAL_OPERATOR void Propagate(const Pass &, int layer, CFV::ReconstructionRegion);
        /// Read only after the controller has retired all queued layers.
        DNDS_LOCAL_OPERATOR NumericalStatus Status(const Pass &) const;
        DNDS_LOCAL_OPERATOR void Accumulate(const Pass &, const Runtime::Array<NumericalStatus> &);
    };
}
