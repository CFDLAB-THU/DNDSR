#pragma once

#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "CFV/Detail/CartesianSweepStorage.hpp"
#include "CFV/Detail/CartesianRadialReconstructionParameters.hpp"
#include "CFV/Detail/CartesianReconstructionLaunchView.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"

namespace DNDS::CFV::Detail
{
    enum class CartesianLinearOperation;
    /// Cell metrics and numerical matrices are never stored per cell. A
    /// placed 3D sweep can retain a compact address into the shared tables.
    struct CartesianReconstructionData
    {
        std::variant<CartesianReconstructionBank<2>, CartesianReconstructionBank<3>> bank;
        std::optional<CartesianSweepStorage> sweeps;
        std::optional<ImmersedRows> immersed;
        Runtime::Array<CartesianRadialReconstructionParameters> radialParameters{Runtime::RowLayout::Dense(0, 1)};
        Runtime::Array<real> radialBoundaryWeights{Runtime::RowLayout::Dense(0, 4)};
        ReconstructionMatrixPrecision sweepPrecision = ReconstructionMatrixPrecision::FP64;
        std::variant<Runtime::Array<CartesianReconstructionLaunchView<2>>,
                     Runtime::Array<CartesianReconstructionLaunchView<3>>>
            launchDescriptor;
        Runtime::Array<LocalIndex> boundaryFaces;
        Runtime::Array<index> core, dependent;
        /// Immutable logical scheduling metadata, not numerical cell caches.
        /// Membership is original owned-row chunks; core-first changes only
        /// traversal order. Empty unless an SOR sweep was requested.
        Runtime::Array<WorkerRowRanges> sorWorkers;
        Runtime::Array<LocalIndex> sorPositions;
        index sorCoreCount = 0;
        Runtime::Array<Math::CartesianTaylorBasisParameters> basis;
        Runtime::Array<real> referenceFaceBasis;
        int cachedDerivatives = 0;
        index nq = 0;
        bool identityAxes = true;
        std::shared_ptr<const ReconstructionData> hostSource;

        template <int dim>
        explicit CartesianReconstructionData(CartesianReconstructionBank<dim> sharedBank)
            : bank(sharedBank), basis(sharedBank.RootBasis()), referenceFaceBasis(sharedBank.ReferenceFaceBasis()) {}
    };

    ReconstructionStorageReport CartesianStorage(const std::shared_ptr<const ReconstructionData> &);
    bool CartesianSupportsKernel(const std::shared_ptr<const ReconstructionData> &, ReconstructionDeviceKernel);
    void PrepareCartesianLaunchDescriptor(const FiniteVolumePlan &, CartesianReconstructionData &, Runtime::ExecutionContext);
    ReconstructionWorkspace CartesianWorkspace(const std::shared_ptr<const ReconstructionData> &, index,
                                               Runtime::RowLayout, std::vector<index>);
    BoundaryQuadraturePoint CartesianBoundaryPoint(const std::shared_ptr<const ReconstructionData> &, index);
    std::shared_ptr<const ReconstructionData> CartesianPlace(const std::shared_ptr<const ReconstructionData> &,
                                                             Runtime::Device, Runtime::ExecutionContext,
                                                             ReconstructionResidencyOptions, const FiniteVolumePlan *);
    void CartesianSubmitSweep(const std::shared_ptr<const ReconstructionData> &, Runtime::EagerEngine &,
                              const Runtime::ExecutionStream &, const FVField &, const FVField &,
                              ReconstructionWorkspace &, const ReconstructionBoundaryValues &,
                              ReconstructionRegion, ReconstructionDeviceKernel,
                              OptionalRef<const FVField> target = {}, OptionalRef<const Runtime::Array<real>> alpha = {});
    void CartesianSubmitCommit(const std::shared_ptr<const ReconstructionData> &, Runtime::EagerEngine &,
                               const Runtime::ExecutionStream &, FVField &, ReconstructionWorkspace &);
    void CartesianEvaluate(const std::shared_ptr<const ReconstructionData> &, const FVField &, const FVField &,
                           const Runtime::Array<index> &, const Runtime::Array<real> &, Runtime::Array<real> &, int);
    void CartesianSubmitLimiter(const std::shared_ptr<const ReconstructionData> &, Runtime::EagerEngine &,
                                const Runtime::ExecutionStream &, const FVField &, ReconstructionWorkspace &, int,
                                FaceCharacteristicTransformRef, ReconstructionRegion, OptionalRef<const Runtime::Array<real>>, real);
    void CartesianValidateCharacteristics(const std::shared_ptr<const ReconstructionData> &, Runtime::EagerEngine &,
                                          const Runtime::ExecutionStream &, const FaceCharacteristicTransform &, ReconstructionWorkspace &);
    void CartesianFinalizeCharacteristics(const std::shared_ptr<const ReconstructionData> &, const FaceCharacteristicTransform &);
    void CartesianCheckStatus(const std::shared_ptr<const ReconstructionData> &, const ReconstructionWorkspace &);
    void CartesianLinear(const std::shared_ptr<const ReconstructionData> &, CartesianLinearOperation,
                         const FVField &, FVField &, OptionalRef<const FVField>, OptionalRef<const ReconstructionBoundaryValues>, const std::vector<index> &);
    HardEigen::SVDInverseDiagnostics CartesianInverseDiagnostics(const std::shared_ptr<const ReconstructionData> &, index);
}
