#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/InverseSummaries.hpp"
#include "CFV/Detail/ReconstructionPreparation.hpp"
#include "CFV/Detail/ParentColumns.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Transition/ReconstructionMigration.hpp"
#include "CFV/Math/ReconstructionMatrixAccess.hpp"
#include "DNDS/Core/Permutation.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Setup/MeshPhases.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::CFV
{
    namespace R = Runtime;
    using namespace Geom;
    using namespace Geom::Elem;
    using Math::SmallMatrix;
    using Matrix = Eigen::Matrix<real, Eigen::Dynamic, Eigen::Dynamic>;

    namespace
    {
        /// Only requested tables acquire writers. An omitted table has no Array
        /// allocation or lease, including on ranks with zero owned cells.
        template <class Scalar = real>
        struct OptionalTableWriter
        {
            std::optional<typename R::Array<Scalar>::WriteLease> lease;
            R::ArrayView<Scalar, false, R::UniformTableRows> values;
            explicit OptionalTableWriter(std::optional<R::Array<Scalar>> &array)
            {
                if (array)
                {
                    lease.emplace(array->Write());
                    values = lease->template View<R::UniformTableRows>();
                }
            }
        };
        template <class Scalar, class Derived>
        void PublishMatrix(R::ArrayView<Scalar, false, R::UniformTableRows> target, index row,
                           const Eigen::MatrixBase<Derived> &matrix, bool triangle = false)
        {
            if constexpr (std::is_same_v<Scalar, float>)
                DNDS_check_throw_info(matrix.allFinite() && matrix.cwiseAbs().maxCoeff() <= std::numeric_limits<float>::max(),
                                      "reconstruction matrix cannot be represented in FP32");
            const index n = matrix.rows();
            if (!triangle && target.ElementStride() == 1)
                Eigen::Map<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>>(target[row].data(), n, n) = matrix.template cast<Scalar>();
            else if (triangle)
                for (index i = 0; i < n; ++i)
                    for (index j = 0; j <= i; ++j)
                        target(row, Math::SymmetricTriangleEntry(i, j)) = Scalar(matrix(i, j));
            else
                for (index j = 0; j < n; ++j)
                    for (index i = 0; i < n; ++i)
                        target(row, i + n * j) = Scalar(matrix(i, j));
        }
        /// Face scratch dependencies. Full support retains the original slot
        /// order; sweep-only setup omits the two secondary change-of-base maps.
        struct FaceSystemLayout
        {
            int a = -1, b = -1, mean = -1, secondary = -1, boundaryWeight = -1, width = 0;
            FaceSystemLayout(int n, const ReconstructionCapabilities &capabilities)
            {
                if (capabilities.sweeps || capabilities.linearSystem || capabilities.localPreconditioner || capabilities.inverseDiagnostics)
                {
                    a = width;
                    width += 2 * n * n;
                    // A's self-periodic diagonal subtracts B even for an
                    // inverse-only profile; it cannot be formed from A alone.
                    b = width;
                    width += n * n;
                }
                if (capabilities.sweeps || capabilities.linearSystem)
                {
                    mean = width;
                    width += 2 * n;
                }
                if (capabilities.wbap)
                {
                    secondary = width;
                    width += 2 * n * n;
                }
                if (capabilities.sweeps || capabilities.linearSystem)
                    boundaryWeight = width++;
            }
        };

        using Input = Detail::ReconstructionPreparation::Input;
        OptionalRef<Detail::ReconstructionMigration> ImportedRows(std::unique_ptr<Detail::ReconstructionMigration> &owner)
        {
            return owner ? OptionalRef<Detail::ReconstructionMigration>(*owner) : OptionalRef<Detail::ReconstructionMigration>{};
        }

        struct PreparationMode
        {
            bool packB, packInverse;
            int mask;

            PreparationMode(const Input &input, OptionalRef<const Detail::ReconstructionMigration> migration)
                : packB(input.settings.storage.PackedRawB() &&
                        (migration ? migration->floats.count("rawMatrixB32") != 0 : input.packRawMatricesOnHost)),
                  packInverse(input.settings.storage.PackedInverse() &&
                              (migration ? migration->floats.count("localInverse32") != 0 : input.packRawMatricesOnHost)),
                  mask(input.capabilities.Mask() | (int(packB) << 5) | (int(packInverse) << 6)) {}
        };

        // All leases and full-order scratch retire before face basis setup.
        // This phase is local even when it adopts previously migrated tables.
        std::shared_ptr<Detail::ReconstructionData> Assemble(
            const Input &input, const std::shared_ptr<const Detail::FiniteVolumeData> &geometry,
            const PreparationMode &mode, OptionalRef<Detail::ReconstructionMigration> migration)
        {
            const auto &metrics = input.metrics;
            const auto &settings = input.settings;
            const auto &storage = settings.storage;
            const auto &progress = input.progress;
            const auto capabilities = input.capabilities;
            const bool imported = bool(migration);
            const bool inheritedDiagnostics = imported && migration->aggregateDiagnostics.has_value();
            const bool packB = mode.packB, packInverse = mode.packInverse;
            const auto table = [&](const std::string &name, const R::RowLayout &layout, R::AllocationOptions allocation = {})
            { return imported ? migration->Take<real>(name) : R::Array<real>(layout, R::Device::Host(), allocation); };
            const auto floatTable = [&](const std::string &name, const R::RowLayout &layout)
            { return imported ? migration->Take<float>(name) : R::Array<float>(layout, R::Device::Host(), storage.Allocation()); };
            metrics.Validate();
            DNDS_check_throw_info(!metrics.IsCartesian(), "unstructured VR assembly requires unstructured metrics");
            settings.Validate();
            const bool rawSweep = capabilities.sweeps && storage.Raw();
            DNDS_check_throw_info(!storage.Raw() || (!capabilities.linearSystem && !capabilities.localPreconditioner),
                                  "experimental raw VR storage requires a sweep-only capability profile");
            DNDS_check_throw_info(settings.intOrder == geometry->intOrder && settings.intOrder == geometry->faceIntOrder,
                                  "VR quadrature differs from prepared cell/face metrics");
            auto meshRead = geometry->Unstructured().mesh->AcquireRead(MeshReadRequirements::CellFlux());
            const auto mesh = meshRead.HostView();
            const auto topologyRead = metrics.AcquireTopologyRead();
            const auto topology = topologyRead.View();
            auto data = std::make_shared<Detail::ReconstructionData>(metrics, settings, capabilities);
            const bool needInverse = capabilities.sweeps || capabilities.localPreconditioner || capabilities.inverseDiagnostics;
            data->workPartition.emplace(metrics.CellWorkPartition());
            const auto *eligible = metrics.OversetRows();
            data->coreRows = Runtime::RowSelectionShape::FromIndices(eligible ? eligible->core : data->workPartition->Core(), metrics.NumCell());
            data->dependentRows = Runtime::RowSelectionShape::FromIndices(data->workPartition->HaloDependent(), metrics.NumCell());
            const int n = data->n, dim = geometry->dim, degree = settings.maxOrder;
            const Math::TaylorBasis polynomial(dim, degree);
            const FaceSystemLayout faceSystem(n, capabilities);
            const index nCell = mesh.NumCell(), nFace = mesh.NumFaceProc();
            const auto parts = geometry->Unstructured().mesh->NLocalParts();
            std::vector<WorkerRowRanges> workers;
            if (settings.sorBlockCells > 0)
                workers = WorkerRangesFromBlockSize(nCell, settings.sorBlockCells);
            else
                for (int part = 0; part < parts; ++part)
                    workers.push_back(geometry->Unstructured().mesh->LocalPartRanges(part));
            data->hostWorkers = R::MetadataBuffer<WorkerRowRanges>(std::move(workers));
            data->coreFirstPosition = DNDS::BuildPermutationFromRanges<LocalIndex>(
                                          nCell, data->workPartition->Core(), data->workPartition->HaloDependent(),
                                          "reconstruction work partition does not cover owned cells")
                                          .second;
            auto centRead = geometry->Unstructured().cellCent.Read();
            auto baryRead = geometry->Unstructured().cellBary.Read();
            auto scaleRead = geometry->Unstructured().cellScale.Read();
            auto maxLenRead = geometry->Unstructured().cellMaxLenScale.Read();
            auto faceCentRead = geometry->Unstructured().faceCent.Read();
            auto faceNormRead = geometry->Unstructured().faceMeanNorm.Read();
            auto faceAreaRead = geometry->Unstructured().faceArea.Read();
            const auto cellCent = centRead.View<R::FixedRows<3>>();
            const auto cellBary = baryRead.View<R::FixedRows<3>>();
            const auto cellScale = scaleRead.View<R::FixedRows<1>>();
            const auto cellMaxLen = maxLenRead.View<R::FixedRows<1>>();
            const auto faceCent = faceCentRead.View<R::FixedRows<3>>();
            const auto faceMeanNorm = faceNormRead.View<R::FixedRows<3>>();
            const auto faceArea = faceAreaRead.View<R::FixedRows<1>>();
            auto faceOffsetRead = geometry->Unstructured().faceOffsets.Read();
            const auto faceOffset = faceOffsetRead.View<R::FixedRows<1>>();
            auto pointRead = geometry->Unstructured().faceQuadrature.Read();
            const auto point = pointRead.View<R::FixedRows<7>>();
            auto originalRead = geometry->Unstructured().mesh->CurrentNativeState()->ReadOriginalEntityIds(EntityKind::Cell);
            const auto original = originalRead->View<R::FixedRows<1>>();

            // Count rows in parallel, then publish deterministic stable offsets.
            std::vector<index> boundaryCounts(static_cast<size_t>(nCell));
            const auto incidenceRead = metrics.CellFaceOffsets().Read();
            const auto offsets = incidenceRead.View<R::FixedRows<1>>();
            std::vector<uint8_t> active(size_t(nFace), 0); // local faces only
            index incidences = 0, boundaryCount = 0;
            {
                auto countStage = progress.Stage("VR/count-prefix");
                OMP::ForSetupRows(0, nCell, [&](index iCell)
                                  {
                const auto faces = topology.CellFaces(iCell);
                index boundaries = 0;
                for (index slot = 0; slot < faces.size(); ++slot)
                {
                    const index iFace = faces[slot];
                    if (topology.CellFaceOther(iCell, iFace, rowsize(slot)) == UnInitIndex)
                        boundaries = IndexBounds::Add<LocalIndex>(boundaries, faceOffset(iFace + 1, 0) - faceOffset(iFace, 0), "CFV boundary points per cell");
                }
                boundaryCounts[size_t(iCell)] = boundaries; });
                incidences = offsets(nCell, 0);
                boundaryCount = OMP::ExclusivePrefixRows<LocalIndex>(
                    nCell, [&](index row) noexcept
                    { return boundaryCounts[size_t(row)]; },
                    [](index, index) noexcept {}, "CFV reconstruction boundary point offsets");
                OMP::ForSetupRows(0, nFace, [&](index iFace)
                                  {
                const auto parents = topology.FaceCells(iFace);
                active[size_t(iFace)] = (parents[0] >= 0 && parents[0] < nCell) ||
                                        (parents[1] >= 0 && parents[1] < nCell); });
            }
            data->Unstructured().moments = table("moments", R::RowLayout::Dense(mesh.NumCellProc(), n + 1));
            data->Unstructured().moments.SetName("CFV/quadrature/cellMoments", DNDS_ALLOCATION_SITE());
            data->Unstructured().faces = R::Array<LocalIndex>(R::RowLayout::Dense(incidences, 1));
            data->Unstructured().neighbors = metrics.PackedFaceNeighbors(incidences);
            data->Unstructured().boundaryOffsets = R::Array<LocalIndex>(R::RowLayout::Dense(incidences + 1, 1));
            data->Unstructured().faces.SetName("CFV/faces", DNDS_ALLOCATION_SITE());
            data->Unstructured().boundaryOffsets.SetName("CFV/boundaryOffsets", DNDS_ALLOCATION_SITE());
            // Central operation-to-storage dependency table. Do not construct
            // full tables and discard them after setup: that retains peak cost.
            if (capabilities.sweeps && !rawSweep)
            {
                data->Unstructured().matrixAInvB.emplace(table("matrixAInvB", storage.Layout(incidences, n * n), storage.Allocation()));
                data->Unstructured().vectorAInvB.emplace(table("vectorAInvB", storage.Layout(incidences, n), storage.Allocation()));
                data->Unstructured().boundaryInjection.emplace(table("boundaryInjection", storage.Layout(boundaryCount, n), storage.Allocation()));
            }
            if (capabilities.wbap)
                data->Unstructured().secondary.emplace(table("secondary", R::RowLayout::Dense(incidences, n * n)));
            if (capabilities.linearSystem)
            {
                data->Unstructured().localMatrix.emplace(table("localMatrix", R::RowLayout::Dense(nCell, n * n)));
                data->Unstructured().rawMatrixB.emplace(table("rawMatrixB", R::RowLayout::Dense(incidences, n * n)));
                data->Unstructured().rawVectorB.emplace(table("rawVectorB", R::RowLayout::Dense(incidences, n)));
                data->Unstructured().rawBoundaryInjection.emplace(table("rawBoundaryInjection", R::RowLayout::Dense(boundaryCount, n)));
            }
            if (rawSweep)
            {
                const auto layout = storage.Layout(storage.faceCoupling ? nFace : incidences, n * n);
                if (packB)
                    data->Unstructured().rawMatrixB32.emplace(floatTable("rawMatrixB32", layout));
                else
                    data->Unstructured().rawMatrixB.emplace(table("rawMatrixB", layout, storage.Allocation()));
                data->Unstructured().rawVectorB.emplace(table("rawVectorB", storage.Layout(incidences, n), storage.Allocation()));
                data->Unstructured().rawBoundaryInjection.emplace(table("rawBoundaryInjection", storage.Layout(boundaryCount, n), storage.Allocation()));
                if (storage.faceCoupling)
                    data->Unstructured().rawFaceSide.emplace(R::RowLayout::Dense(incidences, 1));
            }
            if (capabilities.localPreconditioner || rawSweep)
            {
                const auto layout = rawSweep
                                        ? storage.Layout(nCell, storage.inverseTriangle ? n * (n + 1) / 2 : n * n)
                                        : R::RowLayout::Dense(nCell, n * n);
                if (packInverse)
                    data->Unstructured().localInverse32.emplace(floatTable("localInverse32", layout));
                else
                    data->Unstructured().localInverse.emplace(table("localInverse", layout, storage.Allocation()));
            }
            if (capabilities.inverseDiagnostics && !inheritedDiagnostics)
                data->Unstructured().inverseConditions.emplace(table("inverseConditions", R::RowLayout::Dense(nCell, 4)));
            // Match the placed sweep table names so host and device reports group the same operators.
            const auto nameTable = [](const auto &table, std::string name)
            {
                if (table)
                    table->SetName(std::move(name), DNDS_ALLOCATION_SITE());
            };
            nameTable(data->Unstructured().matrixAInvB, "CFV/matrixAInvB");
            nameTable(data->Unstructured().vectorAInvB, "CFV/vectorAInvB");
            nameTable(data->Unstructured().boundaryInjection, "CFV/boundaryInjection");
            nameTable(data->Unstructured().secondary, "CFV/secondary");
            nameTable(data->Unstructured().localMatrix, "CFV/localMatrix");
            nameTable(data->Unstructured().rawMatrixB, "CFV/rawMatrixB");
            nameTable(data->Unstructured().rawMatrixB32, "CFV/rawMatrixB32");
            nameTable(data->Unstructured().rawVectorB, "CFV/rawVectorB");
            nameTable(data->Unstructured().rawBoundaryInjection, "CFV/rawBoundaryInjection");
            nameTable(data->Unstructured().rawFaceSide, "CFV/rawFaceSide");
            nameTable(data->Unstructured().localInverse, "CFV/localInverse");
            nameTable(data->Unstructured().localInverse32, "CFV/localInverse32");
            nameTable(data->Unstructured().inverseConditions, "CFV/inverseConditions");
            data->Unstructured().neighborRotation = R::Array<real>(R::RowLayout::Dense(incidences, 9));
            data->Unstructured().neighborRotationActive = R::Array<uint8_t>(R::RowLayout::Dense(incidences, 1));
            data->Unstructured().neighborRotation.SetName("CFV/neighborRotation", DNDS_ALLOCATION_SITE());
            data->Unstructured().neighborRotationActive.SetName("CFV/neighborRotationActive", DNDS_ALLOCATION_SITE());
            auto rotationWrite = data->Unstructured().neighborRotation.Write();
            auto rotationActiveWrite = data->Unstructured().neighborRotationActive.Write();
            const auto rotations = rotationWrite.View<R::FixedRows<9>>();
            const auto rotationActive = rotationActiveWrite.View<R::FixedRows<1>>();
            OptionalTableWriter rawMatrixWrite(data->Unstructured().rawMatrixB), rawVectorWrite(data->Unstructured().rawVectorB), rawInjectionWrite(data->Unstructured().rawBoundaryInjection);
            OptionalTableWriter rawMatrix32Write(data->Unstructured().rawMatrixB32), localInverse32Write(data->Unstructured().localInverse32);
            const auto rawMatrices = rawMatrixWrite.values, rawVectors = rawVectorWrite.values, rawInjections = rawInjectionWrite.values;
            OptionalTableWriter localMatrixWrite(data->Unstructured().localMatrix), localInverseWrite(data->Unstructured().localInverse);
            const auto localMatrices = localMatrixWrite.values, localInverses = localInverseWrite.values;
            const auto publishB = [&](index row, const auto &matrix)
            {
                if (packB)
                    PublishMatrix(rawMatrix32Write.values, row, matrix);
                else
                    PublishMatrix(rawMatrices, row, matrix);
            };
            std::optional<R::Array<uint8_t>::WriteLease> faceSideWrite;
            R::ArrayView<uint8_t, false, R::FixedRows<1>> faceSides;
            if (data->Unstructured().rawFaceSide)
            {
                faceSideWrite.emplace(data->Unstructured().rawFaceSide->Write());
                faceSides = faceSideWrite->View<R::FixedRows<1>>();
            }
            // A failed symmetry check is merged after the setup team; never
            // throw out of an OpenMP numerical row or silently symmetrize it.
            std::vector<uint8_t> inverseSymmetry(size_t(rawSweep && storage.inverseTriangle ? nCell : 0), 1);
            data->preparationRuntimeScratchBytes += inverseSymmetry.size();
            data->Unstructured().boundaryPoints = R::Array<LocalIndex>(R::RowLayout::Dense(boundaryCount, 4));
            data->Unstructured().boundaryPoints.SetName("CFV/boundaryPoints", DNDS_ALLOCATION_SITE());
            // Only requested face-system blocks exist. This is preparation
            // scratch, released before returning the immutable plan.
            std::optional<R::Array<real>> systems;
            if (faceSystem.width && !imported)
            {
                systems.emplace(R::RowLayout::Dense(nFace, faceSystem.width));
                systems->SetName("CFV/setup/faceSystems", DNDS_ALLOCATION_SITE());
                data->preparationRuntimeScratchBytes += systems->Storage().Bytes();
            }
            auto momentWrite = data->Unstructured().moments.Write();
            const auto moment = momentWrite.View<R::TableRows>();
            const bool needHalfBoxes = !imported && faceSystem.width &&
                                       settings.functional.scaleType == ReconstructionFunctionalSettings::LengthScale::MeanAACBB;
            R::Array<real> halfBoxStorage(R::RowLayout::Dense(needHalfBoxes ? mesh.NumCellProc() : 0, 3));
            halfBoxStorage.SetName("CFV/setup/halfBoxes", DNDS_ALLOCATION_SITE());
            data->preparationRuntimeScratchBytes += halfBoxStorage.Storage().Bytes();
            auto halfBoxWrite = halfBoxStorage.Write();
            const auto halfBoxes = halfBoxWrite.View<R::FixedRows<3>>();
            {
                auto setupStage = progress.Stage("VR/moments");
                OMP::ForSetupRows(imported ? nCell : 0, mesh.NumCellProc(), [&](index iCell)
                                  {
                SmallMatrix full;
                tSmallCoords coords;
                std::fill(moment[iCell].begin(), moment[iCell].end(), 0.);
                mesh.GetCoordsOnCell(iCell, coords);
                const tPoint bary{cellBary(iCell, 0), cellBary(iCell, 1), cellBary(iCell, 2)};
                if (needHalfBoxes)
                    Eigen::Map<tPoint>(halfBoxes[iCell].data()) = (coords.colwise() - bary).array().abs().rowwise().maxCoeff();
                const auto element = mesh.GetCellElement(iCell);
                const Quadrature q(element, INT_ORDER_MAX);
                const tPoint center{cellCent(iCell, 0), cellCent(iCell, 1), cellCent(iCell, 2)};
                for (int iG = 0; iG < q.GetNumPoints(); ++iG)
                {
                    const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, INT_ORDER_MAX, iG);
                    const tPoint p = PPhysicsCoordD01Nj(coords, shape);
                    polynomial.Derivatives(full, p, center, cellScale(iCell, 0));
                    const real weight = CellJacobianDet(dim, coords, shape) * q.GetWeight(iG) * (geometry->axisymmetric ? p[1] : 1.);
                    for (int j = 0; j <= n; ++j) moment(iCell, j) += full(0, j) * weight;
                }
                const real volume = moment(iCell, 0);
                for (int j = 0; j <= n; ++j) moment(iCell, j) /= volume; });
            }
            OptionalTableWriter systemWrite(systems);
            const auto system = systemWrite.values;
            auto basis = [&](index iCell, const tPoint &p, SmallMatrix &out)
            {
                polynomial.Reconstruction(out, p, {cellCent(iCell, 0), cellCent(iCell, 1), cellCent(iCell, 2)}, cellScale(iCell, 0), moment[iCell], degree);
            };
            // Receiver Taylor coefficients from physical derivatives: s^|alpha| D^alpha / alpha!.
            auto scaleSecondary = [&](index cell, auto &matrix)
            {
                for (int mode = 1; mode <= n; ++mode)
                {
                    const auto &alpha = polynomial.MultiIndex(mode);
                    const real factorial = Geom::Base::factorials[alpha[0]] * Geom::Base::factorials[alpha[1]] * Geom::Base::factorials[alpha[2]];
                    matrix.row(mode - 1) *= std::pow(cellScale(cell, 0), polynomial.Degree(mode)) / factorial;
                }
            };
            {
                auto setupStage = progress.Stage("VR/face-systems");
                OMP::ForSetupRows(0, nFace, [&](index iFace)
                                  {
                if (imported || !active[size_t(iFace)]) return;
                if (!faceSystem.width) return;
                SmallMatrix left, right, weighted, aL, aR, bLR, secondaryL, secondaryR;
                tSmallCoords coords;
                if (systems) std::fill(system[iFace].begin(), system[iFace].end(), 0.);
                const auto parents = topology.FaceCells(iFace);
                const bool reverse = parents[0] == UnInitIndex;
                const index iL = parents[reverse], iR = parents[!reverse];
                DNDS_check_throw_info(iL >= 0 && iL < mesh.NumCellProc() &&
                                          (iR == UnInitIndex || (iR >= 0 && iR < mesh.NumCellProc())), "VR stencil lacks face parent closure");
                // Align curved boundary face normal with legacy faceMeanNorm (area-integrated normal).
                const tPoint midpoint{faceCent(iFace, 0), faceCent(iFace, 1), faceCent(iFace, 2)};
                const tPoint normal{faceMeanNorm(iFace, 0), faceMeanNorm(iFace, 1), faceMeanNorm(iFace, 2)};
                const tPoint baryL{cellBary(iL, 0), cellBary(iL, 1), cellBary(iL, 2)};
                const real distance = iR == UnInitIndex ? std::abs(2 * (midpoint - baryL).dot(normal))
                    : (Detail::OtherPointInCell(mesh, iFace, 0, {cellBary(iR, 0), cellBary(iR, 1), cellBary(iR, 2)}) - baryL).norm();
                DNDS_check_throw_info(distance > 0 && std::isfinite(distance), "VR face has zero barycenter distance");
                // Align axisymmetric VR face area with legacy radius-weighted faceArea
                // (using physical vs radius-weighted area is an optional weight choice;
                // fall back to unweighted geometric length only on zero-radius axis faces).
                real area = faceArea(iFace, 0);
                if (geometry->axisymmetric && area <= 0)
                {
                    mesh.GetCoordsOnFace(iFace, coords);
                    area = 0;
                    const auto element = mesh.GetFaceElement(iFace);
                    const Quadrature quadrature(element, geometry->faceIntOrder);
                    for (int iG = 0; iG < quadrature.GetNumPoints(); ++iG)
                    {
                        const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, geometry->faceIntOrder, iG);
                        area += FacialJacobianToNormVec<2>(ShapeJacobianCoordD01Nj(coords, shape)).norm() * quadrature.GetWeight(iG);
                    }
                }
                const auto functional = Math::EffectiveReconstructionFunctional(settings.functional, settings.HQMWeights);
                // Tangential face spans for TEST_OPT; no cell-anisotropy policy
                // is implied by these surface-only principal directions.
                tPoint faceSpan = tPoint::Zero();
                if (dim == 3 && degree == 3 && functional.dirWeightScheme == ReconstructionFunctionalSettings::DirectionalWeight::TEST_OPT)
                {
                    mesh.GetCoordsOnFace(iFace, coords);
                    faceSpan = Geom::Elem::GetElemNodeMajorSpan(coords);
                }
                auto weights = Math::ReconstructionOrderWeights(functional, dim, degree, area, distance, faceSpan);
                if (iR == UnInitIndex)
                {
                    const auto override = settings.boundaryZoneWeights.find(topology.GetFaceZone(iFace));
                    const auto &boundaryWeights = override == settings.boundaryZoneWeights.end() ? settings.boundaryDerivativeWeights : override->second;
                    for (int order = 0; order <= degree; ++order)
                        weights[order] *= settings.bcWeight * boundaryWeights[order];
                }
                real diagonal[20];
                real length = distance;
                if (functional.scaleType == ReconstructionFunctionalSettings::LengthScale::MeanAACBB)
                {
                    const tPoint boxL = Eigen::Map<const tPoint>(halfBoxes[iL].data());
                    const tPoint box = iR == UnInitIndex ? boxL : (.5 * (boxL + Eigen::Map<const tPoint>(halfBoxes[iR].data()))).eval();
                    length = std::sqrt(box.head(dim).squaredNorm() / dim);
                }
                if (functional.scaleType == ReconstructionFunctionalSettings::LengthScale::CellMax)
                    length = 0.5 * (iR == UnInitIndex ? cellMaxLen(iL, 0) : std::max(cellMaxLen(iL, 0), cellMaxLen(iR, 0)));
                Math::FunctionalWeights(diagonal, dim, degree, length * functional.scaleMultiplier, weights.data(), functional.dirWeightCombPowV);
                const tGPoint rightToLeft = Detail::OtherFrameInCell(mesh, iFace, 0);
                const bool rotated = !rightToLeft.isApprox(tGPoint::Identity(), 1e-14);
                DNDS_check_throw_info(faceSystem.a < 0 || !rotated || functional.dirWeightCombPowV == 1,
                                      "rotated periodic VR requires the Frobenius derivative metric");
                if (faceSystem.boundaryWeight >= 0) system(iFace, faceSystem.boundaryWeight) = diagonal[0];
                if (faceSystem.a >= 0) aL.setZero(n, n), aR.setZero(n, n);
                if (faceSystem.b >= 0) bLR.setZero(n, n);
                Eigen::Map<Eigen::VectorXd> bL(faceSystem.mean >= 0 ? system[iFace].data() + faceSystem.mean : nullptr, faceSystem.mean >= 0 ? n : 0);
                Eigen::Map<Eigen::VectorXd> bR(faceSystem.mean >= 0 ? system[iFace].data() + faceSystem.mean + n : nullptr, faceSystem.mean >= 0 ? n : 0);
                for (index iQ = faceOffset(iFace, 0); iQ < faceOffset(iFace + 1, 0); ++iQ)
                {
                    const tPoint p{point(iQ, 0), point(iQ, 1), point(iQ, 2)};
                    basis(iL, p, left);
                    if (faceSystem.a >= 0)
                    {
                        weighted = left;
                        for (int j = 0; j <= n; ++j) weighted.row(j) *= diagonal[j] * point(iQ, 6);
                        aL.noalias() += left.transpose() * weighted;
                    }
                    if (faceSystem.mean >= 0)
                        bL.noalias() += left.row(0).transpose() * (diagonal[0] * point(iQ, 6));
                    if (iR != UnInitIndex)
                    {
                        basis(iR, Detail::FacePointInCell(mesh, iFace, 1, p), right);
                        if (rotated) polynomial.Pullback(right, rightToLeft.transpose());
                        if (faceSystem.b >= 0) bLR.noalias() += weighted.transpose() * right;
                        if (faceSystem.a >= 0)
                        {
                            weighted = right;
                            for (int j = 0; j <= n; ++j) weighted.row(j) *= diagonal[j] * point(iQ, 6);
                            aR.noalias() += right.transpose() * weighted;
                        }
                        if (faceSystem.mean >= 0)
                            bR.noalias() += right.row(0).transpose() * (diagonal[0] * point(iQ, 6));
                    }
                }
                if (reverse && faceSystem.a >= 0)
                    aL.swap(aR);
                if (faceSystem.a >= 0)
                {
                    Eigen::Map<Matrix>(system[iFace].data() + faceSystem.a, n, n) = aL;
                    Eigen::Map<Matrix>(system[iFace].data() + faceSystem.a + n * n, n, n) = aR;
                }
                if (faceSystem.b >= 0)
                    Eigen::Map<Matrix>(system[iFace].data() + faceSystem.b, n, n) = bLR;
                if (rawSweep && storage.faceCoupling)
                    publishB(iFace, bLR);
                if (capabilities.wbap && iR != UnInitIndex)
                {
                    const tPoint centerL{cellCent(iL, 0), cellCent(iL, 1), cellCent(iL, 2)}, centerR{cellCent(iR, 0), cellCent(iR, 1), cellCent(iR, 2)};
                    basis(iR, Detail::OtherPointInCell(mesh, iFace, 1, centerL), right);
                    if (rotated) polynomial.Pullback(right, rightToLeft.transpose());
                    basis(iL, Detail::OtherPointInCell(mesh, iFace, 0, centerR), left);
                    if (rotated) polynomial.Pullback(left, rightToLeft);
                    secondaryL = right.bottomRows(n), secondaryR = left.bottomRows(n);
                    scaleSecondary(iL, secondaryL);
                    scaleSecondary(iR, secondaryR);
                    Eigen::Map<Matrix>(system[iFace].data() + faceSystem.secondary, n, n) = secondaryL;
                    Eigen::Map<Matrix>(system[iFace].data() + faceSystem.secondary + n * n, n, n) = secondaryR;
                } });
            }
            auto facesWrite = data->Unstructured().faces.Write();
            auto bOffsetsWrite = data->Unstructured().boundaryOffsets.Write(), bPointsWrite = data->Unstructured().boundaryPoints.Write();
            OptionalTableWriter matrixWrite(data->Unstructured().matrixAInvB), vectorWrite(data->Unstructured().vectorAInvB), secondaryWrite(data->Unstructured().secondary), injectionWrite(data->Unstructured().boundaryInjection);
            const auto faces = facesWrite.View<R::FixedRows<1>>();
            const auto bOffsets = bOffsetsWrite.View<R::FixedRows<1>>();
            const auto bPoints = bPointsWrite.View<R::FixedRows<4>>();
            const auto matrices = matrixWrite.values, vectors = vectorWrite.values, secondaries = secondaryWrite.values, injections = injectionWrite.values;
            {
                auto prefixStage = progress.Stage("VR/prefix");
                std::vector<index> entryBoundaryCounts(static_cast<size_t>(incidences));
                OMP::ForSetupRows(0, nCell, [&](index iCell)
                                  {
                index iEntry = offsets(iCell, 0);
                const auto c2f = topology.CellFaces(iCell);
                for (index slot = 0; slot < c2f.size(); ++slot, ++iEntry)
                {
                    const auto iFace = c2f[slot];
                    entryBoundaryCounts[size_t(iEntry)] =
                        topology.CellFaceOther(iCell, iFace, rowsize(slot)) == UnInitIndex
                            ? faceOffset(iFace + 1, 0) - faceOffset(iFace, 0)
                            : 0;
                } });
                const index publishedBoundaryCount = OMP::ExclusivePrefixRows(
                    incidences, [&](index row) noexcept
                    { return entryBoundaryCounts[size_t(row)]; },
                    [&](index row, index value) noexcept
                    { bOffsets(row, 0) = value; });
                DNDS_check_throw_info(publishedBoundaryCount == boundaryCount, "VR setup incidence count changed");
            }
            OptionalTableWriter conditionsWrite(data->Unstructured().inverseConditions);
            const auto conditions = conditionsWrite.values;
            data->inverseDiagnostics.cells = nCell;
            {
                auto setupStage = progress.Stage("VR/SVD-matrices");
                const auto boundaryFlags = metrics.BoundaryFlags();
                OMP::ForSetupRows(0, nCell, [&](index iCell)
                                  {
                // Setup scratch and Eigen decompositions belong to this cell.
                SmallMatrix A, inverse, left, rawMatrixScratch(n, n);
                Eigen::VectorXd rawVectorScratch(n);
                index iEntry = offsets(iCell, 0), iBoundary = bOffsets(iEntry, 0);
                A.setZero(n, n);
                const auto c2f = topology.CellFaces(iCell);
                if (!c2f.size()) A.setIdentity();
                if (!imported)
                {
                for (index slot = 0; faceSystem.a >= 0 && slot < c2f.size(); ++slot)
                {
                    const index iFace = c2f[slot];
                    const int side = topology.CellIsFaceBack(iCell, iFace, rowsize(slot)) ? 0 : 1;
                    A += Eigen::Map<const Matrix>(system[iFace].data() + faceSystem.a + side * n * n, n, n);
                    if (topology.CellFaceOther(iCell, iFace, rowsize(slot)) == iCell &&
                        Detail::OtherFrameInCell(mesh, iFace, side).isApprox(tGPoint::Identity(), 1e-14))
                    {
                        const Eigen::Map<const Matrix> B(system[iFace].data() + faceSystem.b, n, n);
                        if (side == 0) A -= B; else A -= B.transpose();
                    }
                }
                HardEigen::SVDInverseDiagnostics spectrum{};
                if (needInverse)
                    spectrum = HardEigen::EigenSVDInverse(A, inverse, settings.svdTolerance, settings.svdAbsoluteTolerance);
                if (capabilities.linearSystem)
                    Eigen::Map<Matrix>(localMatrices[iCell].data(), n, n) = A;
                if (capabilities.localPreconditioner || rawSweep)
                {
                    if (rawSweep && storage.inverseTriangle)
                    {
                        // Relative to this inverse's own scale, with no unit
                        // floor: a zero inverse requires exactly zero asymmetry.
                        const real norm = inverse.cwiseAbs().maxCoeff();
                        const real asymmetry = (inverse - inverse.transpose()).cwiseAbs().maxCoeff();
                        inverseSymmetry[size_t(iCell)] = inverse.allFinite() &&
                            asymmetry <= 128 * n * std::numeric_limits<real>::epsilon() * norm;
                    }
                    if (packInverse)
                        PublishMatrix(localInverse32Write.values, iCell, inverse, storage.inverseTriangle);
                    else
                        PublishMatrix(localInverses, iCell, inverse, rawSweep && storage.inverseTriangle);
                }
                if (capabilities.inverseDiagnostics)
                {
                    conditions(iCell, 0) = spectrum.rank;
                    conditions(iCell, 1) = spectrum.rawCondition;
                    conditions(iCell, 2) = spectrum.retainedCondition;
                    conditions(iCell, 3) = spectrum.relativeCutoff;
                }
                }
                index boundaryOrdinal = 0;
                for (index slot = 0; slot < c2f.size(); ++slot, ++iEntry)
                {
                    const index iFace = c2f[slot], other = topology.CellFaceOther(iCell, iFace, rowsize(slot));
                    const int side = topology.CellIsFaceBack(iCell, iFace, rowsize(slot)) ? 0 : 1;
                    faces(iEntry, 0) = iFace;
                    if (rawSweep && storage.faceCoupling)
                        faceSides(iEntry, 0) = uint8_t(side);
                    const tGPoint rotation = Detail::OtherFrameInCell(mesh, iFace, side);
                    Eigen::Map<tGPoint>(rotations[iEntry].data()) = rotation;
                    rotationActive(iEntry, 0) = !rotation.isApprox(tGPoint::Identity(), 1e-14);
                    if (capabilities.wbap && !imported)
                    {
                        auto secondary = Eigen::Map<Matrix>(secondaries[iEntry].data(), n, n);
                        secondary.setZero();
                        if (other != UnInitIndex)
                            secondary = Eigen::Map<const Matrix>(system[iFace].data() + faceSystem.secondary + side * n * n, n, n);
                        else if (boundaryFlags.MirrorsNext(iCell, boundaryOrdinal))
                        {
                            const tPoint center = Eigen::Map<const tPoint>(cellCent[iCell].data());
                            const tPoint faceCenter = Eigen::Map<const tPoint>(faceCent[iFace].data());
                            const auto reflection = boundaryFlags.Reflection(iFace);
                            basis(iCell, faceCenter + reflection * (center - faceCenter), left);
                            polynomial.Pullback(left, reflection);
                            secondary = left.bottomRows(n);
                            scaleSecondary(iCell, secondary);
                        }
                    }
                    if (!imported && (capabilities.sweeps || capabilities.linearSystem))
                    {
                        // Retain originals only when requested. A bounded local
                        // scratch block gives sweeps the same Map/product shape;
                        // it is never reconstructed from a truncated inverse.
                        auto rawM = Eigen::Map<Matrix>(capabilities.linearSystem ? rawMatrices[iEntry].data() : rawMatrixScratch.data(), n, n);
                        auto rawB = Eigen::Map<Eigen::VectorXd>(capabilities.linearSystem ? rawVectors[iEntry].data() : rawVectorScratch.data(), n);
                        rawM.setZero(), rawB.setZero();
                        if (other != UnInitIndex)
                        {
                            const Eigen::Map<const Matrix> B(system[iFace].data() + faceSystem.b, n, n);
                            if (other != iCell || !rotation.isApprox(tGPoint::Identity(), 1e-14))
                            {
                                if (side == 0) rawM = B; else rawM = B.transpose();
                            }
                            rawB = Eigen::Map<const Eigen::VectorXd>(system[iFace].data() + faceSystem.mean + side * n, n);
                        }
                        if (rawSweep)
                        {
                            if (!storage.faceCoupling)
                                publishB(iEntry, rawM);
                            for (int i = 0; i < n; ++i)
                                rawVectors(iEntry, i) = rawB[i];
                        }
                        else if (capabilities.sweeps)
                        {
                            if (matrices.ElementStride() == 1 && vectors.ElementStride() == 1)
                            {
                                auto M = Eigen::Map<Matrix>(matrices[iEntry].data(), n, n);
                                auto b = Eigen::Map<Eigen::VectorXd>(vectors[iEntry].data(), n);
                                M.setZero(), b.setZero();
                                if (other != UnInitIndex)
                                {
                                    if (other != iCell || !rotation.isApprox(tGPoint::Identity(), 1e-14))
                                        M.noalias() = inverse * rawM;
                                    b.noalias() = inverse * rawB;
                                }
                            }
                            else
                            {
                                SmallMatrix product;
                                Eigen::VectorXd productVector(n);
                                product.setZero(n, n), productVector.setZero();
                                if (other != UnInitIndex)
                                {
                                    if (other != iCell || !rotation.isApprox(tGPoint::Identity(), 1e-14))
                                        product.noalias() = inverse * rawM;
                                    productVector.noalias() = inverse * rawB;
                                }
                                PublishMatrix(matrices, iEntry, product);
                                for (int i = 0; i < n; ++i) vectors(iEntry, i) = productVector[i];
                            }
                        }
                    }
                    if (other == UnInitIndex)
                        for (index iQ = faceOffset(iFace, 0); iQ < faceOffset(iFace + 1, 0); ++iQ, ++iBoundary)
                        {
                            if (!imported && (capabilities.sweeps || capabilities.linearSystem))
                            {
                                basis(iCell, {point(iQ, 0), point(iQ, 1), point(iQ, 2)}, left);
                                auto rawInjection = Eigen::Map<Eigen::VectorXd>(capabilities.linearSystem ? rawInjections[iBoundary].data() : rawVectorScratch.data(), n);
                                rawInjection = left.row(0).transpose() * (system(iFace, faceSystem.boundaryWeight) * point(iQ, 6));
                                if (rawSweep)
                                    for (int i = 0; i < n; ++i)
                                        rawInjections(iBoundary, i) = rawInjection[i];
                                else if (capabilities.sweeps)
                                {
                                    if (injections.ElementStride() == 1)
                                        Eigen::Map<Eigen::VectorXd>(injections[iBoundary].data(), n).noalias() = inverse * rawInjection;
                                    else
                                    {
                                        const Eigen::VectorXd product = inverse * rawInjection;
                                        for (int i = 0; i < n; ++i) injections(iBoundary, i) = product[i];
                                    }
                                }
                            }
                            bPoints(iBoundary, 0) = iCell, bPoints(iBoundary, 1) = iFace;
                            bPoints(iBoundary, 2) = iQ - faceOffset(iFace, 0), bPoints(iBoundary, 3) = iQ;
                        }
                } });
            }
            DNDS_check_throw_info(std::find(inverseSymmetry.begin(), inverseSymmetry.end(), uint8_t(0)) == inverseSymmetry.end(),
                                  "local VR inverse is not symmetric to the packed-storage tolerance; full storage is required");
            // Deterministic controller merge after the team. These are setup
            // diagnostics, not atomics inside each inverse/face arithmetic path.
            for (index i = 0; i < incidences; ++i)
                data->hasRotatedPeriodicity |= bool(rotationActive(i, 0));
            if (capabilities.inverseDiagnostics && !inheritedDiagnostics)
                for (index iCell = 0; iCell < nCell; ++iCell)
                {
                    auto &summary = data->inverseDiagnostics;
                    const auto rank = index(conditions(iCell, 0));
                    const auto condition = conditions(iCell, 1);
                    summary.filteredCells += rank < n;
                    summary.discardedModes += n - rank;
                    summary.rankZeroCells += rank == 0;
                    ++summary.rankCounts[size_t(rank)];
                    if (condition > summary.maxCondition ||
                        (condition == summary.maxCondition && original(iCell, 0) < summary.maxConditionCell))
                    {
                        summary.maxCondition = condition;
                        summary.maxConditionCell = original(iCell, 0);
                    }
                }
            return data;
        }
    }

    VariationalReconstructionPlan VariationalReconstructionPlan::ConstructRecCoeff(FiniteVolumePlan metrics, ReconstructionSettings settings,
                                                                                   ReconstructionCapabilities capabilities,
                                                                                   Diagnostics::SetupProgress progress,
                                                                                   bool packRawMatricesOnHost)
    {
        if (metrics.IsCartesian())
            return ConstructCartesianRecCoeff(std::move(metrics), std::move(settings), capabilities, std::move(progress), packRawMatricesOnHost);
        return ConstructRecCoeffImpl(std::move(metrics), std::move(settings), capabilities, std::move(progress), packRawMatricesOnHost, {});
    }
    VariationalReconstructionPlan VariationalReconstructionPlan::ConstructRecCoeffImpl(FiniteVolumePlan metrics, ReconstructionSettings settings,
                                                                                       ReconstructionCapabilities capabilities, Diagnostics::SetupProgress progress, bool packRawMatricesOnHost,
                                                                                       std::unique_ptr<Detail::ReconstructionMigration> migration)
    {
        auto completeStage = progress.Stage("VR/complete");
        const auto geometry = metrics._data;
        const Input input{metrics, settings, capabilities, progress, packRawMatricesOnHost};
        const PreparationMode mode(input, ImportedRows(migration));
        int modes[]{mode.mask, -mode.mask};
        MPI_Allreduce(MPI_IN_PLACE, modes, 2, MPI_INT, MPI_MIN, geometry->communication->Communicator());
        DNDS_check_throw_info(modes[0] == -modes[1], "VR preparation capabilities differ between ranks");
        std::shared_ptr<Detail::ReconstructionData> data;
        geometry->communication->LocalStage([&]
                                            { data = Assemble(input, geometry, mode, ImportedRows(migration)); });
        Detail::InverseSummaries summaries;
        {
            auto setupStage = progress.Stage("VR/face-basis");
            geometry->communication->LocalStage([&]
                                                {
                Detail::PrepareFaceBasis(*data, *geometry);
                if (migration && migration->aggregateDiagnostics)
                    data->inverseDiagnostics = *migration->aggregateDiagnostics;
                else if (capabilities.inverseDiagnostics)
                {
                    summaries.Prepare(1);
                    summaries.Add(0, data->inverseDiagnostics);
                } });
        }
        summaries.Reduce(geometry->Unstructured().mesh->getMPI().comm);
        return VariationalReconstructionPlan(std::move(data));
    }

    std::vector<std::optional<VariationalReconstructionPlan>> Detail::ReconstructionPreparation::Build(
        const MPIInfo &control, const std::vector<std::optional<Input>> &slots)
    {
        std::vector<std::optional<GradientInput>> gradients;
        std::vector<std::optional<VariationalReconstructionPlan>> result;
        MPI::LocalStage(control, [&]
                        {
            gradients.resize(slots.size());
            result.resize(slots.size()); });
        auto plans = BuildOperators(control, slots, gradients);
        for (size_t i = 0; i < plans.size(); ++i)
            result[i] = std::move(plans[i].reconstruction);
        return result;
    }

    /// One occupied slot in the common controller. Prepare registers only
    /// local operands. The controller exchanges any requested parent rows
    /// before AssembleLocal reads them, then reduces all inverse diagnostics.
    struct Detail::ReconstructionPreparation::Member
    {
        size_t slot;
        const std::optional<Input> &sweep;
        const std::optional<GradientInput> &gradient;
        const FiniteVolumePlan &metrics;
        Operators &result;
        InverseSummaries &summaries;
        std::optional<GradientInput> tree;
        std::optional<PreparationMode> mode;
        std::unique_ptr<ReconstructionMigration> migration;

        Member(size_t i, const std::optional<Input> &input, const std::optional<GradientInput> &grad,
               Operators &result, InverseSummaries &summaries)
            : slot(i), sweep(input), gradient(grad), metrics(grad ? grad->metrics : input.value().metrics),
              result(result), summaries(summaries) {}

        DNDS_LOCAL_OPERATOR std::string Prepare(OptionalRef<ParentColumns> columns)
        {
            metrics.Validate();
            if (metrics.IsCartesian())
            {
                DNDS_check_throw_info(!sweep, "Cartesian VR must use the tree template request");
                // Normalize zones and wall controls on a private copy.
                return "Cartesian/" + CartesianOperatorPreparation::Describe(tree.emplace(*gradient));
            }
            DNDS_check_throw_info(!gradient || !gradient->vr, "tree templates require Cartesian metrics");
            std::string description = gradient ? "gradient" : "no-gradient";
            if (!sweep)
                return description;
            DNDS_check_throw_info(sweep->metrics._data == metrics._data && (!sweep->rebuild ||
                                                                            (!sweep->rebuild->IsCartesian() && sweep->rebuild->Mesh().DestinationMesh() == metrics.MeshOwner())),
                                  "grouped VR requires the prepared unstructured destination");
            if (sweep->migrationSource)
            {
                const auto started = MPI_Wtime();
                migration = PrepareMigration(*sweep, columns.value());
                if (sweep->seconds)
                    *sweep->seconds += MPI_Wtime() - started;
            }
            mode.emplace(*sweep, ImportedRows(migration));
            description += "/" + std::to_string(mode->mask);
            if (migration)
                description += "/migrate" + migration->signature;
            else
                description += sweep->migrationSource ? "/fallback" : sweep->rebuild ? "/rebuild"
                                                                                     : "/fresh";
            return description;
        }

        VariationalReconstructionPlan AssembleSweep()
        {
            const auto started = MPI_Wtime();
            auto completeStage = sweep->progress.Stage("VR/complete");
            if (migration)
                migration->Finish(*sweep->rebuild);
            else if (sweep->rebuild && !sweep->migrationSource)
                sweep->rebuild->Record("CFV/VR/operators", 0, false, "operator rebuild policy");
            auto data = Assemble(*sweep, metrics._data, *mode, ImportedRows(migration));
            {
                auto setupStage = sweep->progress.Stage("VR/face-basis");
                PrepareFaceBasis(*data, *metrics._data);
            }
            if (migration && migration->aggregateDiagnostics)
                data->inverseDiagnostics = *migration->aggregateDiagnostics;
            else if (sweep->capabilities.inverseDiagnostics)
                summaries.Add(slot, data->inverseDiagnostics);
            if (sweep->seconds)
                *sweep->seconds += MPI_Wtime() - started;
            return VariationalReconstructionPlan(std::move(data));
        }

        DNDS_LOCAL_OPERATOR void AssembleLocal()
        {
            if (tree)
            {
                const auto started = MPI_Wtime();
                auto plans = CartesianOperatorPreparation::AssembleLocal(*tree, summaries, slot);
                result.gradient.emplace(std::move(plans.gradient));
                result.reconstruction = std::move(plans.reconstruction);
                if (tree->seconds)
                    *tree->seconds += MPI_Wtime() - started;
                return;
            }
            if (sweep)
                result.reconstruction.emplace(AssembleSweep());
            if (gradient)
            {
                const auto started = MPI_Wtime();
                result.gradient.emplace(GradientPlan::Prepare(*metrics.MeshOwner(), metrics, gradient->method, gradient->cutoff,
                                                              gradient->progress, gradient->weighting, gradient->extrapolatedZones));
                if (gradient->seconds)
                    *gradient->seconds += MPI_Wtime() - started;
            }
        }
    };

    std::vector<Detail::ReconstructionPreparation::Operators> Detail::ReconstructionPreparation::BuildOperators(
        const MPIInfo &control, const std::vector<std::optional<Input>> &sweeps,
        const std::vector<std::optional<GradientInput>> &gradients)
    {
        const auto size = sweeps.size();
        const int n = size == gradients.size() && size <= size_t(INT_MAX / 4) ? int(size) : -1;
        enum
        {
            Count,
            NegativeCount,
            NoOperators,
            NoDiagnostics,
            NoImports
        };
        std::array<int, 5> extent{n, -n, 1, 1, 1};
        for (const auto &slot : sweeps)
            if (slot)
            {
                extent[NoOperators] = 0;
                if (slot->capabilities.inverseDiagnostics)
                    extent[NoDiagnostics] = 0;
                if (slot->migrationSource)
                    extent[NoImports] = 0;
            }
        for (const auto &slot : gradients)
            if (slot)
            {
                extent[NoOperators] = 0;
                if (slot->vr && slot->vr->capabilities.inverseDiagnostics)
                    extent[NoDiagnostics] = 0;
            }
        MPI::AllreduceInPlace<MPI::Reduction::Min>(extent, control.comm);
        DNDS_check_throw_info(extent[Count] >= 0 && extent[Count] == -extent[NegativeCount], "inconsistent FV operator slot counts");

        std::vector<Operators> result;
        std::vector<Member> members;
        std::vector<MPI::GroupDescription> groups;
        std::vector<ParentColumns> columns;
        struct Assembly
        {
            const MPIInfo &control;
            std::vector<std::reference_wrapper<Member>> members;
            InverseSummaries summaries;

            static InverseSummaries::Round Submit(Assembly &batch)
            {
                return {batch.summaries, batch.control.comm};
            }
        } batch{control, {}, {}};
        MPI::LocalStage(control, [&]
                        {
            result.resize(size);
            if (extent[NoOperators]) return;
            groups.resize(size);
            if (!extent[NoImports]) columns.resize(size);
            if (!extent[NoDiagnostics]) batch.summaries.Prepare(size);
            members.reserve(size);
            batch.members.reserve(size);
            for (size_t i = 0; i < size; ++i)
                if (gradients[i] || sweeps[i])
                {
                    auto &member = members.emplace_back(i, sweeps[i], gradients[i], result[i], batch.summaries);
                    batch.members.emplace_back(member);
                    OptionalRef<ParentColumns> parent;
                    if (sweeps[i] && sweeps[i]->migrationSource)
                        parent = std::ref(columns[i]);
                    auto description = member.Prepare(parent);
                    const MPIInfo group(member.metrics.Communicator());
                    for (const int rank : MPI::ControlRanks(group.comm, group.size, control.comm))
                        description += "/" + std::to_string(rank);
                    groups[i] = {group.size, group.rank == 0, std::move(description)};
                } }, "invalid FV gradient or reconstruction inputs on another rank");
        if (extent[NoOperators])
            return result;
        MPI::AgreeGroupDescriptions(control, groups);
        if (!extent[NoImports])
            ParentColumns::Exchange(control, columns);

        // All local operators complete before agreeing success or reducing
        // summaries, including on ranks without any local member.
        using Assemble = Geom::Setup::MeshPhase<&Member::AssembleLocal, Assembly>;
        Geom::Setup::RunMeshPhases<Assemble>(batch);
        return result;
    }
}
