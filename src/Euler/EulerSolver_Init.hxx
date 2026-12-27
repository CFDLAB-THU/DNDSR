/** @file EulerSolver_Init.hxx
 *  @brief Template implementation of EulerSolver::ReadMeshAndInitialize, the full
 *         solver initialization pipeline from mesh reading to evaluator setup.
 *
 *  Covers source-mesh reading, periodic boundary deduplication, partitioning,
 *  optional O1-to-O2 elevation and h-refinement bisection, optional partitioned
 *  mesh serialization, boundary mesh extraction, coordinate transforms,
 *  VFV (VariationalReconstruction) construction, wall distance computation,
 *  evaluator initialization, restart loading, and initial output.
 */
#pragma once

#include "Euler/EulerSolver.hpp"
#include "Euler/SpecialFields.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Config/ExprtkWrapper.hpp"
#include "Geom/Unstructured/UnstructuredMeshHelpers.hpp"
#include "Geom/Compat/LegacyFieldBridge.hpp"

namespace DNDS::Euler
{
    static const auto model = NS_SA;
    template <EulerModel model>
    void EulerSolver<model>::BuildReconstructionMask()
    {
        const auto &s = config.implicitReconstructionControl.reconstructionMask;
        DNDS_check_throw_info(!reconstructionMask_.father, "static reconstruction mask is already built");
        if (!s.enabled())
            return;

        std::set<Geom::t_index> boundaryIDs(s.boundaryIDs.begin(), s.boundaryIDs.end());
        for (const auto &name : s.boundaryNames)
        {
            auto id = pBCHandler->GetIDFromName(name);
            DNDS_check_throw_info(id != Geom::BC_ID_NULL && Geom::FaceIDIsExternalBC(id),
                                  fmt::format("reconstructionMask: unknown or non-external BC name [{}]", name));
            boundaryIDs.insert(id);
        }
        for (auto id : boundaryIDs)
            DNDS_check_throw_info(id != Geom::BC_ID_NULL && Geom::FaceIDIsExternalBC(id),
                                  fmt::format("reconstructionMask: invalid external BC face-zone ID {}", id));

        ExprtkWrapperEvaluator expression;
        if (!s.expression.empty())
        {
            expression.AddVector("x", 3);
            expression.Compile(s.expression);
        }
        vfv->BuildUDof(reconstructionMask_, 1);
        reconstructionMask_.setConstant(0);
        index nSelected = 0;
        int invalid = 0;
        for (index iCell = 0; iCell < mesh->NumCell(); ++iCell)
        {
            bool selected = false;
            if (expression.Compiled())
            {
                auto p = vfv->GetCellBary(iCell);
                for (int d = 0; d < 3; ++d)
                    expression.VarVec("x", d) = d < gDim ? p(d) : 0;
                const real value = expression.Evaluate();
                invalid |= !std::isfinite(value);
                selected = std::isfinite(value) && value != 0;
            }
            for (auto iFace : mesh->CellFaces(iCell))
                selected = selected || boundaryIDs.count(mesh->GetFaceZone(iFace)) != 0;
            reconstructionMask_[iCell](0) = selected ? 1.0 : 0.0;
            nSelected += selected;
        }
        int invalidAll = 0;
        MPI::Allreduce(&invalid, &invalidAll, 1, MPI_INT, MPI_MAX, mpi.comm);
        DNDS_check_throw_info(!invalidAll, "reconstructionMask expression returned a non-finite value on at least one cell");

        reconstructionMask_.trans.startPersistentPull();
        reconstructionMask_.trans.waitPersistentPull();
        for (index iCell = 0; iCell < reconstructionMask_.Size(); ++iCell)
            if (reconstructionMask_[iCell](0) != 0)
                reconstructionMaskedCells_.push_back(iCell);
        index nSelectedAll = 0;
        MPI::Allreduce(&nSelected, &nSelectedAll, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        if (mpi.rank == 0)
            log() << "Static reconstruction mask: " << nSelectedAll << " cells; all reconstruction modes zero" << std::endl;
    }

    DNDS_SWITCH_INTELLISENSE(template <EulerModel model>, )
    /** @brief Read the mesh, partition it, build solver data structures, and initialize the evaluator.
     *
     *  Complete initialization pipeline:
     *  1. Read the source mesh and partition it, or read a pre-partitioned mesh.
     *     Mode 1 requires the same MPI size; mode 2 repartitions H5 input.
     *  2. For source reads, optionally elevate mesh order (O1 to O2) and apply
     *     h-refinement bisection before solver preparation.
     *  3. Build primary ghost layers, faces, ghost N2CB, and optional serial output.
     *  4. Optionally smooth elevated nodes and build wall distance.
     *  5. If partitionMeshOnly is set, write the partitioned mesh and return
     *     before coordinate transforms, boundary mesh extraction, and solver setup.
     *  6. Extract boundary mesh, apply coordinate transforms/rectification, and
     *     build periodic/VTK connectivity.
     *  7. Construct VFV, initialize the EulerEvaluator, allocate arrays, and
     *     prepare restart/output state.
     */
    void EulerSolver<model>::ReadMeshAndInitialize()
    {
        DNDS_MPI_InsertCheck(mpi, "ReadMeshAndInitialize 1 nvars " + std::to_string(nVars));
        if (config.limiterControl.useLimiter && config.limiterControl.limiterProcedure == ReconstructionLimiter::LVR)
        {
            DNDS_check_throw_info(!config.implicitReconstructionControl.useExplicit,
                                  "limited variational reconstruction requires implicit reconstruction");
            DNDS_check_throw_info(config.implicitReconstructionControl.recLinearScheme == 0,
                                  "limited variational reconstruction requires recLinearScheme == 0");
            DNDS_check_throw_info(!config.implicitReconstructionControl.dampRecIncDTau,
                                  "limited variational reconstruction requires dampRecIncDTau == false");
            DNDS_check_throw_info(!config.limiterControl.preserveLimited,
                                  "limited variational reconstruction requires preserveLimited == false");
            DNDS_check_throw_info(config.vfvSettings.maxOrder > 1,
                                  "limited variational reconstruction requires vfvSettings.maxOrder > 1");
        }
        output_stamp = getTimeStamp(mpi);
        if (!config.dataIOControl.uniqueStamps)
            output_stamp = "";
        if (mpi.rank == 0)
            log() << "=== Got Time Stamp: [" << output_stamp << "] ===" << std::endl;
        // Debug::MPIDebugHold(mpi);

        int gDimLocal = gDim; //! or else the linker breaks down here (with clang++ or g++, -g -O0,2; c++ non-optimizer bug?)

        auto &BCHandler = *pBCHandler;

        DNDS_MAKE_SSP(mesh, mpi, gDimLocal);
        DNDS_MAKE_SSP(meshBnd, mpi, gDimLocal - 1);

        DNDS_MAKE_SSP(reader, mesh, 0);
        DNDS_MAKE_SSP(readerBnd, meshBnd, 0);
        DNDS_check_throw_info(config.dataIOControl.readMeshMode == 0 || config.dataIOControl.readMeshMode == 1 || config.dataIOControl.readMeshMode == 2,
                              "readMeshMode must be 0 (CGNS), 1 (HDF5 partitioned), or 2 (HDF5 distributed)");
        DNDS_check_throw_info(config.dataIOControl.outPltMode == 0 || config.dataIOControl.outPltMode == 1,
                              "outPltMode must be 0 or 1");
        auto getPartitionedMeshInput = [&]() -> std::string
        {
            std::string meshInput = config.dataIOControl.meshFilePartitionedInput.empty()
                                        ? Geom::MeshH5Path(
                                              config.dataIOControl.meshFile, mpi.size,
                                              config.dataIOControl.meshElevation,
                                              config.dataIOControl.meshDirectBisect)
                                        : config.dataIOControl.meshFilePartitionedInput;
            if (config.dataIOControl.meshPartitionedReaderType == "H5")
            {
                const std::string suffix = ".dnds.h5";
                if (meshInput.size() >= suffix.size() &&
                    meshInput.compare(meshInput.size() - suffix.size(), suffix.size(), suffix) == 0)
                    meshInput.resize(meshInput.size() - suffix.size());
            }
            else if (config.dataIOControl.meshPartitionedReaderType == "JSON")
            {
                const std::string suffix = ".dir";
                if (meshInput.size() >= suffix.size() &&
                    meshInput.compare(meshInput.size() - suffix.size(), suffix.size(), suffix) == 0)
                    meshInput.resize(meshInput.size() - suffix.size());
            }
            return meshInput;
        };
        Geom::PrepareMeshOptions prepOpts;
        prepOpts.reorderCells = config.dataIOControl.meshReorderCells;
#ifdef DNDS_USE_OMP
        prepOpts.reorderParts = std::max(get_env_DNDS_DIST_OMP_NUM_THREADS(), 1);
#else
        prepOpts.reorderParts = 1;
#endif
        prepOpts.buildSerialOut = (config.dataIOControl.outPltMode == 0);
        Geom::NativeOwnedMeshData ownedForPrepare;
        if (config.dataIOControl.readMeshMode == 0)
        {
            Geom::Periodicity frames;
            const std::array<Geom::tPoint, 3> translations{
                config.boundaryDefinition.PeriodicTranslation1,
                config.boundaryDefinition.PeriodicTranslation2,
                config.boundaryDefinition.PeriodicTranslation3};
            const std::array<Geom::tPoint, 3> centers{
                config.boundaryDefinition.PeriodicRotationCent1,
                config.boundaryDefinition.PeriodicRotationCent2,
                config.boundaryDefinition.PeriodicRotationCent3};
            const std::array<Geom::tPoint, 3> angles{
                config.boundaryDefinition.PeriodicRotationEulerAngles1,
                config.boundaryDefinition.PeriodicRotationEulerAngles2,
                config.boundaryDefinition.PeriodicRotationEulerAngles3};
            for (size_t group = 0; group < 3; ++group)
            {
                frames.translation[group + 1].map() = translations[group];
                frames.rotationCenter[group + 1].map() = centers[group];
                frames.rotation[group + 1].map() =
                    Geom::RotZ(angles[group][2]) * Geom::RotY(angles[group][1]) * Geom::RotX(angles[group][0]);
            }
            const Geom::NativePeriodicImportOptions periodic{
                frames, config.boundaryDefinition.periodicTolerance};
            auto nameMapper = [&](const std::string &name) -> Geom::t_index
            { return BCHandler.GetIDFromName(name); };
            const Geom::MeshAuditOptions audit{config.dataIOControl.meshAuditPersistentIdentity, config.dataIOControl.meshAuditClosure};
            ownedForPrepare = config.dataIOControl.meshFormat == 1
                                  ? Geom::ReadAndDeriveNativeMeshFromOpenFOAMOwned(
                                        mpi, config.dataIOControl.meshFile, config.dataIOControl.meshPartitionOptions,
                                        config.bcNameMapping, nameMapper, periodic, config.dataIOControl.meshElevation,
                                        config.dataIOControl.meshDirectBisect, 0, audit)
                                  : Geom::ReadAndDeriveNativeMeshFromCGNSOwned(
                                        mpi, gDimLocal, config.dataIOControl.meshFile, config.dataIOControl.meshPartitionOptions,
                                        nameMapper, periodic, config.dataIOControl.meshElevation,
                                        config.dataIOControl.meshDirectBisect, 0, audit);
        }
        else
            ownedForPrepare = Geom::ReadNativeMeshFromArchiveOwned(
                mpi, Serializer::SerializerFactory(config.dataIOControl.meshPartitionedReaderType),
                getPartitionedMeshInput(), config.dataIOControl.readMeshMode == 2,
                config.dataIOControl.meshPartitionOptions, 1, true);
        OMP::set_full_parallel_OMP();
        auto prepared = Geom::PrepareNativeMeshForSolverOwned(std::move(ownedForPrepare), mpi, prepOpts);
        mesh = Geom::UnstructuredMesh::FromNative(mpi, std::move(prepared));
        reader->mesh = mesh;
        if (prepOpts.buildSerialOut)
            reader->BuildSerialOut();

        // note: node2cell may contain negative entries for ghost nodes
        // whose cell neighbors are not in the local partition.
        // The old code checked iCell >= 0 here but only for NumNode()
        // (father nodes), not NumNodeProc() (father + son).

        if (config.dataIOControl.meshElevation == 1 && config.dataIOControl.readMeshMode == 0)
        {
            mesh->elevationInfo.nIter = config.dataIOControl.meshElevationIter;
            mesh->elevationInfo.nSearch = config.dataIOControl.meshElevationNSearch;
            mesh->elevationInfo.RBFRadius = config.dataIOControl.meshElevationRBFRadius;
            mesh->elevationInfo.RBFPower = config.dataIOControl.meshElevationRBFPower;
            mesh->elevationInfo.kernel = config.dataIOControl.meshElevationRBFKernel;
            mesh->elevationInfo.MaxIncludedAngle = config.dataIOControl.meshElevationMaxIncludedAngle;
            mesh->elevationInfo.refDWall = config.dataIOControl.meshElevationRefDWall;
            mesh->ElevatedNodesGetBoundarySmooth(
                [&](Geom::t_index bndId)
                {
                    auto bType = pBCHandler->GetTypeFromID(bndId);
                    if (bType == BCWall || bType == BCWallIsothermal)
                        return true;
                    if (config.dataIOControl.meshElevationBoundaryMode == 1 &&
                        (bType == BCWallInvis || bType == BCSym))
                        return true;
                    return false;
                });
            if (config.dataIOControl.meshElevationInternalSmoother == 0)
                mesh->ElevatedNodesSolveInternalSmooth();
            else if (config.dataIOControl.meshElevationInternalSmoother == 1)
                mesh->ElevatedNodesSolveInternalSmoothV1();
            else if (config.dataIOControl.meshElevationInternalSmoother == 2)
                mesh->ElevatedNodesSolveInternalSmoothV2();
            else if (config.dataIOControl.meshElevationInternalSmoother == -1)
            {
                if (mpi.rank == 0)
                    log() << " WARNING !!! Not Smoothing internal, abandoning boundary smooth displacements" << std::endl;
            }
            else
                DNDS_check_throw_info(false, "meshElevationInternalSmoother must be -1, 0, 1, or 2");
        }

        auto buildNodeWallDist = [&]
        {
            // Wall distance is built before partition-only serialization and
            // before solver-only coordinate transforms so serialized meshes keep
            // a distance field in the same frame as the stored coordinates.
            // Rigid transforms below transport directional vectors; snapping
            // invalidates them and triggers a rebuild in the final geometry.
            mesh->BuildNodeWallDist(
                [pBCHandler = pBCHandler](Geom::t_index id)
                {
                    auto euler_bc_type = pBCHandler->GetTypeFromID(id);
                    return static_cast<bool>(euler_bc_type == Euler::BCWall || euler_bc_type == Euler::BCWallIsothermal);
                },
                config.dataIOControl.meshWallDistOptions);
        };
        if (config.dataIOControl.meshBuildWallDist)
            buildNodeWallDist();

        if (config.timeMarchControl.partitionMeshOnly)
        {
            std::string meshOutName = Geom::MeshH5Path(
                config.dataIOControl.meshFile, mpi.size,
                config.dataIOControl.meshElevation,
                config.dataIOControl.meshDirectBisect);
            Geom::SerializeMesh(*mesh, meshOutName, config.dataIOControl.meshPartitionedWriter);
            return; // Partition-only output intentionally skips coordinate transforms and solver setup.
        }

        Geom::BuildBndMesh(*mesh, *meshBnd, *readerBnd,
                           config.dataIOControl.outPltMode == 0);

        if (config.dataIOControl.meshRotZ != 0.0)
        {
            real rz = config.dataIOControl.meshRotZ / 180.0 * pi;
            Eigen::Matrix3d Rz{
                {std::cos(rz), -std::sin(rz), 0},
                {std::sin(rz), std::cos(rz), 0},
                {0, 0, 1},
            };
            mesh->ApplyGeometryTransform(Rz, 1.0);
            meshBnd->ApplyGeometryTransform(Rz, 1.0);
        }
        if (config.dataIOControl.meshScale != 1.0)
        {
            const auto scale = config.dataIOControl.meshScale;
            mesh->ApplyGeometryTransform(Eigen::Matrix3d::Identity(), scale);
            meshBnd->ApplyGeometryTransform(Eigen::Matrix3d::Identity(), scale);
        }
        const bool hadNodeWallDist = mesh->CurrentNativeRequirements().wallDistance;
        if (config.dataIOControl.rectifyNearPlane)
        {
            mesh->RectifyNearPlaneCoordinates(config.dataIOControl.rectifyNearPlane,
                                              config.dataIOControl.rectifyNearPlaneThres);
            meshBnd->RectifyNearPlaneCoordinates(config.dataIOControl.rectifyNearPlane,
                                                 config.dataIOControl.rectifyNearPlaneThres);
        }
        auto symmetryComponent = [&](Geom::t_index zone) -> int
        {
            if (pBCHandler->GetTypeFromID(zone) != BCSym)
                return 0;
            auto component = pBCHandler->GetFlagFromID(zone, "rectifyOpt");
            return component >= 1 && component <= 3 ? component : 0;
        };
        mesh->RectifyBoundaryCoordinates(symmetryComponent, true);
        meshBnd->RectifyBoundaryCoordinates(symmetryComponent, false);
        // Retain the pre-partition-only build point above. Normal solver setup
        // also refreshes loaded or freshly built vectors when snapping changed
        // the geometry; no pre-snap directional field reaches the evaluator.
        if (hadNodeWallDist && !mesh->CurrentNativeRequirements().wallDistance)
            buildNodeWallDist();
        // Output descriptors retain coordinates from their construction
        // epoch. Rebuild after smoothing/transforms before binding output fields.
        // Native writers create periodic image connectivity in output scratch.
        if (config.dataIOControl.outPltMode == 0)
        {
            reader->BuildSerialOut();
            readerBnd->BuildSerialOut();
        }

        // *demo code
        // mesh->PrintMeshCGNS("test.cgns", [&](Geom::t_index i)
        //                     { return BCHandler.GetNameFormID(i); }, BCHandler.GetAllNames());

        DNDS_MAKE_SSP(vfv, mpi, mesh);
        vfv->parseSettings(config.vfvSettings);
        if (vfv->SetAxisSymmetric(config.others.axisSymmetric) && mpi.rank == 0)
            log() << "EulerSolver === Using Axis Symmetric" << std::endl;
        TEval::InitializeFV(mesh, vfv, pBCHandler);
        BuildReconstructionMask();
        if (config.others.printRecMatrix)
        {
            auto serializerP = config.others.recMatrixWriter.BuildSerializer(mpi);
            std::string fName = config.dataIOControl.getOutPltName() + "_RecMatrix";
            auto [fNameMod, partPath] = config.others.recMatrixWriter.ModifyFilePath(fName, mpi, "part_%d", true);
            serializerP->OpenFile(partPath, false);
            vfv->WriteSerializeRecMatrix(serializerP);
            serializerP->CloseFile();
        }

        vfv->BuildUDof(u, nVars);
        vfv->BuildUDof(uIncBufODE, nVars);
        if (config.timeAverageControl.enabled)
        {
            vfv->BuildUDof(wAveraged, nVars);
            vfv->BuildUDof(uAveraged, nVars);
        }
        uPool.resizeInit(3,
                         [&](ArrayDOFV<nVarsFixed> &uu)
                         { vfv->BuildUDof(uu, nVars); });

        vfv->BuildURec(uRec, nVars);
        if (config.timeMarchControl.timeMarchIsTwoStage())
            vfv->BuildURec(uRec1, nVars);
        vfv->BuildURec(uRecLimited, nVars);
        vfv->BuildURec(uRecNew, nVars);
        vfv->BuildURec(uRecNew1, nVars);
        vfv->BuildURec(uRecB, nVars);
        vfv->BuildURec(uRecB1, nVars);
        vfv->BuildURec(uRecOld, nVars);
        vfv->BuildScalar(ifUseLimiter);
        // No target buffers or diagnostic MPI layouts for conventional limiting.
        if (config.limiterControl.useLimiter && config.limiterControl.limiterProcedure == ReconstructionLimiter::LVR)
        {
            vfv->BuildURec(uRecO2, nVars);
            vfv->BuildUDof(lvrAlpha_, 1);
            vfv->BuildUDof(lvrBranchAlpha_, 4);
            vfv->BuildUDof(lvrDensityJump_, 1);
            vfv->BuildUDof(lvrPressureJump_, 1);
            vfv->BuildUDof(lvrCompression_, 1);
            vfv->BuildUDof(lvrO2Beta_, 1);
            lvrAlpha_.setConstant(0.0);
            lvrBranchAlpha_.setConstant(0.0);
            lvrDensityJump_.setConstant(0.0);
            lvrPressureJump_.setConstant(0.0);
            lvrCompression_.setConstant(0.0);
            lvrO2Beta_.setConstant(1.0);
        }
        vfv->BuildUDof(betaPP, 1);
        vfv->BuildUDof(alphaPP, 1);
        vfv->BuildUDof(alphaPP_tmp, 1);
        vfv->BuildUDof(dTauTmp, 1);
        vfv->BuildUDof(cellT_warm_, 1);
        vfv->BuildUDof(reactiveSplitChi_, 1);
        vfv->BuildUDof(reactiveSplitChemicalStep_, 1);
        vfv->BuildUDof(reactiveSplitDiffusiveStep_, 1);
        vfv->BuildUDof(reactiveSplitShockSensor_, 1);
        vfv->BuildUDof(reactiveSplitCoupledScore_, 1);
        vfv->BuildUDof(reactiveSplitStiffnessStep_, 1);
        reactiveSplitChi_.setConstant(config.timeMarchControl.sourceStrangSplitting == 1 ? 1.0 : 0.0);
        reactiveSplitChemicalStep_.setConstant(0.0);
        reactiveSplitDiffusiveStep_.setConstant(0.0);
        reactiveSplitShockSensor_.setConstant(0.0);
        reactiveSplitCoupledScore_.setConstant(0.0);
        reactiveSplitStiffnessStep_.setConstant(0.0);
        betaPP.setConstant(1.0);
        alphaPP.setConstant(1.0);
        if (config.timeMarchControl.timeMarchIsTwoStage())
        {
            vfv->BuildUDof(betaPP1, 1);
            vfv->BuildUDof(alphaPP1, 1);
            betaPP1.setConstant(1.0);
            alphaPP1.setConstant(1.0);
        }
        if (config.implicitReconstructionControl.storeRecInc)
        {
            vfv->BuildURec(uRecInc, nVars);
            if (config.timeMarchControl.timeMarchIsTwoStage())
                vfv->BuildURec(uRecInc1, nVars);
        }

        DNDS_MPI_InsertCheck(mpi, "ReadMeshAndInitialize 2 nvars " + std::to_string(nVars));
        /*******************************/
        // initialize pEval
        DNDS_MAKE_SSP(pEval, mesh, vfv, pBCHandler, config.eulerSettings, nVars);
        EulerEvaluator<model> &eval = *pEval;

        if (mpi.rank == 0)
            eval.phys().printInfo(log());

        // Reactive flow requires full-block Jacobian for chemical coupling
        int jacMode = eval.settings.useScalarJacobian ? 0 : 1;
        if (eval.settings.reactiveFlow.enabled)
        {
            DNDS_check_throw_info(!eval.settings.useScalarJacobian,
                                  "reactive flow requires useScalarJacobian=false");
            jacMode = 1;
        }

        JD.SetModeAndInit(jacMode, nVars, u);
        JSource.SetModeAndInit(jacMode, nVars, u);
        if (config.timeMarchControl.timeMarchIsTwoStage())
        {
            JD1.SetModeAndInit(jacMode, nVars, u);
            JSource1.SetModeAndInit(jacMode, nVars, u);
        }
        JDTmp.SetModeAndInit(jacMode, nVars, u);
        JSourceTmp.SetModeAndInit(jacMode, nVars, u);
        /*******************************/
        // ** initialize output Array

        DNDS_MPI_InsertCheck(mpi, "ReadMeshAndInitialize 3 nvars " + std::to_string(nVars));

        // update output number
        DNDS_check_throw_info(config.dataIOControl.outCellScalarNames.size() < 128,
                              "outCellScalarNames must have fewer than 128 entries");
        nOUTS += config.dataIOControl.outCellScalarNames.size();

        DNDS_check_throw_info(config.dataIOControl.outBndScalarNames.size() < 128,
                              "outBndScalarNames must have fewer than 128 entries");
        nOUTSBnd += config.dataIOControl.outBndScalarNames.size();

        DNDS_check_throw_info(config.dataIOControl.outAtCellData || config.dataIOControl.outAtPointData,
                              "at least one of outAtCellData or outAtPointData must be enabled");
        DNDS_check_throw_info(config.dataIOControl.outPltVTKFormat || config.dataIOControl.outPltTecplotFormat || config.dataIOControl.outPltVTKHDFFormat,
                              "at least one output format must be enabled");
        DNDS_MAKE_SSP(outDistBnd, mpi);
        outDistBnd->Resize(meshBnd->NumCell(), nOUTSBnd);

        if (config.dataIOControl.outAtCellData)
        {
            DNDS_MAKE_SSP(outDist, mpi);
            outDist->Resize(mesh->NumCell(), nOUTS);
        }
        if (config.dataIOControl.outAtPointData)
        {
            DNDS_MAKE_SSP(outDistPoint, mpi);
            outDistPoint->Resize(mesh->NumNode(), nOUTSPoint);
            DNDS_assert(nOUTSPoint >= nVars);

            outDistPointPair.father = outDistPoint;
            DNDS_MAKE_SSP(outDistPointPair.son, mpi);
            outDistPointPair.TransAttach();
            Geom::LegacyFieldBridge::BorrowIndexing(outDistPointPair.trans, mesh->Entities(Geom::EntityKind::Node));
            outDistPointPair.trans.createMPITypes();
            outDistPointPair.trans.initPersistentPull();
        }

        if (config.dataIOControl.outPltMode == 0)
        {
            //! serial mesh specific output method
            DNDS_MAKE_SSP(outSerialBnd, mpi);
            outDist2SerialTransBnd.setFatherSon(outDistBnd, outSerialBnd);
            DNDS_assert(readerBnd->mode == Geom::MeshReaderMode::SerialOutput);
            readerBnd->nativeSerialOutput->BorrowCellIndexing(outDist2SerialTransBnd);
            outDist2SerialTransBnd.createMPITypes();
            outDist2SerialTransBnd.initPersistentPull();

            if (config.dataIOControl.outAtCellData)
            {
                DNDS_MAKE_SSP(outSerial, mpi);
                outDist2SerialTrans.setFatherSon(outDist, outSerial);
                DNDS_assert(reader->mode == Geom::MeshReaderMode::SerialOutput);
                reader->nativeSerialOutput->BorrowCellIndexing(outDist2SerialTrans);
                outDist2SerialTrans.createMPITypes();
                outDist2SerialTrans.initPersistentPull();
            }
            if (config.dataIOControl.outAtPointData)
            {
                DNDS_MAKE_SSP(outSerialPoint, mpi);
                outDist2SerialTransPoint.setFatherSon(outDistPoint, outSerialPoint);
                DNDS_assert(reader->mode == Geom::MeshReaderMode::SerialOutput);
                reader->nativeSerialOutput->BorrowNodeIndexing(outDist2SerialTransPoint);
                outDist2SerialTransPoint.createMPITypes();
                outDist2SerialTransPoint.initPersistentPull();
            }
        }
        DNDS_MPI_InsertCheck(mpi, "ReadMeshAndInitialize -1 nvars " + std::to_string(nVars));
    }

    DNDS_SWITCH_INTELLISENSE(template <EulerModel model>, )
    bool EulerSolver<model>::functor_fstop(int iter, ArrayDOFV<nVarsFixed> &cres, int iStep, RunningEnvironment &runningEnvironment)
    {
        using namespace std::literals;
        DNDS_EULERSOLVER_RUNNINGENV_GET_REF_LIST
        iterAll++;
        // auto &uRecC = config.timeMarchControl.timeMarchIsTwoStage() && uPos == 1 ? uRec1 : uRec;

        // auto &uRecC = config.timeMarchControl.timeMarchIsTwoStage() && uPos == 1 ? uRec1 : uRec;

        bool useRHSasResBase = !config.timeMarchControl.steadyQuit && config.convergenceControl.resBaseType == 1;

        Eigen::VectorFMTSafe<real, -1> res(nVars);
        eval.EvaluateNorm(res, cres, config.convergenceControl.normOrd, config.convergenceControl.useVolWiseResidual);
        if (config.convergenceControl.mergeMultiResidual == 1 && config.timeMarchControl.timeMarchIsTwoStage())
        {
            Eigen::VectorFMTSafe<real, -1> res1(nVars);
            eval.EvaluateNorm(res1, ode->getRES(1), config.convergenceControl.normOrd, config.convergenceControl.useVolWiseResidual);
            res += res1;
            res *= 0.5;
        }

        Eigen::VectorFMTSafe<real, -1> resBaseNorm = res;

        if (iter == 1)
            resBaseCInternal.setZero();

        if (useRHSasResBase)
        {
            if (iter == 1)
            {
                Eigen::VectorFMTSafe<real, -1> rhsBaseNorm(nVars);
                eval.EvaluateNorm(rhsBaseNorm, ode->getLatestRHS(), 1, config.convergenceControl.useVolWiseResidual);
                resBaseCInternal = rhsBaseNorm;
            }
            // {
            //     resBaseNorm = resBaseCInternal; // using Only RHS no res
            // }
        }

        // if (iter == 1 && iStep == 1)
        // * using 1st rk step for reference

        resBaseCInternal = resBaseCInternal.array().max(resBaseNorm.array()); //! using max !

        Eigen::VectorFMTSafe<real, -1> resRel = (res.array() / (resBaseCInternal.array() + verySmallReal)).matrix();
        bool ifStop = resRel(0) < config.convergenceControl.rhsThresholdInternal; // ! using only rho's residual
        if (config.convergenceControl.useCLDriver)
            ifStop = ifStop && eval.pCLDriver->ConvergedAtTarget();
        if (iter < config.convergenceControl.nTimeStepInternalMin)
            ifStop = false;
        auto [CLCur, CDCur, AOACur] = eval.CLDriverGetIntegrationUpdate(iter);
        if (iter % config.outputControl.nConsoleCheckInternal == 0 || iter > config.convergenceControl.nTimeStepInternal || ifStop)
        {
            // Compute per-component min/max of u (MPI collective, all ranks)
            Eigen::VectorFMTSafe<real, -1> uMinVec(nVars), uMaxVec(nVars);
            eval.EvaluateMinMax(uMinVec, uMaxVec, u);

            // Build console string only if format references {uMinMax}
            std::string uMinMaxStr;
            {
                std::string fmtScan;
                for (auto &s : config.outputControl.consoleMainOutputFormatInternal)
                    fmtScan += s;
                if (fmtScan.find("{uMinMax}") != std::string::npos && mpi.rank == 0)
                {
                    std::ostringstream oss;
                    oss << std::scientific << std::setprecision(10) << "[";
                    for (int v = 0; v < nVars; v++)
                    {
                        if (v)
                            oss << ", ";
                        oss << eval.dofLabel(v) << ":" << uMinVec(v) << "|" << uMaxVec(v);
                    }
                    oss << "]";
                    uMinMaxStr = oss.str();
                }
            }

            double tWall = MPI_Wtime();
            real telapsed = MPI_Wtime() - tstartInternal;
            bool useCollectiveTimer = config.outputControl.useCollectiveTimer;
            real tcomm = Timer().getTimerColOrLoc(PerformanceTimer::Comm, mpi, useCollectiveTimer);
            real tLimiterA = Timer().getTimerColOrLoc(PerformanceTimer::LimiterA, mpi, useCollectiveTimer);
            real tLimiterB = Timer().getTimerColOrLoc(PerformanceTimer::LimiterB, mpi, useCollectiveTimer);
            real trhs = Timer().getTimerColOrLoc(PerformanceTimer::RHS, mpi, useCollectiveTimer);
            real trec = Timer().getTimerColOrLoc(PerformanceTimer::Reconstruction, mpi, useCollectiveTimer);
            real tLim = Timer().getTimerColOrLoc(PerformanceTimer::Limiter, mpi, useCollectiveTimer);
            real tPP = Timer().getTimerColOrLoc(PerformanceTimer::Positivity, mpi, useCollectiveTimer);
            auto [telapsedM, telapsedS] = tInternalStats["t"].update(telapsed).get();
            auto [tcommM, tcommS] = tInternalStats["c"].update(tcomm).get();
            auto [trhsM, trhsS] = tInternalStats["r"].update(trhs).get();
            auto [trecM, trecS] = tInternalStats["v"].update(trec).get();
            auto [tLimM, tLimS] = tInternalStats["l"].update(tLim).get();
            auto [tPPrM, tPPrS] = tInternalStats["p"].update(tPP).get();

            if (mpi.rank == 0)
            {
                auto fmt = log().flags();
                std::string formatStringMain = "";
                for (auto &s : config.outputControl.consoleMainOutputFormatInternal)
                    formatStringMain += s;
                log() << fmt::format(formatStringMain +
                                         "  "s +
                                         (config.outputControl.consoleOutputMode == 1
                                              ? "WallFlux {termYellow}{wallFlux:.6e}{termReset} CL,CD,AoA [{CLCur:.6e},{CDCur:.6e},{AOACur:.2e}]"s
                                              : ""s),
                                     DNDS_FMT_ARG(step),
                                     DNDS_FMT_ARG(iStep),
                                     DNDS_FMT_ARG(iter),
                                     DNDS_FMT_ARG(iterAll),
                                     fmt::arg("resRel", resRel.transpose()),
                                     fmt::arg("wallFlux", eval.fluxWallSum.transpose()),
                                     DNDS_FMT_ARG(tSimu),
                                     DNDS_FMT_ARG(curDtImplicit),
                                     DNDS_FMT_ARG(curDtMin),
                                     DNDS_FMT_ARG(CFLNow),
                                     DNDS_FMT_ARG(nLimInc),
                                     DNDS_FMT_ARG(alphaMinInc),
                                     DNDS_FMT_ARG(nLimBeta),
                                     DNDS_FMT_ARG(minBeta),
                                     DNDS_FMT_ARG(nLimAlpha),
                                     DNDS_FMT_ARG(minAlpha),
                                     DNDS_FMT_ARG(telapsed), DNDS_FMT_ARG(telapsedM),
                                     DNDS_FMT_ARG(trec), DNDS_FMT_ARG(trecM),
                                     DNDS_FMT_ARG(trhs), DNDS_FMT_ARG(trhsM),
                                     DNDS_FMT_ARG(tcomm), DNDS_FMT_ARG(tcommM),
                                     DNDS_FMT_ARG(tLim), DNDS_FMT_ARG(tLimM),
                                     DNDS_FMT_ARG(tPP), DNDS_FMT_ARG(tPPrM),
                                     DNDS_FMT_ARG(tLimiterA),
                                     DNDS_FMT_ARG(tLimiterB),
                                     DNDS_FMT_ARG(tWall),
                                     DNDS_FMT_ARG(CLCur),
                                     DNDS_FMT_ARG(CDCur),
                                     DNDS_FMT_ARG(AOACur),
                                     fmt::arg("termRed", TermColor::Red),
                                     fmt::arg("termBlue", TermColor::Blue),
                                     fmt::arg("termGreen", TermColor::Green),
                                     fmt::arg("termCyan", TermColor::Cyan),
                                     fmt::arg("termYellow", TermColor::Yellow),
                                     fmt::arg("termBold", TermColor::Bold),
                                     fmt::arg("termReset", TermColor::Reset),
                                     fmt::arg("uMinMax", uMinMaxStr));
                log() << std::endl;
                log().setf(fmt);

                // std::string delimC = " ";
                // logErr
                //     << std::left
                //     << step << delimC
                //     << std::left
                //     << iter << delimC
                //     << std::left
                //     << std::setprecision(config.outputControl.nPrecisionLog) << std::scientific
                //     << res.transpose() << delimC
                //     << tSimu << delimC
                //     << curDtMin << delimC
                //     << real(eval.nFaceReducedOrder) << delimC
                //     << eval.fluxWallSum.transpose() << delimC
                //     << (nLimInc) << delimC << (alphaMinInc) << delimC
                //     << (nLimBeta) << delimC << (minBeta) << delimC
                //     << (nLimAlpha) << delimC << (minAlpha) << delimC
                //     << std::endl;

                // std::vector<std::string> logfileOutputTitles{
                //     "step", "iStep", "iterAll", "iter", "tSimu",
                //     "res", "curDtImplicit", "curDtMin", "CFLNow",
                //     "nLimInc", "alphaMinInc",
                //     "nLimBeta", "minBeta",
                //     "nLimAlpha", "minAlpha",
                //     "tWall", "telapsed", "trec", "trhs", "tcomm", "tLim", "tLimiterA", "tLimiterB",
                //     "fluxWall", "CL", "CD", "AoA"};
                auto &fluxWall = eval.fluxWallSum;
                auto &logErrVal = std::get<1>(logErr);
#define DNDS_FILL_IN_LOG_ERR_VAL(v) FillLogValue(logErrVal, #v, v)
                DNDS_FILL_IN_LOG_ERR_VAL(step);
                DNDS_FILL_IN_LOG_ERR_VAL(iStep);
                DNDS_FILL_IN_LOG_ERR_VAL(iterAll);
                DNDS_FILL_IN_LOG_ERR_VAL(iter);
                DNDS_FILL_IN_LOG_ERR_VAL(tSimu);
                DNDS_FILL_IN_LOG_ERR_VAL(res);
                DNDS_FILL_IN_LOG_ERR_VAL(curDtImplicit);
                DNDS_FILL_IN_LOG_ERR_VAL(curDtMin);
                DNDS_FILL_IN_LOG_ERR_VAL(CFLNow);

                DNDS_FILL_IN_LOG_ERR_VAL(nLimInc);
                DNDS_FILL_IN_LOG_ERR_VAL(alphaMinInc);
                DNDS_FILL_IN_LOG_ERR_VAL(nLimBeta);
                DNDS_FILL_IN_LOG_ERR_VAL(minBeta);
                DNDS_FILL_IN_LOG_ERR_VAL(nLimAlpha);
                DNDS_FILL_IN_LOG_ERR_VAL(minAlpha);

                DNDS_FILL_IN_LOG_ERR_VAL(tWall);
                DNDS_FILL_IN_LOG_ERR_VAL(telapsed);
                DNDS_FILL_IN_LOG_ERR_VAL(trec);
                DNDS_FILL_IN_LOG_ERR_VAL(trhs);
                DNDS_FILL_IN_LOG_ERR_VAL(tcomm);
                DNDS_FILL_IN_LOG_ERR_VAL(tLim);
                DNDS_FILL_IN_LOG_ERR_VAL(tLimiterA);
                DNDS_FILL_IN_LOG_ERR_VAL(tLimiterB);

                DNDS_FILL_IN_LOG_ERR_VAL(fluxWall);
                for (int v = 0; v < nVars; v++)
                {
                    logErrVal["uMin_" + eval.dofLabel(v)] = uMinVec(v);
                    logErrVal["uMax_" + eval.dofLabel(v)] = uMaxVec(v);
                }
                real CL{CLCur}, CD{CDCur}, AoA(AOACur);
                DNDS_FILL_IN_LOG_ERR_VAL(CL);
                DNDS_FILL_IN_LOG_ERR_VAL(CD);
                DNDS_FILL_IN_LOG_ERR_VAL(AoA);
#undef DNDS_FILL_IN_LOG_ERR_VAL

                std::get<0>(logErr)->WriteLine(std::get<1>(logErr), config.outputControl.nPrecisionLog);

                FillLogValue(logErrVal, "step", step);

                eval.ConsoleOutputBndIntegrations();
                eval.BndIntegrationLogWriteLine(
                    config.dataIOControl.getOutLogName() + "_" + output_stamp,
                    step, iStep, iter);
            }
            tstartInternal = MPI_Wtime();
            Timer().clearAllTimer();
        }

        if (iter % config.outputControl.nDataOutInternal == 0)
        {
            eval.FixUMaxFilter(u);
            PrintData(
                config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + std::to_string(step) + "_" + std::to_string(iter),
                config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + std::to_string(step), // internal series
                [&](index iCell)
                { return ode->getLatestRHS()[iCell](0); },
                addOutList,
                addBndOutList,
                eval, tSimu);
            eval.PrintBCProfiles(config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + std::to_string(step),
                                 u, uRec);
        }
        if ((iter % config.outputControl.nDataOutCInternal == 0) &&
            !(config.outputControl.lazyCoverDataOutput && (iter % config.outputControl.nDataOutInternal == 0)))
        {
            eval.FixUMaxFilter(u);
            PrintData(
                config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + "C",
                "",
                [&](index iCell)
                { return ode->getLatestRHS()[iCell](0); },
                addOutList,
                addBndOutList,
                eval, tSimu);
            eval.PrintBCProfiles(config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + "C",
                                 u, uRec);
        }
        if (iter % config.outputControl.nRestartOutInternal == 0)
        {
            config.restartState.iStep = step;
            config.restartState.iStepInternal = iter;
            PrintRestart(config.dataIOControl.getOutRestartName() + "_" + output_stamp + "_" + std::to_string(step) + "_" + std::to_string(iter));
        }
        if ((iter % config.outputControl.nRestartOutCInternal == 0) &&
            !(config.outputControl.lazyCoverDataOutput && (iter % config.outputControl.nRestartOutInternal == 0)))
        {
            config.restartState.iStep = step;
            config.restartState.iStepInternal = iter;
            PrintRestart(config.dataIOControl.getOutRestartName() + "_" + output_stamp + "_" + "C");
        }
        if (iter >= config.implicitCFLControl.nCFLRampStart && iter <= config.implicitCFLControl.nCFLRampLength + config.implicitCFLControl.nCFLRampStart)
        {
            real inter = real(iter - config.implicitCFLControl.nCFLRampStart) / config.implicitCFLControl.nCFLRampLength;
            real logCFL = std::log(config.implicitCFLControl.CFL) + (std::log(config.implicitCFLControl.CFLRampEnd / config.implicitCFLControl.CFL) * inter);
            CFLNow = std::exp(logCFL);
        }
        if (ifStop || iter > config.convergenceControl.nTimeStepInternal) //! TODO: reconstruct the framework of ODE-top-level-control
        {
            CFLNow = config.implicitCFLControl.CFL;
        }
        // return resRel.maxCoeff() < config.convergenceControl.rhsThresholdInternal;
        return ifStop;
    }

    DNDS_SWITCH_INTELLISENSE(template <EulerModel model>, )
    bool EulerSolver<model>::functor_fmainloop(RunningEnvironment &runningEnvironment)
    {
        using namespace std::literals;
        DNDS_EULERSOLVER_RUNNINGENV_GET_REF_LIST
        auto initUDOF = [&](ArrayDOFV<nVarsFixed> &uu)
        { vfv->BuildUDof(uu, nVars); };
        auto initUREC = [&](ArrayRECV<nVarsFixed> &uu)
        { vfv->BuildURec(uu, nVars); };
#define DNDS_EULER_SOLVER_GET_TEMP_UDOF(name)      \
    auto __p##name = uPool.getAllocInit(initUDOF); \
    auto &name = *__p##name;

        tSimu += curDtImplicit;
        if (ifOutT)
            tSimu = nextTout;
        Eigen::VectorFMTSafe<real, -1> res(nVars);
        eval.EvaluateNorm(res, ode->getLatestRHS(), 1, config.convergenceControl.useVolWiseResidual);
        if (stepCount == 0 && resBaseC.norm() == 0)
            resBaseC = res;

        if (config.timeAverageControl.enabled)
        {
            DNDS_EULER_SOLVER_GET_TEMP_UDOF(uTemp)
            eval.MeanValueCons2Prim(u, uTemp); // could use time-step-mean-u instead of latest-u
            eval.TimeAverageAddition(uTemp, wAveraged, curDtImplicit, tAverage);
        }

        real CLCur{0.0}, CDCur{0.0}, AOACur{0.0};

        if (step % config.outputControl.nConsoleCheck == 0)
        {
            double tWall = MPI_Wtime();
            real telapsed = MPI_Wtime() - tstart;
            bool useCollectiveTimer = config.outputControl.useCollectiveTimer;
            real tcomm = Timer().getTimerColOrLoc(PerformanceTimer::Comm, mpi, useCollectiveTimer);
            real tLimiterA = Timer().getTimerColOrLoc(PerformanceTimer::LimiterA, mpi, useCollectiveTimer);
            real tLimiterB = Timer().getTimerColOrLoc(PerformanceTimer::LimiterB, mpi, useCollectiveTimer);
            real trhs = Timer().getTimerColOrLoc(PerformanceTimer::RHS, mpi, useCollectiveTimer);
            real trec = Timer().getTimerColOrLoc(PerformanceTimer::Reconstruction, mpi, useCollectiveTimer);
            real tLim = Timer().getTimerColOrLoc(PerformanceTimer::Limiter, mpi, useCollectiveTimer);

            tcomm = tInternalStats["c"].update(tcomm).getSum();
            trhs = tInternalStats["r"].update(trhs).getSum();
            trec = tInternalStats["v"].update(trec).getSum();
            tLim = tInternalStats["l"].update(tLim).getSum();
            auto tPPr = tInternalStats["p"].getSum() + Timer().getTimerColOrLoc(PerformanceTimer::PositivityOuter, mpi, useCollectiveTimer);

            // Compute per-component min/max of u (MPI collective, all ranks)
            Eigen::VectorFMTSafe<real, -1> uMinVec(nVars), uMaxVec(nVars);
            eval.EvaluateMinMax(uMinVec, uMaxVec, u);

            // Build console string only if format references {uMinMax}
            std::string uMinMaxStr;
            {
                std::string fmtScan;
                for (auto &s : config.outputControl.consoleMainOutputFormat)
                    fmtScan += s;
                if (fmtScan.find("{uMinMax}") != std::string::npos && mpi.rank == 0)
                {
                    std::ostringstream oss;
                    oss << std::scientific << std::setprecision(10) << "[";
                    for (int v = 0; v < nVars; v++)
                    {
                        if (v)
                            oss << ", ";
                        oss << eval.dofLabel(v) << ":" << uMinVec(v) << "|" << uMaxVec(v);
                    }
                    oss << "]";
                    uMinMaxStr = oss.str();
                }
            }

            if (mpi.rank == 0)
            {
                auto format = log().flags();
                std::string formatStringMain = "";
                for (auto &s : config.outputControl.consoleMainOutputFormat)
                    formatStringMain += s;
                log() << fmt::format(formatStringMain +
                                         "  "s +
                                         (config.outputControl.consoleOutputMode == 1
                                              ? "WallFlux {termYellow}{wallFlux:.6e}{termReset}"s
                                              : ""s),
                                     DNDS_FMT_ARG(step),
                                     // DNDS_FMT_ARG(iStep),
                                     // DNDS_FMT_ARG(iter),
                                     fmt::arg("resRel", (res.array() / (resBaseC.array() + verySmallReal)).transpose()),
                                     fmt::arg("wallFlux", eval.fluxWallSum.transpose()),
                                     DNDS_FMT_ARG(tSimu),
                                     DNDS_FMT_ARG(curDtImplicit),
                                     DNDS_FMT_ARG(curDtMin),
                                     DNDS_FMT_ARG(CFLNow),
                                     DNDS_FMT_ARG(nLimInc),
                                     DNDS_FMT_ARG(alphaMinInc),
                                     DNDS_FMT_ARG(nLimBeta),
                                     DNDS_FMT_ARG(minBeta),
                                     DNDS_FMT_ARG(nLimAlpha),
                                     DNDS_FMT_ARG(minAlpha),
                                     DNDS_FMT_ARG(telapsed),
                                     DNDS_FMT_ARG(trec),
                                     DNDS_FMT_ARG(trhs),
                                     DNDS_FMT_ARG(tcomm),
                                     DNDS_FMT_ARG(tLim),
                                     DNDS_FMT_ARG(tPPr),
                                     DNDS_FMT_ARG(tLimiterA),
                                     DNDS_FMT_ARG(tLimiterB),
                                     DNDS_FMT_ARG(tWall),
                                     fmt::arg("termRed", TermColor::Red),
                                     fmt::arg("termBlue", TermColor::Blue),
                                     fmt::arg("termGreen", TermColor::Green),
                                     fmt::arg("termCyan", TermColor::Cyan),
                                     fmt::arg("termYellow", TermColor::Yellow),
                                     fmt::arg("termBold", TermColor::Bold),
                                     fmt::arg("termReset", TermColor::Reset),
                                     fmt::arg("uMinMax", uMinMaxStr));
                log() << std::endl;
                log().setf(format);
                auto &fluxWall = eval.fluxWallSum;
                auto &logErrVal = std::get<1>(logErr);
                int iStep{-1}, iter{-1};
#define DNDS_FILL_IN_LOG_ERR_VAL(v) FillLogValue(logErrVal, #v, v)
                DNDS_FILL_IN_LOG_ERR_VAL(step);
                DNDS_FILL_IN_LOG_ERR_VAL(iStep);
                DNDS_FILL_IN_LOG_ERR_VAL(iter);
                DNDS_FILL_IN_LOG_ERR_VAL(tSimu);
                DNDS_FILL_IN_LOG_ERR_VAL(res);
                DNDS_FILL_IN_LOG_ERR_VAL(curDtImplicit);
                DNDS_FILL_IN_LOG_ERR_VAL(curDtMin);
                DNDS_FILL_IN_LOG_ERR_VAL(CFLNow);

                DNDS_FILL_IN_LOG_ERR_VAL(nLimInc);
                DNDS_FILL_IN_LOG_ERR_VAL(alphaMinInc);
                DNDS_FILL_IN_LOG_ERR_VAL(nLimBeta);
                DNDS_FILL_IN_LOG_ERR_VAL(minBeta);
                DNDS_FILL_IN_LOG_ERR_VAL(nLimAlpha);
                DNDS_FILL_IN_LOG_ERR_VAL(minAlpha);

                DNDS_FILL_IN_LOG_ERR_VAL(tWall);
                DNDS_FILL_IN_LOG_ERR_VAL(telapsed);
                DNDS_FILL_IN_LOG_ERR_VAL(trec);
                DNDS_FILL_IN_LOG_ERR_VAL(trhs);
                DNDS_FILL_IN_LOG_ERR_VAL(tcomm);
                DNDS_FILL_IN_LOG_ERR_VAL(tLim);
                DNDS_FILL_IN_LOG_ERR_VAL(tLimiterA);
                DNDS_FILL_IN_LOG_ERR_VAL(tLimiterB);

                DNDS_FILL_IN_LOG_ERR_VAL(fluxWall);
                for (int v = 0; v < nVars; v++)
                {
                    logErrVal["uMin_" + eval.dofLabel(v)] = uMinVec(v);
                    logErrVal["uMax_" + eval.dofLabel(v)] = uMaxVec(v);
                }
                real CL{CLCur}, CD{CDCur}, AoA(AOACur);
                DNDS_FILL_IN_LOG_ERR_VAL(CL);
                DNDS_FILL_IN_LOG_ERR_VAL(CD);
                DNDS_FILL_IN_LOG_ERR_VAL(AoA);
#undef DNDS_FILL_IN_LOG_ERR_VAL
                std::get<0>(logErr)->WriteLine(std::get<1>(logErr), config.outputControl.nPrecisionLog);

                eval.ConsoleOutputBndIntegrations();
                eval.BndIntegrationLogWriteLine(
                    config.dataIOControl.getOutLogName() + "_" + output_stamp,
                    step, -1, -1);
            }
            tstart = MPI_Wtime();
            Timer().clearAllTimer();
            for (auto &s : tInternalStats)
                s.second.clear();
        }
        if (step == nextStepOutC)
        {
            if (!(config.outputControl.lazyCoverDataOutput && (step == nextStepOut)))
            {
                eval.FixUMaxFilter(u);
                PrintData(
                    config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + "C",
                    "",
                    [&](index iCell)
                    { return ode->getLatestRHS()[iCell](0); },
                    addOutList,
                    addBndOutList,
                    eval, tSimu);
                eval.PrintBCProfiles(config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + "C",
                                     u, uRec);
            }
            nextStepOutC += config.outputControl.nDataOutC;
        }
        if (step == nextStepOut)
        {
            eval.FixUMaxFilter(u);
            PrintData(
                config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + std::to_string(step),
                config.dataIOControl.getOutPltName() + "_" + output_stamp, // physical ts series
                [&](index iCell)
                { return ode->getLatestRHS()[iCell](0); },
                addOutList,
                addBndOutList,
                eval, tSimu);
            eval.PrintBCProfiles(config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + std::to_string(step),
                                 u, uRec);
            nextStepOut += config.outputControl.nDataOut;
        }
        if (step == nextStepOutAverageC)
        {
            if (!(config.outputControl.lazyCoverDataOutput && (step == nextStepOutAverage)))
            {
                DNDS_assert(config.timeAverageControl.enabled);
                eval.MeanValuePrim2Cons(wAveraged, uAveraged);
                eval.FixUMaxFilter(uAveraged);
                PrintData(
                    config.dataIOControl.getOutPltName() + "_TimeAveraged_" + output_stamp + "_" + "C",
                    "",
                    [&](index iCell)
                    { return ode->getLatestRHS()[iCell](0); },
                    addOutList,
                    addBndOutList,
                    eval, tSimu,
                    PrintDataTimeAverage);
            }
            nextStepOutAverageC += config.outputControl.nTimeAverageOutC;
        }
        if (step == nextStepOutAverage)
        {
            DNDS_assert(config.timeAverageControl.enabled);
            eval.MeanValuePrim2Cons(wAveraged, uAveraged);
            eval.FixUMaxFilter(uAveraged);
            PrintData(
                config.dataIOControl.getOutPltName() + "_TimeAveraged_" + output_stamp + "_" + std::to_string(step),
                config.dataIOControl.getOutPltName() + "_TimeAveraged_" + output_stamp, // time average series
                [&](index iCell)
                { return ode->getLatestRHS()[iCell](0); },
                addOutList,
                addBndOutList,
                eval, tSimu,
                PrintDataTimeAverage);
            nextStepOutAverage += config.outputControl.nTimeAverageOut;
        }
        if (step == nextStepRestartC)
        {
            if (!(config.outputControl.lazyCoverDataOutput && (step == nextStepRestart)))
            {
                config.restartState.iStep = step;
                config.restartState.iStepInternal = -1;
                PrintRestart(config.dataIOControl.getOutRestartName() + "_" + output_stamp + "_" + "C");
            }
            nextStepRestartC += config.outputControl.nRestartOutC;
        }
        if (step == nextStepRestart)
        {
            config.restartState.iStep = step;
            config.restartState.iStepInternal = -1;
            PrintRestart(config.dataIOControl.getOutRestartName() + "_" + output_stamp + "_" + std::to_string(step));
            nextStepRestart += config.outputControl.nRestartOut;
        }
        if (ifOutT)
        {
            eval.FixUMaxFilter(u);
            PrintData(
                config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + "t_" + std::to_string(nextTout),
                config.dataIOControl.getOutPltName() + "_" + output_stamp, // physical ts series
                [&](index iCell)
                { return ode->getLatestRHS()[iCell](0); },
                addOutList,
                addBndOutList,
                eval, tSimu);
            eval.PrintBCProfiles(config.dataIOControl.getOutPltName() + "_" + output_stamp + "_" + "t_" + std::to_string(nextTout),
                                 u, uRec);
            nextTout += config.outputControl.tDataOut;
            if (nextTout >= config.timeMarchControl.tEnd)
                nextTout = config.timeMarchControl.tEnd;
        }
        if ((eval.settings.specialBuiltinInitializer == 2 ||
             eval.settings.specialBuiltinInitializer == 203) &&
            (step % config.outputControl.nConsoleCheck == 0)) // IV problem special: reduction on solution
        {
            auto FVal = [&](const Geom::tPoint &p, real t)
            {
                switch (eval.settings.specialBuiltinInitializer)
                {
                case 203:
                    return SpecialFields::IsentropicVortex10(eval, p, t, nVars, 10.0828);
                default:
                case 2:
                    return SpecialFields::IsentropicVortex10(eval, p, t, nVars, 5);
                }
            };
            auto FWeight = [&](const Geom::tPoint &p, real t) -> real
            {
                // real xyOrig = t;
                // real xCC = float_mod(p(0) - xyOrig, 10);
                // real yCC = float_mod(p(1) - xyOrig, 10);
                // return std::abs(xCC - 5.0) <= 2 && std::abs(yCC - 5.0) <= 2 ? 1.0 : 0.0;
                return 1.0;
            };
            Eigen::Vector<real, -1> err1, errInf;
            eval.EvaluateRecNorm(
                err1, u, uRec, 1, true,
                FVal, FWeight,
                tSimu);
            eval.EvaluateRecNorm(
                errInf, u, uRec, 1000, true,
                FVal, FWeight,
                tSimu);

            if (mpi.rank == 0)
            {
                log() << "=== Mean Error IV: [" << std::scientific
                      << std::setprecision(config.outputControl.nPrecisionConsole + 4) << err1(0) << ", "
                      << err1(0) / vfv->GetGlobalVol() << ", "
                      << errInf(0)
                      << "]" << std::endl;
            }
        }
        if (config.implicitReconstructionControl.zeroGrads)
            uRec.setConstant(0.0), gradIsZero = true;

        stepCount++;

        return tSimu >= config.timeMarchControl.tEnd;
    }
}
