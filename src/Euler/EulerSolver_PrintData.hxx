/** @file EulerSolver_PrintData.hxx
 *  @brief Template implementations of EulerSolver output methods: PrintData for VTK/HDF5
 *         volume and boundary surface output, PrintRestart/ReadRestart for checkpoint I/O,
 *         and ReadRestartOtherSolver for cross-solver restart loading.
 *
 *  PrintData outputs primitive variables (rho, p, T, Mach, velocity), RANS quantities
 *  (mut, nuTilde, k, omega), reconstruction quality (beta), cell residuals, and
 *  boundary surface quantities (wall shear stress, Cp, Cf, y+, heat flux).
 *  Supports time-averaged field output and configurable precision/encoding.
 */
#pragma once

#include <future>
#include <unordered_set>
#include <hdf5.h>
#include "Euler/EulerSolver.hpp"
#include "Geom/Compat/LegacyMeshRead.hpp"

namespace DNDS::Euler
{
    static const auto model = NS;

    template <typename TOut, typename TRecU>
    static inline void writeExtendedVariables(TRecU &&recu, TOut &&outRow,
                                              int I4, int nVars, int colOffset)
    {
        for (int i = I4 + 1; i < nVars; ++i)
            outRow[colOffset + i] = recu(i) / recu(0);
    }

    DNDS_SWITCH_INTELLISENSE(template <EulerModel model>, )
    /** @brief Write volume and boundary surface data to VTK-HDF5 or legacy VTK files.
     *
     *  Outputs the following per-cell fields for volume data:
     *  - Primitive variables: density, velocity components, pressure, temperature, Mach number.
     *  - Reconstruction quality indicator (beta / smooth threshold).
     *  - Cell residual from ODE integrator.
     *  - RANS quantities (nuTilde for SA; k, omega/epsilon for 2-equation models).
     *  - Additional user-registered cell scalar fields.
     *
     *  For boundary surface data (wall faces):
     *  - Wall shear stress vector, pressure coefficient, skin friction coefficient.
     *  - y+ (wall unit distance), heat flux.
     *
     *  Supports time-averaged mode, point-interpolated output, async I/O,
     *  and configurable ASCII precision / VTK float encoding. Point output first
     *  limits every cell-side conservative reconstruction toward its admissible
     *  cell mean. Nodal reduction then averages primitive density, velocity,
     *  temperature, and species variables; pressure and Mach number are derived
     *  from that averaged primitive state. Conservative states are never averaged
     *  at nodes, avoiding a non-positivity-preserving multispecies EOS inversion.
     *
     *  @param fname                  Base filename for volume output.
     *  @param fnameSeries            Filename for VTK time series metadata.
     *  @param odeResidualF           Functor returning per-cell ODE residual scalar.
     *  @param additionalCellScalars  List of additional named cell scalar fields to output.
     *  @param additionalBndScalars   List of additional named bnd-face scalar fields to output.
     *  @param eval                   Reference to the EulerEvaluator.
     *  @param tSimu                  Current simulation time for time-series annotation.
     *  @param mode                   Output mode (normal or time-averaged).
     */
    void EulerSolver<model>::PrintData(
        const std::string &fname,
        const std::string &fnameSeries,
        const tCellScalarFGet &odeResidualF,
        tAdditionalCellScalarList &additionalCellScalars,
        tAdditionalCellScalarList &additionalBndScalars,
        TEval &eval, real tSimu, PrintDataMode mode)
    {
        const bool nativeOutput = mesh->HasNativeState();
        // Initialization prepares native serial geometry and field routing when
        // requested; boundary extraction retains current parent-boundary rows.
        // Native export prepares a detached output workspace collectively on
        // the source communicator. Complete previous output before that setup.
        if (nativeOutput && outSeqFuture.valid())
            outSeqFuture.get();
        // Retain the volume mesh snapshot through deferred output callbacks.
        auto meshRead = std::make_shared<Geom::MeshReadAccess>(mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux()));
        const auto meshView = meshRead->HostView();
        eval.ValidateMeshDependencies();
        auto periodic = meshView.Periodic();
        // Boundary meshes currently publish the reduced ForBnd topology rather
        // than the full primary facade contract. Retain their mutation barrier
        // through the explicitly allowed boundary-export adapter.
        std::shared_ptr<Runtime::VersionTracker::ReadLease> boundaryRead;
        if (config.dataIOControl.outBndData)
            boundaryRead = std::make_shared<Runtime::VersionTracker::ReadLease>(meshBnd->versions.Read());
        DNDS_FV_EULEREVALUATOR_GET_FIXED_EIGEN_SEQS
        reader->SetASCIIPrecision(config.dataIOControl.nASCIIPrecision);
        reader->SetVTKFloatEncodeMode(config.dataIOControl.vtuFloatEncodeMode);
        mesh->SetHDF5OutSetting(config.dataIOControl.hdfChunkSize, config.dataIOControl.hdfDeflateLevel,
                                config.dataIOControl.hdfCollOnData, config.dataIOControl.hdfCollOnMeta, config.dataIOControl.hdfBitshuffleLZ4);
        if (config.dataIOControl.outBndData && config.dataIOControl.hdfBitshuffleLZ4)
            meshBnd->SetHDF5OutSetting(config.dataIOControl.hdfChunkSize, config.dataIOControl.hdfDeflateLevel,
                                       config.dataIOControl.hdfCollOnData, config.dataIOControl.hdfCollOnMeta, true);
        const int cDim = dim;

        ArrayDOFV<nVarsFixed> &uOut = mode == PrintDataTimeAverage ? uAveraged : u;
        // int nBad;
        // do
        // {
        //     nBad = 0;
        //     for (auto &f : outFuture)
        //         if (f.valid() && f.wait_for(std::chrono::microseconds(10)) != std::future_status::ready)
        //             nBad++;
        //     for (auto &f : outBndFuture)
        //         if (f.valid() && f.wait_for(std::chrono::microseconds(10)) != std::future_status::ready)
        //             nBad++;
        // } while (nBad);

        std::vector<std::function<void()>> fOuts;
        // std::cout << "usize " << u.father->Size() << std::endl;

        auto pointStateAdmissible = [&](const TU &state) -> bool
        {
            if (!state.allFinite() || state(0) <= 0)
                return false;
            real rhoeSensible = state(I4) - 0.5 * state(Seq123).squaredNorm() / state(0) -
                                eval.phys().mixtureBaseInternalRhoE(state);
            if (!std::isfinite(rhoeSensible) || rhoeSensible <= 0)
                return false;
            if (eval.phys().hasChemicalSource())
            {
                int nSpeciesIndependent = eval.phys().nSpecies() - 1;
                int iSpecies = nVars - nSpeciesIndependent;
                real speciesSum = 0;
                for (int iSpeciesLocal = 0; iSpeciesLocal < nSpeciesIndependent; ++iSpeciesLocal)
                {
                    real rhoY = state(iSpecies + iSpeciesLocal);
                    if (!std::isfinite(rhoY) || rhoY < 0)
                        return false;
                    speciesSum += rhoY;
                }
                if (speciesSum > state(0))
                    return false;
            }
            try
            {
                real temperature = eval.phys().temperature(state);
                return std::isfinite(temperature) &&
                       eval.phys().toPhysT(temperature) >= eval.phys().temperatureFloor();
            }
            catch (const std::exception &)
            {
                return false;
            }
        };

        auto limitPointState = [&](const TU &cellMean, const TU &pointState) -> TU
        {
            DNDS_check_throw_info(pointStateAdmissible(cellMean),
                                  "invalid cell mean while limiting point output");
            if (pointStateAdmissible(pointState))
                return pointState;
            TU increment = pointState - cellMean;
            TU limited = cellMean;
            real alphaLower = 0;
            real alphaUpper = 1;
            for (int iteration = 0; iteration < 48; ++iteration)
            {
                real alpha = 0.5 * (alphaLower + alphaUpper);
                TU candidate = cellMean + alpha * increment;
                if (pointStateAdmissible(candidate))
                {
                    alphaLower = alpha;
                    limited = candidate;
                }
                else
                    alphaUpper = alpha;
            }
            return limited;
        };

        if (config.dataIOControl.outVolumeData || mode == PrintDataTimeAverage)
        {
            {
                std::lock_guard<std::mutex> outLock(outArraysMutex);
                if (config.dataIOControl.outAtCellData || mode == PrintDataTimeAverage)
                    for (index iCell = 0; iCell < meshView.NumCell(); iCell++)
                    {
                        // TU recu =
                        //     vfv->GetIntPointDiffBaseValue(iCell, -1, -1, -1, std::array<int, 1>{0}, 1) *
                        //     uRec[iCell];
                        // recu += uOut[iCell];
                        // recu = EulerEvaluator::CompressRecPart(uOut[iCell], recu);
                        TU recu = uOut[iCell];
                        if (eval.settings.frameConstRotation.enabled)
                            eval.TransformURotatingFrame_ABS_VELO(recu, vfv->GetCellQuadraturePPhys(iCell, -1), -1);
                        TVec velo = (recu(Seq123).array() / recu(0)).matrix();
                        real vsqr = velo.squaredNorm();
                        auto [T, p, asqr, H, gammaEq, gamma] = eval.phys().conservativeThermal(recu);
                        // DNDS_assert(asqr > 0);
                        real M = std::sqrt(std::abs(vsqr / asqr));

                        (*outDist)[iCell][0] = recu(0);
                        for (int i = 0; i < dim; i++)
                            (*outDist)[iCell][i + 1] = velo(i);
                        (*outDist)[iCell][I4 + 0] = p;
                        (*outDist)[iCell][I4 + 1] = T;
                        (*outDist)[iCell][I4 + 2] = M;
                        // (*outDist)[iCell][7] = (bool)(ifUseLimiter[iCell] & 0x0000000FU);
                        (*outDist)[iCell][I4 + 3] = ifUseLimiter[iCell][0] / (vfv->getSettings().smoothThreshold + verySmallReal);
                        // std::cout << iCell << ode.rhsbuf[0][iCell] << std::endl;
                        (*outDist)[iCell][I4 + 4] = odeResidualF(iCell);
                        // { // see the cond
                        //     auto A = vfv->GetCellRecMatA(iCell);
                        //     Eigen::MatrixXd AInv = A;
                        //     real aCond = HardEigen::EigenLeastSquareInverse(A, AInv);
                        //     (*outDist)[iCell][I4 + 4] = aCond;
                        // }
                        // (*outDist)[iCell][8] = (*vfv->SOR_iCell2iScan)[iCell];//!using SOR rb seq instead

                        writeExtendedVariables(recu, (*outDist)[iCell], I4, nVars, 4);
                        int iCur = 4 + nVars;
                        for (auto &out : additionalCellScalars)
                        {
                            (*outDist)[iCell][iCur] = std::get<1>(out)(iCell);
                            iCur++;
                        }
                    }

                if (config.dataIOControl.outAtPointData)
                {
                    if (config.limiterControl.useLimiter)
                    {
                        uRecNew.trans.startPersistentPull();
                        uRecNew.trans.waitPersistentPull();
                    }
                    else
                    {
                        uRec.trans.startPersistentPull();
                        uRec.trans.waitPersistentPull();
                    }

                    uOut.trans.startPersistentPull();
                    uOut.trans.waitPersistentPull();

                    for (index iN = 0; iN < meshView.NumNodeProc(); iN++)
                        outDistPointPair[iN].setZero();
                    std::vector<int> nN2C(meshView.NumNodeProc(), 0);
                    DNDS_assert(outDistPointPair.father->Size() == meshView.NumNode());
                    DNDS_assert(outDistPointPair.son->Size() == meshView.NumNodeGhost());
                    for (index iCell = 0; iCell < meshView.NumCellProc(); iCell++) //! all cells
                    {
                        for (int ic2n = 0; ic2n < meshView.CellNodes(iCell).size(); ic2n++)
                        {
                            auto iNode = meshView.CellNodes(iCell)[ic2n];
                            if (iNode >= meshView.NumNode())
                                continue;
                            nN2C.at(iNode)++;
                            auto pPhy = meshView.GetCoordNodeOnCell(iCell, ic2n);

                            RowVectorXR DiBj;
                            DiBj.resize(1, uRecNew[iCell].rows() + 1);
                            // std::cout << uRecNew[iCell].rows() << std::endl;
                            vfv->FDiffBaseValue(DiBj, pPhy, iCell, -2, -2);

                            TU cellMean = uOut[iCell];
                            TU vRec = (DiBj(EigenAll, Eigen::seq(1, EigenLast)) * (config.limiterControl.useLimiter ? uRecNew[iCell] : uRec[iCell])).transpose() +
                                      cellMean;
                            if (meshView.IsPeriodic()) // transform velocity to node reference frame
                            {
                                vRec(Seq123) = periodic.GetVectorBackByBits<dim, 1>(vRec(Seq123), meshView.CellNodePeriodicBits(iCell)[ic2n]);
                                cellMean(Seq123) = periodic.GetVectorBackByBits<dim, 1>(cellMean(Seq123), meshView.CellNodePeriodicBits(iCell)[ic2n]);
                            }
                            if (mode == PrintDataTimeAverage)
                                vRec = cellMean;
                            if (eval.settings.frameConstRotation.enabled)
                            {
                                eval.TransformURotatingFrame_ABS_VELO(vRec, pPhy, -1);
                                eval.TransformURotatingFrame_ABS_VELO(cellMean, pPhy, -1);
                            }
                            vRec = limitPointState(cellMean, vRec);
                            if (iNode < meshView.NumNode())
                            {
                                TU primitiveRhoT;
                                eval.phys().conservativeToPrimRhoT(vRec, primitiveRhoT);
                                outDistPointPair[iNode][0] += primitiveRhoT(0);
                                for (int i = 0; i < dim; i++)
                                    outDistPointPair[iNode][i + 1] += primitiveRhoT(i + 1);
                                outDistPointPair[iNode][I4 + 1] += primitiveRhoT(I4);
                                for (int i = I4 + 1; i < nVars; ++i)
                                    outDistPointPair[iNode][2 + i] += primitiveRhoT(i);
                            }
                        }
                    }

                    for (index iN = 0; iN < meshView.NumNode(); iN++)
                    {
                        DNDS_assert(nN2C.at(iN) > 0);
                        outDistPointPair[iN] /= nN2C.at(iN);
                        TU primitiveRhoT;
                        primitiveRhoT.setZero(nVars);
                        primitiveRhoT(0) = outDistPointPair[iN][0];
                        for (int i = 0; i < dim; ++i)
                            primitiveRhoT(i + 1) = outDistPointPair[iN][i + 1];
                        primitiveRhoT(I4) = outDistPointPair[iN][I4 + 1];
                        for (int i = I4 + 1; i < nVars; ++i)
                            primitiveRhoT(i) = outDistPointPair[iN][2 + i];

                        TU conservative;
                        eval.phys().primRhoTToConservative(primitiveRhoT, conservative);
                        real pressure = primitiveRhoT(0) * eval.phys().Rgas(conservative) * primitiveRhoT(I4);
                        real gamma = eval.phys().gamma(primitiveRhoT(I4), conservative);
                        real velocitySquared = primitiveRhoT(Seq123).squaredNorm();
                        real soundSpeedSquared = gamma * pressure / primitiveRhoT(0);
                        outDistPointPair[iN][I4 + 0] = pressure;
                        outDistPointPair[iN][I4 + 2] = std::sqrt(std::abs(velocitySquared / soundSpeedSquared));
                    }
                    outDistPointPair.trans.startPersistentPull();
                    outDistPointPair.trans.waitPersistentPull();
                }

                if (config.dataIOControl.outPltMode == 0)
                {
                    if (config.dataIOControl.outAtCellData || mode == PrintDataTimeAverage)
                    {
                        outDist2SerialTrans.startPersistentPull();
                        outDist2SerialTrans.waitPersistentPull();
                    }
                    if (config.dataIOControl.outAtPointData)
                    {
                        outDist2SerialTransPoint.startPersistentPull();
                        outDist2SerialTransPoint.waitPersistentPull();
                    }
                }
            }
            int NOUTS_C{0}, NOUTSPoint_C{0};
            if (config.dataIOControl.outAtCellData || mode == PrintDataTimeAverage)
                NOUTS_C = nOUTS;
            if (config.dataIOControl.outAtPointData)
                NOUTSPoint_C = nOUTSPoint;

            std::vector<std::string> names, namesPoint;
            if constexpr (dim == 2)
                names = {
                    "R", "U", "V", "P", "T", "M", "ifUseLimiter", "RHSr"};
            else
                names = {
                    "R", "U", "V", "W", "P", "T", "M", "ifUseLimiter", "RHSr"};
            if constexpr (dim == 2)
                namesPoint = {
                    "R", "U", "V", "P", "T", "M"};
            else
                namesPoint = {
                    "R", "U", "V", "W", "P", "T", "M"};
            for (int i = I4 + 1; i < nVars; i++)
            {
                names.push_back(eval.primVarLabel(i));
                namesPoint.push_back(eval.primVarLabel(i));
            }
            for (auto &out : additionalCellScalars)
            {
                names.push_back(std::get<0>(out));
            }
            if (config.dataIOControl.outAtCellData)
                DNDS_assert(names.size() == NOUTS_C);
            if (config.dataIOControl.outAtPointData)
                DNDS_assert(namesPoint.size() == NOUTSPoint_C);

            if (config.dataIOControl.outPltTecplotFormat)
            {
                if (config.dataIOControl.outPltMode == 0)
                {
                    auto outRun = [meshRead, meshView, mesh = mesh, reader = reader,
                                   outDist = outDist, outSerial = outSerial, &outDistPointPair = outDistPointPair,
                                   outSerialPoint = outSerialPoint,
                                   fname, fnameSeries, NOUTS_C, NOUTSPoint_C, cDim,
                                   names, namesPoint, tSimu,
                                   &outArraysMutex = outArraysMutex]()
                    {
                        std::lock_guard<std::mutex> outArraysLock(outArraysMutex);
                        reader->PrintSerialPartPltBinaryDataArray(
                            fname,
                            NOUTS_C, NOUTSPoint_C,
                            [&](int idata)
                            { return names[idata]; }, // cellNames
                            [&](int idata, index iv)
                            {
                                return (*outSerial)[iv][idata]; // cellData
                            },
                            [&](int idata)
                            { return namesPoint[idata] + "_p"; }, // pointNames
                            [&](int idata, index in)
                            { return (*outSerialPoint)[in][idata]; }, // pointData
                            tSimu,
                            0);
                    };
                    // if (outFuture.at(0).valid())
                    //     outFuture.at(0).wait();
                    // outFuture.at(0) = std::async(std::launch::async, outRun);
                    outRun();
                }
                else if (config.dataIOControl.outPltMode == 1)
                {

                    auto outRun = [meshRead, meshView, mesh = mesh, reader = reader,
                                   outDist = outDist, outSerial = outSerial, &outDistPointPair = outDistPointPair,
                                   outSerialPoint = outSerialPoint,
                                   fname, fnameSeries, NOUTS_C, NOUTSPoint_C, cDim,
                                   names, namesPoint, tSimu,
                                   &outArraysMutex = outArraysMutex]()
                    {
                        std::lock_guard<std::mutex> outArraysLock(outArraysMutex);
                        reader->PrintSerialPartPltBinaryDataArray(
                            fname,
                            NOUTS_C, NOUTSPoint_C,
                            [&](int idata)
                            { return names[idata]; }, // cellNames
                            [&](int idata, index iv)
                            {
                                return (*outDist)[iv][idata]; // cellData
                            },
                            [&](int idata)
                            { return namesPoint[idata] + "_p"; }, // pointNames
                            [&](int idata, index in)
                            { return outDistPointPair[in][idata]; }, // pointData
                            tSimu,
                            1);
                    };
                    // if (outFuture.at(0).valid())
                    //     outFuture.at(0).wait();
                    // outFuture.at(0) = std::async(std::launch::async, outRun);
                    outRun();
                }
            }

            if (config.dataIOControl.outPltVTKFormat)
            {
                if (config.dataIOControl.outPltMode == 0)
                {
                    auto outRun = [meshRead, meshView, mesh = mesh, reader = reader,
                                   outDist = outDist, outSerial = outSerial, &outDistPointPair = outDistPointPair,
                                   outSerialPoint = outSerialPoint,
                                   fname, fnameSeries, NOUTS_C, NOUTSPoint_C, cDim,
                                   names, namesPoint, tSimu,
                                   &outArraysMutex = outArraysMutex]()
                    {
                        std::lock_guard<std::mutex> outArraysLock(outArraysMutex);
                        reader->PrintSerialPartVTKDataArray(
                            fname, fnameSeries,
                            std::max(NOUTS_C - cDim, 0), std::min(NOUTS_C, 1),
                            std::max(NOUTSPoint_C - cDim, 0), std::min(NOUTSPoint_C, 1), //! vectors number is not cDim but 1
                            [&](int idata)
                            {
                                idata = idata > 0 ? idata + cDim : 0;
                                return names[idata]; // cellNames
                            },
                            [&](int idata, index iv)
                            {
                                idata = idata > 0 ? idata + cDim : 0;
                                return (*outSerial)[iv][idata]; // cellData
                            },
                            [&](int idata)
                            {
                                return "Velo"; // cellVecNames
                            },
                            [&](int idata, index iv, int idim)
                            {
                                return (*outSerial)[iv][1 + idim]; // cellVecData
                            },
                            [&](int idata)
                            {
                                idata = idata > 0 ? idata + cDim : 0;
                                return namesPoint[idata]; // pointNames
                            },
                            [&](int idata, index iv)
                            {
                                idata = idata > 0 ? idata + cDim : 0;
                                return (*outSerialPoint)[iv][idata]; // pointData
                            },
                            [&](int idata)
                            {
                                return "Velo"; // pointVecNames
                            },
                            [&](int idata, index iv, int idim)
                            {
                                idata += 1;
                                return (*outSerialPoint)[iv][1 + idim]; // pointVecData
                            },
                            tSimu,
                            0);
                    };
                    // if (outFuture.at(1).valid())
                    //     outFuture.at(1).wait();
                    // outFuture.at(1) = std::async(std::launch::async, outRun);
                    fOuts.push_back(outRun);
                }
                else if (config.dataIOControl.outPltMode == 1)
                {
                    auto outRun = [meshRead, meshView, mesh = mesh, reader = reader,
                                   outDist = outDist, outSerial = outSerial, &outDistPointPair = outDistPointPair,
                                   outSerialPoint = outSerialPoint,
                                   fname, fnameSeries, NOUTS_C, NOUTSPoint_C, cDim,
                                   names, namesPoint, tSimu,
                                   &outArraysMutex = outArraysMutex]()
                    {
                        std::lock_guard<std::mutex> outArraysLock(outArraysMutex);
                        reader->PrintSerialPartVTKDataArray(
                            fname, fnameSeries,
                            std::max(NOUTS_C - cDim, 0), std::min(NOUTS_C, 1),
                            std::max(NOUTSPoint_C - cDim, 0), std::min(NOUTSPoint_C, 1), //! vectors number is not cDim but 1
                            [&](int idata)
                            {
                                idata = idata > 0 ? idata + cDim : 0;
                                return names[idata]; // cellNames
                            },
                            [&](int idata, index iv)
                            {
                                idata = idata > 0 ? idata + cDim : 0;
                                return (*outDist)[iv][idata]; // cellData
                            },
                            [&](int idata)
                            {
                                return "Velo"; // cellVecNames
                            },
                            [&](int idata, index iv, int idim)
                            {
                                return idim < cDim ? (*outDist)[iv][1 + idim] : 0.0; // cellVecData
                            },
                            [&](int idata)
                            {
                                idata = idata > 0 ? idata + cDim : 0;
                                return namesPoint[idata]; // pointNames
                            },
                            [&](int idata, index iv)
                            {
                                idata = idata > 0 ? idata + cDim : 0;
                                return outDistPointPair[iv][idata]; // pointData
                            },
                            [&](int idata)
                            {
                                return "Velo"; // pointVecNames
                            },
                            [&](int idata, index iv, int idim)
                            {
                                return idim < cDim ? outDistPointPair[iv][1 + idim] : 0.0; // pointVecData
                            },
                            tSimu,
                            1);
                    };
                    // if (outFuture.at(1).valid())
                    //     outFuture.at(1).wait();
                    // outFuture.at(1) = std::async(std::launch::async, outRun);
                    fOuts.push_back(outRun);
                }
            }

            if (config.dataIOControl.outPltVTKHDFFormat)
            {
                MPI_Comm commDup = MPI_COMM_NULL;
                MPI_Comm_dup(mpi.comm, &commDup);
                auto outRun = [meshRead, meshView, mesh = mesh, reader = reader, outDist = outDist, &outDistPointPair = outDistPointPair,
                               fname, fnameSeries, NOUTS_C, NOUTSPoint_C, cDim,
                               names, namesPoint, tSimu,
                               &outArraysMutex = outArraysMutex, commDup]()
                {
                    // std::lock_guard<std::mutex> outHdfLock(HDF_mutex);
                    // std::lock_guard<std::mutex> outArraysLock(outArraysMutex);
                    std::scoped_lock lock(outArraysMutex, HDF_mutex);
                    MPI_Comm commDup1 = commDup;
                    mesh->PrintParallelVTKHDFDataArray(
                        fname, fnameSeries,
                        std::max(NOUTS_C - cDim, 0), std::min(NOUTS_C, 1),
                        std::max(NOUTSPoint_C - cDim, 0), std::min(NOUTSPoint_C, 1), //! vectors number is not cDim but 1
                        [&](int idata)
                        {
                            idata = idata > 0 ? idata + cDim : 0;
                            return names[idata]; // cellNames
                        },
                        [&](int idata, index iv)
                        {
                            idata = idata > 0 ? idata + cDim : 0;
                            return (*outDist)[iv][idata]; // cellData
                        },
                        [&](int idata)
                        {
                            return "Velo"; // cellVecNames
                        },
                        [&](int idata, index iv, int idim)
                        {
                            return idim < cDim ? (*outDist)[iv][1 + idim] : 0.0; // cellVecData
                        },
                        [&](int idata)
                        {
                            idata = idata > 0 ? idata + cDim : 0;
                            return namesPoint[idata]; // pointNames
                        },
                        [&](int idata, index iv)
                        {
                            idata = idata > 0 ? idata + cDim : 0;
                            return outDistPointPair[iv][idata]; // pointData
                        },
                        [&](int idata)
                        {
                            return "Velo"; // pointVecNames
                        },
                        [&](int idata, index iv, int idim)
                        {
                            return idim < cDim ? outDistPointPair[iv][1 + idim] : 0.0; // pointVecData
                        },
                        tSimu, commDup);
                    MPI_Comm_free(&commDup1);
                };

                // outRun();
                // if (outFuture.at(2).valid())
                //     outFuture.at(2).wait();
                // MPI::Barrier(mpi.comm);
                // outFuture.at(2) = std::async(std::launch::async, outRun);
                fOuts.push_back(outRun);
            }
        }

        if (config.dataIOControl.outBndData)
        {
            {
                std::lock_guard<std::mutex> outBndLock(outBndArraysMutex);
                DNDS_MPI_InsertCheck(mpi, "EulerSolver<model>::PrintData === bnd enter");
                int nOUTSBndBase = nOUTSBnd - static_cast<int>(additionalBndScalars.size());
                for (index iB = 0; iB < meshBnd->NumCell(); iB++)
                {
                    // TU recu =
                    //     vfv->GetIntPointDiffBaseValue(iCell, -1, -1, -1, std::array<int, 1>{0}, 1) *
                    //     uRec[iCell];
                    // recu += uOut[iCell];
                    // recu = EulerEvaluator::CompressRecPart(uOut[iCell], recu);
                    index iBnd = meshBnd->cell2parentCell.at(iB);
                    index iCell = meshView.BoundaryCells(iBnd)[0];
                    index iFace = meshView.BoundaryFaces(iBnd)[0];
                    if (iFace == UnInitIndex)
                    {
                        DNDS_assert(meshView.IsPeriodic());                             // only internal bnd is valid, periodic bnd should be omitted
                        (*outDistBnd)[iB](nOUTSBndBase - 4) = meshBnd->GetCellZone(iB); // add this to enable blanking
                        continue;
                    }
                    TU recu = uOut[iCell];
                    if (eval.settings.frameConstRotation.enabled)
                        eval.TransformURotatingFrame_ABS_VELO(recu, vfv->GetCellQuadraturePPhys(iCell, -1), -1);
                    TVec velo = (recu(Seq123).array() / recu(0)).matrix();
                    real vsqr = velo.squaredNorm();
                    auto [T, p, asqr, H, gammaEq, gamma] = eval.phys().conservativeThermal(recu);
                    // DNDS_assert(asqr > 0);
                    real M = std::sqrt(std::abs(vsqr / asqr));

                    (*outDistBnd)[iB][0] = recu(0);
                    for (int i = 0; i < dim; i++)
                        (*outDistBnd)[iB][i + 1] = velo(i);
                    (*outDistBnd)[iB][I4 + 0] = p;
                    (*outDistBnd)[iB][I4 + 1] = T;
                    (*outDistBnd)[iB][I4 + 2] = M;
                    writeExtendedVariables(recu, (*outDistBnd)[iB], I4, nVars, 2);
                    // if(iFace < 0)
                    // {
                    //     std::cout << iFace << std::endl;
                    //     std::abort();
                    // }

                    (*outDistBnd)[iB](Eigen::seq(nVars + 2, nVars + 2 + nVars - 1)) = eval.fluxBnd.at(iBnd);
                    Geom::tPoint fluxT;
                    fluxT.setZero();
                    fluxT(Seq012) = eval.fluxBndForceT.at(iBnd);
                    (*outDistBnd)[iB](Eigen::seq(nVars + 2 + nVars, nVars + 2 + nVars + 3 - 1)) = fluxT;
                    // (*outDistBnd)[iB](nOUTSBndBase - 4) = meshView.GetFaceZone(iFace);
                    (*outDistBnd)[iB](nOUTSBndBase - 4) = meshBnd->GetCellZone(iB);
                    (*outDistBnd)[iB](Eigen::seq(nOUTSBndBase - 3, nOUTSBndBase - 1)) = vfv->GetFaceNorm(iFace, 0) * vfv->GetFaceArea(iFace);

                    int iCurBnd = nOUTSBndBase;
                    for (auto &out : additionalBndScalars)
                    {
                        (*outDistBnd)[iB][iCurBnd] = std::get<1>(out)(iBnd);
                        iCurBnd++;
                    }

                    // (*outDist)[iCell][8] = (*vfv->SOR_iCell2iScan)[iCell];//!using SOR rb seq instead
                }

                if (config.dataIOControl.outPltMode == 0)
                {
                    outDist2SerialTransBnd.startPersistentPull();
                    outDist2SerialTransBnd.waitPersistentPull();
                }
            }
            int NOUTS_C{0}, NOUTSPoint_C{0};
            NOUTS_C = nOUTSBnd;
            DNDS_MPI_InsertCheck(mpi, "EulerSolver<model>::PrintData === bnd transfer done");

            std::vector<std::string> names;
            std::vector<std::string> namesScalar;
            std::vector<std::string> namesVector;
            std::vector<int> offsetsScalar;
            std::vector<int> offsetsVector;
            if constexpr (dim == 2)
                names = {
                    "R", "U", "V", "P", "T", "M"};
            else
                names = {
                    "R", "U", "V", "W", "P", "T", "M"};
            namesScalar = {"R", "P", "T", "M"};
            offsetsScalar = {0, dim + 1, dim + 2, dim + 3};
            namesVector = {"Velo"};
            offsetsVector = {1};
            int currentTop = dim + 4;
            for (int i = I4 + 1; i < nVars; i++)
            {
                names.push_back(eval.primVarLabel(i));
                namesScalar.push_back(eval.primVarLabel(i));
                offsetsScalar.push_back(currentTop++);
            }
            for (int i = 0; i < nVars; i++)
            {
                names.push_back("F" + std::to_string(i));
                namesScalar.push_back("F" + std::to_string(i));
                offsetsScalar.push_back(currentTop++);
            }
            names.push_back("FT1");
            names.push_back("FT2");
            names.push_back("FT3");
            namesVector.push_back("FT");
            offsetsVector.push_back(currentTop), currentTop += 3;
            names.push_back("FaceZone");
            namesScalar.push_back("FaceZone");
            offsetsScalar.push_back(currentTop++);
            names.push_back("N0");
            names.push_back("N1");
            names.push_back("N2");
            namesVector.push_back("Norm");
            offsetsVector.push_back(currentTop), currentTop += 3;

            for (auto &out : additionalBndScalars)
            {
                names.push_back(std::get<0>(out));
                namesScalar.push_back(std::get<0>(out));
                offsetsScalar.push_back(currentTop++);
            }

            if (config.dataIOControl.outPltTecplotFormat)
            {
                DNDS_MPI_InsertCheck(mpi, "EulerSolver<model>::PrintData === bnd tecplot start");
                if (config.dataIOControl.outPltMode == 0)
                {
                    auto outBndRun = [meshRead, meshView, meshBnd = meshBnd, readerBnd = readerBnd, outDistBnd = outDistBnd, outSerialBnd = outSerialBnd,
                                      fname, fnameSeries, NOUTS_C, nOUTSBnd = nOUTSBnd, cDim, names, tSimu,
                                      &outBndArraysMutex = outBndArraysMutex]()
                    {
                        std::lock_guard<std::mutex> outBndArraysLock(outBndArraysMutex);
                        readerBnd->PrintSerialPartPltBinaryDataArray(
                            fname + "_bnd",
                            NOUTS_C, 0,
                            [&](int idata)
                            { return names.at(idata); }, // cellNames
                            [&](int idata, index iv)
                            {
                                return (*outSerialBnd)[iv][idata]; // cellData
                            },
                            [&](int idata)
                            { return "ERROR"; }, // pointNames
                            [&](int idata, index in)
                            { return std::nan("0"); }, // pointData
                            tSimu,
                            0);
                    };
                    // if (outBndFuture.at(0).valid())
                    //     outBndFuture.at(0).wait();
                    // outBndFuture.at(0) = std::async(std::launch::async, outBndRun);
                    outBndRun();
                }
                else if (config.dataIOControl.outPltMode == 1)
                {
                    auto outBndRun = [meshRead, meshView, meshBnd = meshBnd, readerBnd = readerBnd, outDistBnd = outDistBnd, outSerialBnd = outSerialBnd,
                                      fname, fnameSeries, NOUTS_C, nOUTSBnd = nOUTSBnd, cDim, names, tSimu,
                                      &outBndArraysMutex = outBndArraysMutex]()
                    {
                        std::lock_guard<std::mutex> outBndArraysLock(outBndArraysMutex);
                        readerBnd->PrintSerialPartPltBinaryDataArray(
                            fname + "_bnd",
                            NOUTS_C, 0,
                            [&](int idata)
                            { return names.at(idata); }, // cellNames
                            [&](int idata, index iv)
                            {
                                return (*outDistBnd)[iv][idata]; // cellData
                            },
                            [&](int idata)
                            { return "ERROR"; }, // pointNames
                            [&](int idata, index in)
                            { return std::nan("0"); }, // pointData
                            tSimu,
                            1);
                    };
                    // if (outBndFuture.at(0).valid())
                    //     outBndFuture.at(0).wait();
                    // outBndFuture.at(0) = std::async(std::launch::async, outBndRun);
                    outBndRun();
                }
            }

            const int cDim = dim;
            if (config.dataIOControl.outPltVTKFormat)
            {
                DNDS_MPI_InsertCheck(mpi, "EulerSolver<model>::PrintData === bnd vtk start");
                if (config.dataIOControl.outPltMode == 0)
                {
                    auto outBndRun = [meshRead, meshView, meshBnd = meshBnd, readerBnd = readerBnd, outDistBnd = outDistBnd, outSerialBnd = outSerialBnd,
                                      fname, fnameSeries, NOUTS_C, nOUTSBnd = nOUTSBnd, nVars = nVars, cDim,
                                      namesScalar, namesVector, offsetsScalar, offsetsVector, tSimu,
                                      &outBndArraysMutex = outBndArraysMutex]()
                    {
                        std::lock_guard<std::mutex> outBndArraysLock(outBndArraysMutex);
                        readerBnd->PrintSerialPartVTKDataArray(
                            fname + "_bnd",
                            fnameSeries.size() ? fnameSeries + "_bnd" : "",
                            namesScalar.size(), namesVector.size(),
                            0, 0, //! vectors number is not cDim but 3
                            [&](int idata)
                            {
                                return namesScalar.at(idata); // cellNames
                            },
                            [&](int idata, index iv)
                            {
                                return (*outSerialBnd)[iv][offsetsScalar.at(idata)]; // cellData
                            },
                            [&](int idata)
                            {
                                return namesVector.at(idata);
                            },
                            [&](int idata, index iv, int idim)
                            {
                                return (*outSerialBnd)[iv][offsetsVector.at(idata) + idim];
                            },
                            [&](int idata)
                            {
                                return "error"; // pointNames
                            },
                            [&](int idata, index iv)
                            {
                                return std::nan("0"); // pointData
                            },
                            [&](int idata)
                            {
                                return "error"; // pointNames
                            },
                            [&](int idata, index iv, int idim)
                            {
                                return std::nan("0"); // pointData
                            },
                            tSimu,
                            0);
                    };
                    // if (outBndFuture.at(1).valid())
                    //     outBndFuture.at(1).wait();
                    // outBndFuture.at(1) = std::async(std::launch::async, outBndRun);
                    fOuts.push_back(outBndRun);
                }
                else if (config.dataIOControl.outPltMode == 1)
                {
                    auto outBndRun = [meshRead, meshView, meshBnd = meshBnd, readerBnd = readerBnd, outDistBnd = outDistBnd, outSerialBnd = outSerialBnd,
                                      fname, fnameSeries, NOUTS_C, nOUTSBnd = nOUTSBnd, cDim,
                                      namesScalar, namesVector, offsetsScalar, offsetsVector, tSimu,
                                      &outBndArraysMutex = outBndArraysMutex]()
                    {
                        std::lock_guard<std::mutex> outBndArraysLock(outBndArraysMutex);
                        readerBnd->PrintSerialPartVTKDataArray(
                            fname + "_bnd",
                            fnameSeries.size() ? fnameSeries + "_bnd" : "",
                            namesScalar.size(), namesVector.size(),
                            0, 0, //! vectors number is not cDim but 2
                            [&](int idata)
                            {
                                return namesScalar.at(idata); // cellNames
                            },
                            [&](int idata, index iv)
                            {
                                return (*outDistBnd)[iv][offsetsScalar.at(idata)]; // cellData
                            },
                            [&](int idata)
                            {
                                return namesVector.at(idata);
                            },
                            [&](int idata, index iv, int idim)
                            {
                                return (*outDistBnd)[iv][offsetsVector.at(idata) + idim];
                            },
                            [&](int idata)
                            {
                                return "error"; // pointNames
                            },
                            [&](int idata, index iv)
                            {
                                return std::nan("0"); // pointData
                            },
                            [&](int idata)
                            {
                                return "error"; // pointNames
                            },
                            [&](int idata, index iv, int idim)
                            {
                                return std::nan("0"); // pointData
                            },
                            tSimu,
                            1);
                    };
                    // if (outBndFuture.at(1).valid())
                    //     outBndFuture.at(1).wait();
                    // outBndFuture.at(1) = std::async(std::launch::async, outBndRun);
                    fOuts.push_back(outBndRun);
                }
            }

            if (config.dataIOControl.outPltVTKHDFFormat)
            {
                MPI_Comm commDup = MPI_COMM_NULL;
                MPI_Comm_dup(mpi.comm, &commDup);
                auto outBndRun = [meshRead, meshView, meshBnd = meshBnd, outDistBnd = outDistBnd,
                                  fname, fnameSeries, NOUTS_C, nOUTSBnd = nOUTSBnd, cDim,
                                  namesScalar, namesVector, offsetsScalar, offsetsVector, tSimu,
                                  &outBndArraysMutex = outBndArraysMutex, commDup]()
                {
                    // std::lock_guard<std::mutex> outHdfLock(HDF_mutex);
                    // std::lock_guard<std::mutex> outBndArraysLock(outBndArraysMutex);
                    // std::lock_guard<std::mutex> outBndArraysLock1(outArraysMutex);
                    std::scoped_lock lock(outBndArraysMutex, HDF_mutex);
                    MPI_Comm commDup1 = commDup;
                    meshBnd->PrintParallelVTKHDFDataArray(
                        fname + "_bnd",
                        fnameSeries.size() ? fnameSeries + "_bnd" : "",
                        namesScalar.size(), namesVector.size(),
                        0, 0, //! vectors number is not cDim but 2
                        [&](int idata)
                        {
                            return namesScalar.at(idata); // cellNames
                        },
                        [&](int idata, index iv)
                        {
                            return (*outDistBnd)[iv][offsetsScalar.at(idata)]; // cellData
                        },
                        [&](int idata)
                        {
                            return namesVector.at(idata);
                        },
                        [&](int idata, index iv, int idim)
                        {
                            return (*outDistBnd)[iv][offsetsVector.at(idata) + idim];
                        },
                        [](int idata)
                        {
                            return "error"; // pointNames
                        },
                        [](int idata, index iv)
                        {
                            return std::nan("0"); // pointData
                        },
                        [](int idata)
                        {
                            return "error"; // pointNames
                        },
                        [](int idata, index iv, int idim)
                        {
                            return std::nan("0"); // pointData
                        },
                        tSimu, commDup);
                    MPI_Comm_free(&commDup1);
                };
                // if (outBndFuture.at(2).valid())
                //     outBndFuture.at(2).wait();
                // MPI::Barrier(mpi.comm);
                // outBndFuture.at(2) = std::async(std::launch::async, outBndRun);
                fOuts.push_back(outBndRun);
                // outBndRun();
            }
        }
        auto runFOuts = [fOuts, meshRead, boundaryRead]() mutable
        {
            // Empty the stored callable's captures when its work finishes;
            // a completed std::future may outlive the output operation.
            auto retainedRead = std::move(meshRead);
            auto retainedBoundaryRead = std::move(boundaryRead);
            auto outputs = std::move(fOuts);
            for (auto &f : outputs)
                f();
        };
        // A prepared legacy writer may use its isolated output communicator on
        // a worker. Native workspace setup still runs synchronously here.
        bool useAsyncOut = config.dataIOControl.allowAsyncPrintData && !nativeOutput;
#ifndef H5_HAVE_THREADSAFE
        if (config.dataIOControl.outPltVTKHDFFormat)
            useAsyncOut = false;
#endif
        if (config.dataIOControl.outPltVTKHDFFormat)
            if (MPI::GetMPIThreadLevel() < MPI_THREAD_MULTIPLE)
                useAsyncOut = false;

        // std::cout << fOuts.size() << std::endl;
        if (outSeqFuture.valid())
            outSeqFuture.wait();
        if (useAsyncOut)
            outSeqFuture = std::async(std::launch::async, runFOuts);
        else
            runFOuts();

        DNDS_MPI_InsertCheck(mpi, "EulerSolver<model>::PrintData === bnd output done");
    }

    DNDS_SWITCH_INTELLISENSE(template <EulerModel model>, )
    /** @brief Write a checkpoint/restart file containing the current solution.
     *
     *  Serializes the conservative variable DOF array and cell ordering information
     *  to either JSON (per-rank directory) or HDF5 (single file with original indices
     *  for redistribution support). Also writes the current configuration.
     *
     *  @param fname  Base filename for the restart output.
     */
    void EulerSolver<model>::PrintRestart(std::string fname)
    {
        auto checkpointRead = mesh->AcquireRead();
        if (config.dataIOControl.restartWriter.type == "JSON")
        {
            std::filesystem::path outPath;
            outPath = {fname + "_p" + std::to_string(mpi.size) + "_restart.dir"};
            createOutputDirAsDir(outPath, mpi, OutputDirMode::Fast);
            char BUF[512];
            std::sprintf(BUF, "%04d", mpi.rank);
            fname = getStringForcePath(outPath / (std::string(BUF) + ".json"));
            config.restartState.lastRestartFile = getStringForcePath(outPath);
        }
        else if (config.dataIOControl.restartWriter.type == "H5")
        {
            fname += "_p" + std::to_string(mpi.size) + ".restart.dnds.h5";
            std::filesystem::path outPath = fname;
            createOutputDir(outPath, mpi, OutputDirMode::Fast);
            config.restartState.lastRestartFile = fname;
        }
        else
            DNDS_assert_info(false, "restartWriter is invalid");

        Serializer::SerializerBaseSSP serializerP = config.dataIOControl.restartWriter.BuildSerializer(mpi);

        serializerP->OpenFile(fname, false);
        if (!serializerP->IsPerRank())
        {
            // H5 path: write with origIndex for redistribution support
            std::vector<index> origIdx(mesh->NumCell());
            for (index i = 0; i < mesh->NumCell(); i++)
                origIdx[i] = mesh->OriginalEntityId(Geom::EntityKind::Cell, i);
            u.WriteSerialize(serializerP, "u", origIdx, /*PIG*/ false, /*son*/ false);
        }
        else
        {
            // JSON path: no redistribution support
            u.WriteSerialize(serializerP, "u", /*PIG*/ false, /*son*/ false);
        }
        // Preserve the established checkpoint schema without exporting the
        // editable legacy workspace when native query authority is active.
        Geom::tAdj1Pair originalCellIds;
        originalCellIds.InitPair("checkpoint-cell-original-ids", mpi);
        originalCellIds.father->Resize(mesh->NumCell());
        originalCellIds.son->Resize(0);
        for (index cell = 0; cell < mesh->NumCell(); ++cell)
            originalCellIds(cell, 0) = mesh->OriginalEntityId(Geom::EntityKind::Cell, cell);
        originalCellIds.WriteSerialize(serializerP, "cell2cellOrig", /*PIG*/ false, /*son*/ false);
        serializerP->CloseFile();

        PrintConfig();
    }

    /// Read old Euler H5 checkpoints whose row keys were stored only in the
    /// sibling cell2cellOrig array. These keys are identities, never row offsets.
    /// Current keys must use that same domain; independently numbered native
    /// mesh identities cannot be matched by guessing their row positions.
    template <class TPair>
    void read_euler_restart_redistributed(TPair &destination,
                                          const Serializer::SerializerBaseSSP &serializerP,
                                          const std::vector<index> &currentKeys)
    {
        const auto cwd = serializerP->GetCurrentPath();
        serializerP->GoToPath("u");
        const bool hasOrigIndex = serializerP->ListCurrentPath().count("origIndex");
        serializerP->GoToPath(cwd);
        if (hasOrigIndex)
        {
            destination.ReadSerializeRedistributed(serializerP, "u", currentKeys);
            return;
        }

        const auto mpi = destination.father->getMPI();
        DNDS::detail::RedistributionCheck(mpi, serializerP->ListCurrentPath().count("cell2cellOrig"),
                                          "Euler H5 restart requires u/origIndex or cell2cellOrig row keys");
        using TArray = typename TPair::t_arr;
        auto values = std::make_shared<TArray>(mpi);
        auto keys = std::make_shared<Geom::tAdj1Pair::t_arr>(mpi);
        auto valueRows = Serializer::ArrayGlobalOffset_EvenSplit;
        auto keyRows = Serializer::ArrayGlobalOffset_EvenSplit;
        values->ReadSerializer(serializerP, "u/father", valueRows);
        keys->ReadSerializer(serializerP, "cell2cellOrig/father", keyRows);
        DNDS::detail::RedistributionCheck(mpi, valueRows == keyRows && values->Size() == keys->Size() && destination.father->Size() == index(currentKeys.size()),
                                          "Euler restart values and cell2cellOrig row counts differ");
        std::vector<index> storedKeys(size_t(keys->Size()));
        for (index row = 0; row < keys->Size(); ++row)
            storedKeys[size_t(row)] = (*keys)(row, 0);
        auto currentMapping = std::make_shared<GlobalOffsetsMapping>();
        currentMapping->setMPIAlignBcast(mpi, index(currentKeys.size()));
        values->createGlobalMapping();
        DNDS::detail::RedistributionCheck(mpi, currentMapping->globalSize() == values->pLGlobalMapping->globalSize(),
                                          "Euler restart and current mesh global cell counts differ");
        // The reverse directory rejects duplicate current keys and keys absent
        // from the mesh. The forward redistribution rejects duplicate stored
        // keys and missing current keys, establishing a global bijection.
        BuildRedistributionPullingIndex(mpi, currentKeys, storedKeys, currentMapping);
        RedistributeArrayWithTransformer<TArray>(mpi, values, storedKeys, currentKeys, destination.father);
    }

    DNDS_SWITCH_INTELLISENSE(template <EulerModel model>, )
    /** @brief Reorder restart data to match current cell ordering using cell2cellOrig mapping.
     *
     *  When restart data was saved with a different partition layout (JSON path),
     *  reads the original cell ordering and permutes the read DOF to match the
     *  current mesh partition. Falls back to direct copy with a warning if
     *  cell2cellOrig is not available.
     *
     *  @param self          Reference to the EulerSolver instance.
     *  @param u             Target DOF array (output, reordered).
     *  @param uRead         DOF array as read from file (input).
     *  @param serializerP   Serializer used to read cell ordering metadata.
     */
    void paste_read_restart_with_cell_ordering(
        EulerSolver<model> &self,
        typename EulerSolver<model>::TDof &u,
        typename EulerSolver<model>::TDof &uRead,
        Serializer::SerializerBaseSSP serializerP)
    {
        auto mesh = self.getMesh();
        auto mpi = self.getMPI();
        auto vfv = self.getVFV();
        auto list_current_path = serializerP->ListCurrentPath();
        if (mpi.rank == 0)
        {
            log() << "Contains: [";
            for (auto &v : list_current_path)
                log() << v << ", ";
            log() << "]";
            log() << std::endl;
        }
        if (list_current_path.count("cell2cellOrig"))
        {
            // TODO: lazy-build this inverse map
            std::unordered_map<index, index> cellOrig2localCell;
            cellOrig2localCell.reserve(mesh->NumCell());
            bool isLocalReorder = true;
            for (index iCell = 0; iCell < mesh->NumCell(); iCell++)
            {
                const auto key = mesh->OriginalEntityId(Geom::EntityKind::Cell, iCell);
                isLocalReorder = key >= 0 && cellOrig2localCell.emplace(key, iCell).second && isLocalReorder;
            }

            Geom::tAdj1Pair cell2cellOrigRead;
            DNDS_MAKE_SSP(cell2cellOrigRead.father, mpi);
            DNDS_MAKE_SSP(cell2cellOrigRead.son, mpi);
            cell2cellOrigRead.ReadSerialize(serializerP, "cell2cellOrig", /*PIG*/ false, /*son*/ false);
            DNDS::detail::RedistributionCheck(mpi, cell2cellOrigRead.father->Size() == u.father->Size() && uRead.father->Size() == u.father->Size(),
                                              "JSON restart values and cell2cellOrig row counts differ");
            std::unordered_set<index> storedKeys;
            for (index iCell = 0; iCell < mesh->NumCell(); iCell++)
            {
                const auto key = cell2cellOrigRead(iCell, 0);
                isLocalReorder = key >= 0 && cellOrig2localCell.count(key) && storedKeys.insert(key).second && isLocalReorder;
            }
            DNDS::detail::RedistributionCheck(mpi, isLocalReorder,
                                              "JSON restart requires unique nonnegative keys matching the local mesh partition");
            for (index iCell = 0; iCell < mesh->NumCell(); iCell++)
            {
                index iCellOrigG = cell2cellOrigRead(iCell, 0);
                u[cellOrig2localCell.at(iCellOrigG)] = uRead[iCell];
            }
        }
        else
        {
            u.CopyFather(uRead);
            log() << TermColor::Red << "!!! Warning !!!\n"
                  << "Reading restart without cell2cellOrig information, ordering could be bad!" << std::endl;
        }
    }

    DNDS_SWITCH_INTELLISENSE(template <EulerModel model>, )
    /** @brief Read a checkpoint/restart file and load the solution into the DOF array.
     *
     *  Supports two file formats:
     *  - JSON directory (.dir): per-rank files with local cell ordering reorder.
     *  - HDF5 (.dnds.h5): single file with redistributed read using original cell indices,
     *    supporting different MPI rank counts and partition layouts from the checkpoint.
     *
     *  @param fname  Path to the restart file or directory.
     */
    void EulerSolver<model>::ReadRestart(std::string fname)
    {
        auto checkpointRead = mesh->AcquireRead();
        if (mpi.rank == 0)
            log() << fmt::format("=== Reading Restart From [{}]", fname) << std::endl;
        std::filesystem::path outPath;
        outPath = fname;

        Serializer::SerializerBaseSSP serializerP;

        if (sstringHasSuffix(fname, ".dir"))
        {
            char BUF[512];
            std::sprintf(BUF, "%04d", mpi.rank);
            fname = getStringForcePath(outPath / (std::string(BUF) + ".json"));

            serializerP = std::make_shared<DNDS::Serializer::SerializerJSON>();
            std::dynamic_pointer_cast<DNDS::Serializer::SerializerJSON>(serializerP)->SetUseCodecOnUint8(true);
        }
        else if (sstringHasSuffix(fname, ".dnds.h5"))
        {
            serializerP = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
        }
        else
            DNDS_assert_info(false, "restart file suffix not supported");

        serializerP->OpenFile(fname, true);

        if (!serializerP->IsPerRank())
        {
            // H5 path: use redistributed read (supports different np and partition layout)
            std::vector<index> newOrigIdx(mesh->NumCell());
            for (index i = 0; i < mesh->NumCell(); i++)
                newOrigIdx[i] = mesh->OriginalEntityId(Geom::EntityKind::Cell, i);

            read_euler_restart_redistributed(u, serializerP, newOrigIdx);
        }
        else
        {
            // JSON path: read with same-partition, reorder locally
            TDof uRead;
            vfv->BuildUDof(uRead, nVars, false, false);
            uRead.ReadSerialize(serializerP, "u", /*PIG*/ false, /*son*/ false);
            DNDS::detail::RedistributionCheck(mpi, uRead.father->Size() == u.father->Size(),
                                              "JSON restart value row count differs from the current partition");
            // Doing reorder
            paste_read_restart_with_cell_ordering(*this, u, uRead, serializerP);
        }

        u.trans.startPersistentPull();
        u.trans.waitPersistentPull();

        MPI::Barrier(mpi.comm);
        serializerP->CloseFile();
        if (mpi.rank == 0)
            log() << fmt::format("=== Read Restart") << std::endl;
    }

    DNDS_SWITCH_INTELLISENSE(template <EulerModel model>, )
    /** @brief Load selected DOF components from a restart file written by a different solver configuration.
     *
     *  Reads a restart file that may have a different number of variables (e.g.,
     *  loading a laminar solution into a RANS solver) and copies only the specified
     *  variable dimensions (dimStore) into the current DOF array. Supports both
     *  JSON and HDF5 restart formats with redistribution.
     *
     *  @param fname     Path to the other solver's restart file.
     *  @param dimStore  Indices of DOF components to copy from the restart file.
     */
    void EulerSolver<model>::ReadRestartOtherSolver(std::string fname, const std::vector<int> &dimStore)
    {
        auto checkpointRead = mesh->AcquireRead();
        ArrayDOFV<Eigen::Dynamic> readBuf;
        DNDS_MAKE_SSP(readBuf.father, mpi);
        DNDS_MAKE_SSP(readBuf.son, mpi);

        if (mpi.rank == 0)
            log() << fmt::format("=== Reading Other Solver Restart From [{}]", fname) << std::endl;
        std::filesystem::path outPath;
        outPath = fname;

        Serializer::SerializerBaseSSP serializerP;
        if (sstringHasSuffix(fname, ".dir"))
        {
            char BUF[512];
            std::sprintf(BUF, "%04d", mpi.rank);
            fname = getStringForcePath(outPath / (std::string(BUF) + ".json"));

            serializerP = std::make_shared<DNDS::Serializer::SerializerJSON>();
            std::dynamic_pointer_cast<DNDS::Serializer::SerializerJSON>(serializerP)->SetUseCodecOnUint8(true);
        }
        else if (sstringHasSuffix(fname, ".dnds.h5"))
        {
            serializerP = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
        }
        else
            DNDS_assert_info(false, "restart file suffix not supported");

        serializerP->OpenFile(fname, true);

        if (!serializerP->IsPerRank())
        {
            // H5 path: use redistributed read (supports different np and partition layout)
            std::vector<index> newOrigIdx(mesh->NumCell());
            for (index i = 0; i < mesh->NumCell(); i++)
                newOrigIdx[i] = mesh->OriginalEntityId(Geom::EntityKind::Cell, i);

            // Peek at the file to determine the stored nVars (row dimension),
            // then pre-size readBuf so RedistributeArrayWithTransformer can copy into it.
            {
                auto meta = readBuf.father->ReadSerializerMeta(serializerP, "u/father");
                // Fixed-width DOFs store zero in row_size_dynamic. Resolve the
                // matrix dimensions from their own signature/metadata instead.
                const auto [rows, columns, maxRows, maxColumns] =
                    readBuf.father->GetDerivedArraySignatureInts(meta.derived_type);
                const auto variables = rows >= 0 ? rows : meta.mat_nRow_dynamic;
                DNDS_check_throw_info(columns == 1 && (rows >= 0 || rows == DynamicSize) && variables > 0,
                                      "other-solver restart must store uniform column-vector DOFs");
                readBuf.father->Resize(mesh->NumCell(), variables, 1);
                readBuf.son->Resize(0, variables, 1);
            }

            read_euler_restart_redistributed(readBuf, serializerP, newOrigIdx);

            int iMax = std::min(u.RowSize(), readBuf.RowSize()) - 1;
            DNDS::detail::RedistributionCheck(mpi,
                                              std::all_of(dimStore.begin(), dimStore.end(),
                                                          [&](int item)
                                                          { return item >= 0 && item <= iMax; }),
                                              "restart variable selection is outside the stored or current DOF dimensions");

            for (index iCell = 0; iCell < mesh->NumCell(); iCell++)
                u[iCell](dimStore) = readBuf[iCell](dimStore);
        }
        else
        {
            // JSON path: read with same-partition, reorder locally
            readBuf.ReadSerialize(serializerP, "u", /*PIG*/ false, /*son*/ false);

            DNDS::detail::RedistributionCheck(mpi, readBuf.father->Size() == u.father->Size(),
                                              "JSON restart value row count differs from the current partition");
            int iMax = std::min(u.RowSize(), readBuf.RowSize()) - 1;
            DNDS::detail::RedistributionCheck(mpi,
                                              std::all_of(dimStore.begin(), dimStore.end(),
                                                          [&](int item)
                                                          { return item >= 0 && item <= iMax; }),
                                              "restart variable selection is outside the stored or current DOF dimensions");
            TDof uRead, reordered;
            vfv->BuildUDof(uRead, nVars, false, false);
            vfv->BuildUDof(reordered, nVars, false, false);
            uRead.setConstant(0);
            reordered.setConstant(0);
            for (index iCell = 0; iCell < mesh->NumCell(); iCell++)
                uRead[iCell](dimStore) = readBuf[iCell](dimStore);

            paste_read_restart_with_cell_ordering(*this, reordered, uRead, serializerP);
            for (index iCell = 0; iCell < mesh->NumCell(); iCell++)
                u[iCell](dimStore) = reordered[iCell](dimStore);
        }

        u.trans.startPersistentPull();
        u.trans.waitPersistentPull();

        serializerP->CloseFile();
        if (mpi.rank == 0)
            log() << fmt::format("=== Read Restart") << std::endl;
    }
}
