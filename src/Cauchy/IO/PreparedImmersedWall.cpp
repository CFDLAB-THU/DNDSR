#include "PreparedImmersedWall.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/IO/HDFOutputCompression.hpp"
#include "Geom/IO/VTKHDFOutput.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <map>

namespace DNDS::Cauchy
{
    Geom::VTKHDFSettings ImmersedOutputSettings(const OutputSettings &output)
    {
        Geom::VTKHDFSettings settings;
        settings.deflateLevel = output.hdfDeflateLevel;
        settings.chunkSize = output.hdfChunkSize;
        settings.bitshuffleLZ4 = output.hdfBitshuffleLZ4;
        settings.compression = output.hdfCompression;
        settings.compressionLevel = output.hdfCompressionLevel;
        if (!settings.chunkSize && (settings.deflateLevel > 0 || settings.bitshuffleLZ4 ||
                                    (settings.compression != "auto" && settings.compression != "none")))
            settings.chunkSize = Serializer::HDF5Compression::defaultChunkSize;
        return settings;
    }

    struct PreparedImmersedWall::Data
    {
        std::vector<Geom::Cartesian::PhysicalWallCell> cells;
        std::vector<ImmersedSiteObservation> rows;
        real time = 0;
        int dimension = 0;
        bool acm = false;
        ImmersedObservationMetadata metadata;
    };

    PreparedImmersedWall PreparedImmersedWall::Capture(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                                       std::vector<Geom::Cartesian::PhysicalWallCell> cells,
                                                       const std::vector<ImmersedSiteObservation> &rows,
                                                       real time, int dimension, bool acm, ImmersedObservationMetadata metadata)
    {
        const MPIInfo mpi(context->Communicator());
        std::vector<std::array<index, 13>> keys;
        std::vector<std::array<real, 24>> values;
        std::vector<std::vector<index>> send(size_t(mpi.size));
        context->LocalStage([&]
                            {
            for (const auto &row : rows)
            {
                DNDS_check_throw_info(row.ownerRank >= 0 && row.ownerRank < mpi.size && row.ownerRow >= 0 && row.loads.area > 0,
                                      "invalid physical wall output owner or area");
                send[size_t(row.ownerRank)].push_back(index(keys.size()));
                keys.push_back({row.ownerRow, row.body, row.primitive, row.site, index(row.heatAvailable), index(row.powerAvailable),
                                row.loads.stateFallbacks, row.loads.equilibriumSites, row.loads.molecularSites, row.loads.resolvedSites,
                                index(row.shearAvailable), index(row.leakageAvailable), row.loads.mixedSites});
                std::array<real, 24> v{};
                v[0] = row.loads.area; v[1] = row.loads.minimumPressure * row.loads.area;
                for (int d = 0; d < 3; ++d)
                {
                    v[2+d] = row.point[d] * row.loads.area;
                    v[5+d] = row.normal[d] * row.loads.area;
                    v[8+d] = row.loads.pressureForce[d];
                    v[11+d] = row.loads.viscousForce[d];
                    v[14+d] = row.loads.moment[d];
                    v[20+d] = row.pivot[d] * row.loads.area;
                }
                v[17] = row.loads.heatIntoWall;
                v[18] = row.mechanicalPower; v[19] = row.loads.leakage;
                v[23] = row.loads.maximumStationHeight;
                values.push_back(v);
            } });
        const auto receivedKeys = Geom::Setup::ExchangeRecords(context, keys, send);
        const auto received = Geom::Setup::ExchangeRecords(context, values, send);
        auto data = std::make_shared<Data>();
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(receivedKeys.sourceOffsets == received.sourceOffsets, "physical wall output route mismatch");
            data->cells = std::move(cells); data->rows.resize(data->cells.size());
            data->time = time; data->dimension = dimension; data->acm = acm;
            data->metadata = metadata;
            auto ids = receivedKeys.rows.Read(); auto value = received.rows.Read();
            std::vector<real> weightedPressure(data->cells.size());
            std::map<std::pair<index, index>, size_t> ownerRows;
            std::map<index, index> bodyRows;
            for (size_t i = 0; i < data->cells.size(); ++i)
                ownerRows.emplace(std::make_pair(data->cells[i].body, bodyRows[data->cells[i].body]++), i);
            for (index i = 0; i < received.rows.RowCount(); ++i)
            {
                const auto found = ownerRows.find({ids.View()(i, 1), ids.View()(i, 0)});
                DNDS_check_throw_info(found != ownerRows.end(), "physical wall output row is unavailable");
                const auto j = found->second;
                const auto &cell = data->cells[size_t(j)];
                DNDS_check_throw_info(ids.View()(i, 1) == cell.body && ids.View()(i, 2) == cell.primitive && ids.View()(i, 3) == cell.site,
                                      "physical wall output identity mismatch");
                auto &row = data->rows[size_t(j)];
                const auto *v = value.View().Row(i);
                row.loads.area += v[0]; weightedPressure[size_t(j)] += v[1];
                for (int d = 0; d < 3; ++d)
                {
                    row.point[d] += v[2+d]; row.normal[d] += v[5+d];
                    row.loads.pressureForce[d] += v[8+d]; row.loads.viscousForce[d] += v[11+d];
                    row.loads.moment[d] += v[14+d];
                    row.pivot[d] += v[20+d];
                }
                row.loads.heatIntoWall += v[17]; ++row.loads.sites;
                row.mechanicalPower += v[18]; row.loads.leakage += v[19];
                row.loads.maximumStationHeight = v[23];
                row.heatAvailable = row.loads.sites == 1 ? bool(ids.View()(i,4)) : row.heatAvailable && bool(ids.View()(i,4));
                row.powerAvailable = row.loads.sites == 1 ? bool(ids.View()(i,5)) : row.powerAvailable && bool(ids.View()(i,5));
                row.shearAvailable = row.loads.sites == 1 ? bool(ids.View()(i,10)) : row.shearAvailable && bool(ids.View()(i,10));
                row.leakageAvailable = row.loads.sites == 1 ? bool(ids.View()(i,11)) : row.leakageAvailable && bool(ids.View()(i,11));
                row.loads.stateFallbacks += ids.View()(i,6); row.loads.equilibriumSites += ids.View()(i,7);
                row.loads.molecularSites += ids.View()(i,8); row.loads.resolvedSites += ids.View()(i,9);
                row.loads.mixedSites += ids.View()(i,12);
            }
            for (size_t i = 0; i < data->cells.size(); ++i)
            {
                auto &row = data->rows[i];
                DNDS_check_throw_info(row.loads.sites == 1 && row.loads.area > 0,
                                      "physical wall output requires exactly one site per selected display cell");
                row.loads.minimumPressure = weightedPressure[i] / row.loads.area;
                for (int d = 0; d < 3; ++d) { row.point[d] /= row.loads.area; row.normal[d] /= row.loads.area; row.pivot[d] /= row.loads.area; }
            } });
        return PreparedImmersedWall(std::move(data));
    }

    void PreparedImmersedWall::Write(const std::string &prefix, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                     const Geom::VTKHDFSettings &requested) const
    {
        const MPIInfo mpi(context->Communicator());
        auto settings = requested;
        const auto selection = SelectHDFOutput(mpi.comm, settings.chunkSize, settings.deflateLevel,
                                               settings.bitshuffleLZ4, settings.compression);
        settings.chunkSize = selection.chunkSize;
        settings.compression = selection.filter;
        Geom::NativeMeshOutput mesh;
        const auto &cells = _data->cells;
        index count = 0, cellCount = index(cells.size()), connectivityCount = 0;
        std::vector<Geom::tPoint> nodes;
        std::vector<index> nodeIds;
        std::vector<index> localConnectivity;
        context->LocalStage([&]
                            {
            std::map<std::pair<index, index>, index> nodeRows;
            for (const auto &cell : cells)
            {
                DNDS_check_throw_info(cell.nodeCount >= 2 && cell.nodeCount <= 4, "invalid physical wall output cell");
                for (int n = 0; n < cell.nodeCount; ++n)
                {
                    auto [it, inserted] = nodeRows.emplace(std::make_pair(cell.body, cell.nodeIds[n]), index(nodes.size()));
                    if (inserted) { nodes.push_back(cell.nodes[n]); nodeIds.push_back(cell.nodeIds[n]); }
                    else
                    {
                        const auto scale = std::max(real(1), cell.nodes[n].norm());
                        DNDS_check_throw_info((nodes[size_t(it->second)] - cell.nodes[n]).norm() <= 128 * std::numeric_limits<real>::epsilon() * scale,
                                              "physical wall node identity collision");
                    }
                    localConnectivity.push_back(it->second);
                }
            }
            count = index(nodes.size()); connectivityCount = index(localConnectivity.size()); });
        index pointOffset = 0, cellOffset = 0, connectivityOffset = 0;
        MPI_Exscan(&count, &pointOffset, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        MPI_Exscan(&cellCount, &cellOffset, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        MPI_Exscan(&connectivityCount, &connectivityOffset, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        if (mpi.rank == 0)
            pointOffset = cellOffset = connectivityOffset = 0;
        MPI_Allreduce(&count, &mesh.globalNodes, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        MPI_Allreduce(&cellCount, &mesh.globalCells, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        MPI_Allreduce(&connectivityCount, &mesh.globalConnectivity, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        mesh.nodeOffset = pointOffset;
        mesh.cellOffset = cellOffset;
        context->LocalStage([&]
                            {
            mesh.coordinates = Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(count), 3));
            auto xyz = mesh.coordinates.Write();
            for (index node = 0; node < count; ++node)
            {
                for (int d = 0; d < 3; ++d) xyz.View()(node, d) = nodes[size_t(node)][d];
                mesh.pointSourceRows.push_back(node);
            }
            for (auto node : localConnectivity) mesh.connectivity.push_back(pointOffset + node);
            index offset = connectivityOffset;
            mesh.offsets.push_back(offset);
            for (const auto &cell : cells)
            {
                mesh.types.push_back(cell.nodeCount == 2 ? 3 : cell.nodeCount == 3 ? 5 : 9);
                offset += cell.nodeCount; mesh.offsets.push_back(offset);
            } });
        Geom::VTKHDFExtraFields extra;
        extra.fieldStrings.push_back({"PhysicalWallConvention", {"body-outward normal; force on body; heat into wall; physical estimate independent of Cartesian flux"}});
        extra.fieldStrings.push_back({"PhysicalWallUnits", {_data->acm ? "ACM force and pressure per density" : "compressible code units", _data->dimension == 2 ? "per unit depth" : "three dimensional"}});
        extra.fieldStrings.push_back({"IdentityEncoding", {"each 64-bit identity is stored as unsigned high and low 32-bit halves; all ones denotes unavailable"}});
        extra.fieldStrings.push_back({"QuantityConvention", {"area is physical quadrature weight; forces and moment are integrated; traction is area-average tangential viscous force; leakage is unsigned velocity defect; power is force dotted with wall velocity"}});
        const auto &m = _data->metadata;
        extra.fieldStrings.push_back({"ObservationProvenance", {m.internal ? "internal" : "accepted", std::to_string(m.acceptedStep), std::to_string(m.trial), std::to_string(m.attempt), std::to_string(m.stage), std::to_string(m.coupledStage), std::to_string(m.iteration), std::to_string(m.sequence)}});
        extra.fieldStrings.push_back({"ObservationProvenanceFields", {"kind", "accepted_step", "trial", "attempt", "stage", "coupled_stage", "iteration", "sequence"}});
        extra.fieldReals.push_back({"EvaluationTime", {_data->time}});
        const std::array<std::string, 30> scalars{
            "Area", "Pressure", "HeatIntoWall", "HeatAvailable", "MechanicalPower", "PowerAvailable", "UnsignedLeakage",
            "StateFallbacks", "ResolvedSites", "EquilibriumSites", "MolecularSites", "Zone",
            "BodyIdHigh32", "BodyIdLow32", "PrimitiveIdHigh32", "PrimitiveIdLow32", "SiteIdHigh32", "SiteIdLow32",
            "PatchIdHigh32", "PatchIdLow32", "ParentIdHigh32", "ParentIdLow32", "SourceIdHigh32", "SourceIdLow32", "ShearAvailable", "MomentAvailable", "LeakageAvailable", "PressureAvailable", "MixedSites", "StationHeight"};
        const std::array<std::string, 7> vectors{"Normal", "EvaluationPoint", "PressureForce", "ViscousForce", "Moment", "TangentialTraction", "MomentPivot"};
        const auto &rows = _data->rows;
        Geom::WriteVTKHDF(mesh, mpi, 0, prefix + "_ibm", "", _data->time, settings, extra, int(scalars.size()), int(vectors.size()), 2, 0, [&](int i)
                          { return scalars[size_t(i)]; }, [&](int i, index row) -> real
                          {
                              const auto &r = rows[size_t(row)]; const auto &cell = cells[size_t(row)];
                              if (i == 0) return r.loads.area;
                              if (i == 1) return r.loads.minimumPressure;
                              if (i == 2) return r.loads.heatIntoWall;
                              if (i == 3) return real(r.heatAvailable);
                              if (i == 4) return r.mechanicalPower;
                              if (i == 5) return real(r.powerAvailable);
                              if (i == 6) return r.loads.leakage;
                              if (i == 7) return real(r.loads.stateFallbacks);
                              if (i == 8) return real(r.loads.resolvedSites);
                              if (i == 9) return real(r.loads.equilibriumSites);
                              if (i == 10) return real(r.loads.molecularSites);
                              if (i == 11) return real(cell.zone);
                              if (i == 24) return real(r.shearAvailable);
                              if (i == 25) return real(r.shearAvailable);
                              if (i == 26) return real(r.leakageAvailable);
                              if (i == 27) return 1;
                              if (i == 28) return real(r.loads.mixedSites);
                              if (i == 29) return r.loads.maximumStationHeight;
                              const index ids[] = {cell.body, cell.primitive, cell.site, cell.patch, cell.parent, cell.source};
                              const int id = (i - 12) / 2;
                              const auto bits = uint64_t(ids[id]);
                              return real(uint32_t((i % 2 == 0) ? bits >> 32 : bits)); }, [&](int i)
                          { return vectors[size_t(i)]; }, [&](int i, index row, rowsize d) -> real
                          {
                              const auto &r = rows[size_t(row)];
                              if (i == 0) return r.normal[d];
                              if (i == 1) return r.point[d];
                              if (i == 2) return r.loads.pressureForce[d];
                              if (i == 3) return r.loads.viscousForce[d];
                              if (i == 4) return r.loads.moment[d];
                              if (i == 6) return r.pivot[d];
                              real normalForce = 0;
                              for (int k = 0; k < 3; ++k) normalForce += r.normal[k] * r.loads.viscousForce[k];
                              return (r.loads.viscousForce[d] - r.normal[d] * normalForce) / r.loads.area; }, [](int i)
                          { return i == 0 ? "NodeIdHigh32" : "NodeIdLow32"; }, [&](int i, index row) -> real
                          {
                              const auto bits = uint64_t(nodeIds[size_t(row)]);
                              return real(uint32_t(i == 0 ? bits >> 32 : bits)); });
    }
}
