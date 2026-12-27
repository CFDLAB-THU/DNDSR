#include "Cauchy/IO/OutputMeasurement.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/IO/PreparedCheckpoint.hpp"
#include "Cauchy/IO/HDFOutputCompression.hpp"
#include "Cauchy/IO/DomainGeometryArchive.hpp"
#include "Cauchy/IO/StateArchive.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"

namespace DNDS::Cauchy
{
    struct PreparedCheckpoint::Data
    {
        // Only synchronous, aliased host output retains solver read leases.
        std::optional<DomainStateSnapshot> pin;
        std::string name;
        real time, dt;
        index step;
        std::optional<real> historyDt;
        Json metadata;
        Runtime::Array<index> ids;
        CheckpointMetadata::MeshEnvelope mesh;
        std::shared_ptr<Runtime::CommunicationContext> communication;
        std::vector<std::pair<std::string, Runtime::Array<real>>> fields;
        bool internal;
        Data(const DomainStateSnapshot &state, Json description, Runtime::Array<index> cellIds,
             CheckpointMetadata::MeshEnvelope envelope, std::shared_ptr<Runtime::CommunicationContext> comm, bool active)
            : name(state.Name()), time(state.Time()), dt(state.LastAcceptedDt()), step(index(state.Epoch().acceptedStep)),
              historyDt(state.PreviousState() ? std::make_optional(state.PreviousDt()) : std::nullopt),
              metadata(std::move(description)), ids(std::move(cellIds)), mesh(std::move(envelope)),
              communication(std::move(comm)), internal(active) {}
    };
    PreparedCheckpoint::PreparedCheckpoint(DomainStateSnapshot snapshot, Json metadata, Runtime::Array<index> ids,
                                           CheckpointMetadata::MeshEnvelope mesh, std::shared_ptr<Runtime::CommunicationContext> communication,
                                           bool detached, std::optional<InternalFields> internal, Runtime::ExecutionContext compute, OutputStaging &staging)
        : _data(std::make_shared<Data>(snapshot, std::move(metadata), std::move(ids), std::move(mesh), std::move(communication), bool(internal)))
    {
        DNDS_check_throw_info(_data->communication, "prepared checkpoint requires an I/O communicator");
        const auto add = [&](const auto &array, const std::string &name, bool copyHost)
        { _data->fields.emplace_back(name, staging.HostValues(array, compute, name, copyHost)); };
        const auto equation = [&](const EquationDofs &state, const std::string &prefix, bool copyHost)
        {
            for (index i = 0; i < state.PhysicalFieldNumber(); ++i)
                add(state.PhysicalField(i).Owned(), prefix + std::to_string(i), copyHost);
        };
        equation(snapshot.Means(), "state_field_", detached);
        if (snapshot.Reconstruction())
            equation(*snapshot.Reconstruction(), "reconstruction_field_", detached);
        if (snapshot.LimitedVRHistory())
            add(*snapshot.LimitedVRHistory(), "limited_vr_history", detached);
        if (snapshot.PreviousState())
            equation(*snapshot.PreviousState(), "history_field_", detached);
        if (internal)
        {
            for (size_t i = 0; i < internal->equations.size(); ++i)
            {
                const auto &[name, state] = internal->equations[i];
                equation(state, name, detached && i >= internal->ownedEquations);
            }
            for (const auto &[name, array] : internal->arrays)
                add(array, name, detached);
        }
        if (!detached)
            _data->pin.emplace(std::move(snapshot));
    }
    void PreparedCheckpoint::AttachStatistics(Json metadata, Runtime::Array<real> values)
    {
        _data->metadata["statistics"] = std::move(metadata);
        _data->fields.emplace_back("statistics", std::move(values));
    }

    void PreparedCheckpoint::SelectRows(const std::vector<index> &rows)
    {
        auto &data = *_data;
        const auto sourceRows = data.ids.RowCount();
        const auto select = [&](const auto &source)
        {
            using T = typename std::decay_t<decltype(source)>::value_type;
            DNDS_check_throw_info(source.GetDevice() == Runtime::Device::Host() && source.RowCount() == sourceRows,
                                  "checkpoint endpoint payload has inconsistent row count");
            const auto read = source.Read();
            return Runtime::BuildArrayRows<T>(rows.size(), [&](size_t i)
                                              { return size_t(source.RowSize(rows[i])); }, [&](size_t i, auto output)
                                              {
                const auto input = read.BorrowRow(rows[i]);
                std::copy(input.begin(), input.end(), output.begin()); }, source.Layout().IsVariable() ? std::optional<size_t>{} : std::optional<size_t>{size_t(source.Layout().Width())});
        };
        for (const auto row : rows)
            DNDS_check_throw_info(row >= 0 && row < sourceRows, "invalid checkpoint endpoint row");
        for (auto &entry : data.fields)
            entry.second = select(entry.second);
        if (data.mesh.activity)
            data.mesh.activity = select(*data.mesh.activity);
        if (data.mesh.pressureComponents)
            data.mesh.pressureComponents = select(*data.mesh.pressureComponents);
        data.ids = select(data.ids);
    }

    bool PreparedCheckpoint::Detached() const { return !_data->pin; }
    void PreparedCheckpoint::Write(const std::string &path, const Json &resolved, const Json &outputController) const
    {
        const auto &data = *_data;
        const MPIInfo mpi(data.communication->Communicator());
        const OutputMeasurement file("checkpoint_file");
        auto serializer = std::make_shared<Serializer::SerializerH5>(mpi);
        const auto output = resolved.contains("output") ? resolved.at("output").get<OutputSettings>() : OutputSettings{};
        const auto selection = SelectHDFOutput(mpi.comm, output.checkpointHdfChunkSize, output.checkpointHdfDeflateLevel,
                                               output.checkpointHdfBitshuffleLZ4, output.checkpointHdfCompression);
        serializer->SetChunkAndCompression(selection.chunkSize,
                                           {output.checkpointHdfDeflateLevel, output.checkpointHdfBitshuffleLZ4,
                                            selection.filter, output.checkpointHdfCompressionLevel});
        serializer->OpenFile(path, false);
        serializer->WriteInt("cauchy_format", 6);
        if (data.internal)
            serializer->WriteInt("cauchy_internal_format", 1);
        serializer->WriteString("resolved_config", resolved.dump());
        const auto &metadata = data.metadata;
        serializer->WriteString("metadata_json", metadata.dump());
        if (!outputController.is_null() && metadata.at("restart_scope") != "latest_iterate")
            serializer->WriteString("output_controller_json", outputController.dump());
        serializer->WriteString("domain_name", data.name);
        serializer->WriteReal("accepted_time", data.time);
        serializer->WriteReal("last_accepted_dt", data.dt);
        serializer->WriteIndex("accepted_step", data.step);
        Runtime::WriteArray(data.ids, serializer, "cell_ids", mpi);
        if (data.mesh.activity)
            Runtime::WriteArray(*data.mesh.activity, serializer, "overset_activity", mpi);
        if (data.mesh.leafActivity)
        {
            DNDS_check_throw_info(data.mesh.leafIds, "leaf activity lacks identities");
            Runtime::WriteArray(*data.mesh.leafIds, serializer, "overset_leaf_ids", mpi);
            Runtime::WriteArray(*data.mesh.leafActivity, serializer, "overset_leaf_activity", mpi);
        }
        if (data.mesh.pressureComponents)
            Runtime::WriteArray(*data.mesh.pressureComponents, serializer, "pressure_components", mpi);
        if (data.mesh.archive)
            data.mesh.archive->Write(data.communication, serializer);
        if (data.historyDt)
            serializer->WriteReal("history_dt", *data.historyDt);
        for (const auto &[key, values] : data.fields)
            Runtime::WriteArray(values, serializer, key, mpi);
        serializer->CloseFile();
    }
}
