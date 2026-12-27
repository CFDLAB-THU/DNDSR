#include "Cauchy/Core/Domain.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/IO/StateArchive.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"
#include <limits>
#include <set>

#include "Cauchy/IO/CheckpointMetadata.hpp"

namespace DNDS::Cauchy
{
    using namespace CheckpointMetadata;
    std::unique_ptr<IO::DomainInternalCheckpointRead> Domain::PrepareInternalCheckpointRead(const std::string &path, const Json &resolved)
    {
        _execution.Synchronize();
        const MPIInfo mpi(_problem.finiteVolume.Metrics().Communicator());
        auto result = std::make_unique<IO::DomainInternalCheckpointRead>();
        auto serializer = std::make_shared<Serializer::SerializerH5>(mpi);
        serializer->OpenFile(path, true);
        int format = 0;
        index acceptedStep = 0;
        real acceptedTime = 0;
        serializer->ReadInt("cauchy_internal_format", format);
        serializer->ReadIndex("accepted_step", acceptedStep);
        serializer->ReadReal("accepted_time", acceptedTime);
        std::string serializedMetadata, serializedConfig;
        serializer->ReadString("metadata_json", serializedMetadata);
        serializer->ReadString("resolved_config", serializedConfig);
        const auto metadata = Json::parse(serializedMetadata, nullptr, false);
        const auto storedConfig = Json::parse(serializedConfig, nullptr, false);
        const bool polynomial = bool(_problem.finiteVolume.PolynomialReconstruction());
        bool configured = false;
        MPI::LocalStage(mpi, [&]
                        { configured = storedConfig.is_object() && ConfigurationSelected(storedConfig, resolved, true); });
        int valid = format == 1 && metadata.is_object() && storedConfig.is_object() &&
                    metadata.value("restart_scope", std::string{}) == "exact_internal" &&
                    configured && _state.timeStepper &&
                    metadata.value("time_method", std::string{}) == _state.timeStepper->Method() &&
                    metadata.value("polynomial_reconstruction", true) == polynomial &&
                    (!polynomial || !_state.exactReconstructionRollback || metadata.contains("reconstruction_storage")) &&
                    (!metadata.contains("update_policy") || metadata.at("update_policy") == UpdatePolicyMetadata()) &&
                    metadata.value("reconstruction", Json()) == _problem.finiteVolume.ReconstructionMetadata();
        valid = MPI::AllreduceValue<MPI::Reduction::Min>(valid, mpi.comm);
        DNDS_check_throw_info(valid, "Cauchy exact internal checkpoint metadata differs");
        const auto rowCount = StoredRows(serializer, "cell_ids");
        const auto range = EvenSplitRange(mpi.rank, mpi.size, rowCount);
        const Serializer::ArrayGlobalOffset shard{range.second - range.first, range.first};
        auto ids = Runtime::ReadArray<index, Runtime::FixedRows<1>>(serializer, "cell_ids", mpi, shard);
        auto context = std::make_shared<Runtime::CommunicationContext>(mpi.comm);
        const bool cartesian = _problem.finiteVolume.Metrics().IsCartesian();
        const auto rowFormat = metadata.value("cartesian_field_rows", std::string{});
        DNDS_check_throw_info(!cartesian || rowFormat.empty() || rowFormat == "compact_morton_v1",
                              "unsupported Cartesian checkpoint field row format");
        const auto route = Runtime::BuildRowTransferById(context, ids, CellIds(*this), !(cartesian && rowFormat.empty()));
        const auto transfer = [&](const auto &source, auto &destination)
        {
            using T = typename std::decay_t<decltype(source)>::value_type;
            Runtime::PayloadPlan(route, source.Layout(), destination.Layout(), Runtime::ElementSchema::For<T>())
                .Bind(source, destination, Runtime::TransferTransport::Direct,
                      {Runtime::TransferMode::Transient, context, 0})
                .Begin()
                .Wait();
        };
        const auto &time = metadata.at("time_state");
        result->time.schemaVersion = time.at("schema_version").get<int>();
        result->time.method = time.at("method").get<std::string>();
        result->time.pendingDt = time.at("pending_dt").get<real>();
        result->time.startTime = time.at("start_time").get<real>();
        result->time.pendingSteady = time.at("pending_steady").get<bool>();
        result->time.stagesActive = time.at("stages_active").get<bool>();
        result->time.stagePrepared = time.at("stage_prepared").get<bool>();
        result->time.nextStage = time.at("next_stage").get<int>();
        result->time.equation = {time.at("equation").at("inverse_dt").get<real>(),
                                 time.at("equation").at("rhs_scale").get<real>(),
                                 time.at("equation").at("time").get<real>()};
        result->time.bdfHistory = time.at("bdf_history").get<bool>();
        result->time.bdfPreviousDt = time.at("bdf_previous_dt").get<real>();
        result->time.ditrTime = time.at("ditr_time").get<real>();
        result->time.ditrDt = time.at("ditr_dt").get<real>();
        if (time.contains("ditr_settings"))
        {
            const auto &parameters = time.at("ditr_settings");
            const auto variant = parameters.at("variant").get<std::string>();
            DNDS_check_throw_info(variant == "U2R1" || variant == "U2R2",
                                  "unknown exact-checkpoint DITR variant");
            result->time.ditrSettings = ODE::DITRSettings{
                parameters.at("fraction").get<real>(), parameters.at("theta").get<real>(),
                variant == "U2R1" ? ODE::DITRVariant::U2R1 : ODE::DITRVariant::U2R2};
        }
        std::set<std::string> payloadNames;
        const auto readTimeField = [&](const std::string &name, const std::string &prefix, const Json &storage)
        {
            DNDS_check_throw_info(!name.empty() && payloadNames.insert(name).second,
                                  "duplicate exact time-checkpoint payload");
            auto archive = StateArchive::Read(serializer, prefix, storage, mpi, shard);
            std::optional<EquationDofs> field;
            MPI::LocalStage(mpi, [&]
                            {
                field.emplace(EquationDofOperations::NewVector(_state.trial));
                DNDS_check_throw_info(archive.Compatible(*field), "time-checkpoint equation payload differs"); });
            archive.Restore(*field, route, context, _execution.ComputeStream().Context());
            result->time.names.push_back(name);
            result->time.fields.push_back(std::move(*field));
        };
        for (const auto &payload : time.at("payloads"))
            readTimeField(payload.at("name").get<std::string>(),
                          "internal_time_" + std::to_string(result->time.fields.size()) + "_field_", payload.at("storage"));
        if (result->time.schemaVersion == 3)
        {
            result->separateInitial = !time.at("initial_from_accepted").get<bool>();
            if (!result->separateInitial)
            {
                DNDS_check_throw_info(!_sourceStrang, "split source checkpoint requires its transport initial state");
                readTimeField(result->time.method == "ditr" ? "ditr_initial" : "time_initial", "state_field_", metadata.at("state_storage"));
            }
            if (metadata.at("history").get<bool>())
                readTimeField("bdf_previous", "history_field_", metadata.at("state_storage"));
        }
        const auto restoreReconstruction = [&](const char *prefix, const Json &description)
        {
            auto archive = StateArchive::Read(serializer, prefix, description, mpi, shard);
            std::optional<EquationDofs> field;
            MPI::LocalStage(mpi, [&]
                            {
                field.emplace(EquationDofOperations::NewVector(_problem.finiteVolume.ReconstructionGuess(*_state.reconstruction)));
                DNDS_check_throw_info(archive.Compatible(*field), "internal reconstruction payload differs"); });
            archive.Restore(*field, route, context, _execution.ComputeStream().Context());
            return std::move(*field);
        };
        if (polynomial)
        {
            result->endpointWarm.emplace(restoreReconstruction("internal_endpoint_warm_field_", metadata.at("endpoint_warm_storage")));
            result->endpointFinal.emplace(metadata.value("endpoint_final_from_warm", false) ? result->endpointWarm->NumericAlias() : restoreReconstruction("internal_endpoint_final_field_", metadata.at("endpoint_final_storage")));
        }
        const auto entries = serializer->ListCurrentPath();
        const auto restoreCellArray = [&](const std::string &name, index width) -> std::optional<Runtime::Array<real>>
        {
            if (!entries.count(name))
                return std::nullopt;
            auto source = Runtime::ReadArray<real>(serializer, name, mpi, shard);
            const index targetWidth = width > 0 ? width : index(source.Layout().Width());
            std::optional<Runtime::Array<real>> destination;
            MPI::LocalStage(mpi, [&]
                            {
                                DNDS_check_throw_info(targetWidth > 0, "restored checkpoint cell array must have positive width");
                                destination.emplace(Runtime::RowLayout::Dense(_problem.finiteVolume.Metrics().NumCell(), targetWidth)); });
            transfer(source, *destination);
            if (_state.trial.Device() != Runtime::Device::Host())
                MPI::LocalStage(mpi, [&]
                                { destination = destination->To(_state.trial.Device(), _execution.ComputeStream().Context()); });
            return destination;
        };
        if (polynomial)
            result->endpointHistory = restoreCellArray("internal_endpoint_limited_vr_history", 0);
        result->ditr = result->time.method == "ditr";
        if (result->ditr)
            for (int stage = 0; stage < 2; ++stage)
                if (const auto &required = _execution.coupledSourceDerivative[stage])
                {
                    auto &field = result->coupledSourceDerivative[stage];
                    field = restoreCellArray("internal_source_derivative_" + std::to_string(stage), required->Layout().Width());
                    DNDS_check_throw_info(field, "exact DITR quadrature-source restart requires a derivative for each retained stage rate");
                }
        if (polynomial && result->ditr)
        {
            result->middleWarm.emplace(restoreReconstruction("internal_middle_warm_field_", metadata.at("middle_warm_storage")));
            result->middleFinal.emplace(metadata.value("middle_final_from_warm", false) ? result->middleWarm->NumericAlias() : restoreReconstruction("internal_middle_final_field_", metadata.at("middle_final_storage")));
            result->middleHistory = restoreCellArray("internal_middle_limited_vr_history", 0);
        }
        result->nonlinear = NonlinearSolveState::FromJson(metadata.at("nonlinear_state"));
        if (result->nonlinear.terminal && !result->ditr && result->time.method != "bdf1" && result->time.method != "bdf2")
            DNDS_check_throw_info(metadata.value("terminal_dirk_rate_saved", false) &&
                                      payloadNames.count("dirk_rate_" + std::to_string(result->time.nextStage)),
                                  "older terminal DIRK checkpoint lacks the observed stage rate; use a step checkpoint or means-only restart");
        const auto &epoch = metadata.at("trial_epoch");
        result->trialEpoch.acceptedStep = epoch.at("accepted_step").get<uint64_t>();
        result->trialEpoch.trial = epoch.at("trial").get<uint64_t>();
        result->trialEpoch.stage = epoch.at("stage").get<uint64_t>();
        result->trialEpoch.coupledStage = epoch.at("coupled_stage").get<uint64_t>();
        result->trialEpoch.couplingIteration = epoch.at("coupling_iteration").get<uint64_t>();
        result->trialDt = metadata.at("trial_dt").get<real>();
        result->progressTime = metadata.at("progress_time").get<real>();
        serializer->CloseFile();
        // This is the single exact-file provider. Admit every detached
        // stage here, before the accepted state can be reserved. Simulation
        // agrees the provider result with idle control ranks as well. This
        // agreement is mandatory even with numerical preflights disabled.
        MPI::LocalStage(mpi, [&]
                        {
            const auto &cursor = result->time;
            DNDS_check_throw_info(result->trialEpoch.trial > 0 && acceptedStep >= 0 &&
                                      result->trialEpoch.acceptedStep == uint64_t(acceptedStep) &&
                                      cursor.startTime == acceptedTime && cursor.pendingSteady == _steady &&
                                      std::isfinite(result->trialDt) && cursor.pendingDt == result->trialDt &&
                                      (_steady ? result->trialDt == 0 : result->trialDt > 0) &&
                                      (!result->ditr || (cursor.ditrDt == result->trialDt && cursor.ditrTime == acceptedTime)) &&
                                      std::isfinite(result->progressTime),
                                  "invalid exact internal checkpoint cursor");
            if (result->ditr)
                DNDS_check_throw_info(result->nonlinear.convergenceComponents == _implicitControls.residualComponents,
                                      "exact DITR convergence components differ from the solver");
            else
                _execution.implicit->ValidateRestoreState(result->nonlinear);
            const auto found = std::find(cursor.names.begin(), cursor.names.end(), "trial");
            DNDS_check_throw_info(found != cursor.names.end() && LocalAdmissible(cursor.fields[size_t(found - cursor.names.begin())]),
                                  "exact internal checkpoint trial is missing or inadmissible");
            if (polynomial)
            {
                // Both stages share the FV plan and layout. The replacement
                // midpoint is still detached, so check its inputs against
                // the endpoint schema without taking any live write leases.
                const auto validate = [&](const auto &warm, const auto &finalized, const auto &history)
                {
                    _problem.finiteVolume.ValidateLocalReconstructionState(
                        *_state.reconstruction, *warm, *finalized,
                        history ? OptionalRef<const Runtime::Array<real>>(*history) : OptionalRef<const Runtime::Array<real>>{},
                        _execution.ComputeStream());
                };
                validate(result->endpointWarm, result->endpointFinal, result->endpointHistory);
                if (result->ditr)
                    validate(result->middleWarm, result->middleFinal, result->middleHistory);
            }
            auto validationTrial = EquationDofOperations::NewVector(_state.trial);
            auto validationStepper = _state.timeStepper->Fresh();
            validationStepper->RestoreActive(cursor, validationTrial);
            _execution.ComputeStream().Record().WaitHost(); }, "another rank rejected the exact checkpoint cursor");
        return result;
    }
}
