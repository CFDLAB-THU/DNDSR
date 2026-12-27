#include "Cauchy/IO/StateArchive.hpp"
#include "DNDS/Core/Ranges.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"

namespace DNDS::Cauchy
{
    using Json = nlohmann::ordered_json;
    Json DescribeEquationStorage(const EquationDofs &state)
    {
        state.Validate();
        Json blocks = Json::array(), widths = Json::array();
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
            widths.push_back(state.PhysicalField(iField).Width());
        for (index iBlock = 0; iBlock < state.BlockNumber(); ++iBlock)
        {
            const auto location = state.LocateBlock(iBlock);
            blocks.push_back({{"name", state.Schema().blocks[iBlock].name}, {"field", location.physicalField}, {"first", location.firstComponent}, {"width", location.componentNumber}});
        }
        return {{"version", 1}, {"widths", widths}, {"blocks", blocks}};
    }
    void WriteEquationArrays(const EquationDofs &state, const Serializer::SerializerBaseSSP &serializer,
                             const std::string &prefix, const MPIInfo &mpi, Runtime::ExecutionContext execution)
    {
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
            WriteStateArray(state.PhysicalField(iField).Owned(), serializer, prefix + std::to_string(iField), mpi, execution);
    }
    void WriteStateArray(const Runtime::Array<real> &source, const Serializer::SerializerBaseSSP &serializer,
                         const std::string &name, const MPIInfo &mpi, Runtime::ExecutionContext execution)
    {
        std::optional<Runtime::Array<real>> host;
        MPI::LocalStage(mpi, [&]
                        {
            if (source.GetDevice() != Runtime::Device::Host())
            {
                DNDS_check_throw_info(execution.device == source.GetDevice(), "checkpoint copy context differs from resident state");
                host.emplace(source.To(Runtime::Device::Host(), execution));
                host->SetName("Cauchy/checkpoint/" + name, DNDS_ALLOCATION_SITE());
            } });
        Runtime::WriteArray(host ? *host : source, serializer, name, mpi);
    }
    StateArchive StateArchive::Read(const Serializer::SerializerBaseSSP &serializer,
                                    const std::string &prefix, Json descriptor, const MPIInfo &mpi,
                                    Serializer::ArrayGlobalOffset shard)
    {
        StateArchive result;
        result.storage = std::move(descriptor);
        MPI::LocalStage(mpi, [&]
                        { DNDS_check_throw_info(result.storage.is_object() && result.storage.value("version", 0) == 1 &&
                                                    result.storage.at("widths").is_array() && result.storage.at("blocks").is_array() &&
                                                    !result.storage.at("widths").empty() && result.storage.at("widths").size() <= result.storage.at("blocks").size(),
                                                "invalid checkpoint equation storage descriptor"); });
        for (index iField = 0; iField < index(result.storage.at("widths").size()); ++iField)
            result.fields.push_back(Runtime::ReadArray<real>(serializer, prefix + std::to_string(iField), mpi, shard));
        return result;
    }
    bool StateArchive::Compatible(const EquationDofs &destination) const
    {
        try
        {
            const auto expected = DescribeEquationStorage(destination);
            if (storage.value("version", 0) != 1 || storage.at("blocks").size() != expected.at("blocks").size() ||
                storage.at("widths").size() != fields.size() || fields.empty())
                return false;
            for (const auto &field : fields)
                if (field.Layout().IsVariable())
                    return false;
            std::vector<std::vector<std::pair<index, index>>> ranges(fields.size());
            for (index iBlock = 0; iBlock < destination.BlockNumber(); ++iBlock)
            {
                const auto &block = storage.at("blocks").at(iBlock);
                const auto field = block.at("field").get<index>(), first = block.at("first").get<index>(), width = block.at("width").get<index>();
                if (block.at("name") != expected.at("blocks").at(iBlock).at("name") ||
                    width != destination.LocateBlock(iBlock).componentNumber || field < 0 || field >= index(fields.size()) || first < 0 || width < 0)
                    return false;
                const auto capacity = fields[field].Layout().Width();
                if (first > capacity || width > capacity - first)
                    return false;
                ranges[field].push_back({first, first + width});
            }
            for (index iField = 0; iField < index(fields.size()); ++iField)
            {
                if (fields[iField].Layout().IsVariable() || fields[iField].RowCount() != fields[0].RowCount() ||
                    fields[iField].Layout().Width() != storage.at("widths").at(iField).get<index>())
                    return false;
                if (!DNDS::ValidateContiguousRanges(ranges[iField], fields[iField].Layout().Width(), false))
                    return false;
            }
            return true;
        }
        catch (const Json::exception &)
        {
            // Keep malformed JSON distinct from an incompatible optional
            // guess in production. The checkpoint controller reports it.
            if (MPI::SolverFailureScopeActive())
                throw;
            return false;
        }
    }
    StateArchive::Ingress::Ingress(const StateArchive &source, EquationDofs &destination, const Runtime::RowTransferPlan &route,
                                   Runtime::ExecutionContext execution)
        : _source(source), _destination(destination), _execution(execution)
    {
        DNDS_check_throw_info(source.Compatible(destination) && source.fields[0].RowCount() == route.SourceRows() &&
                                  index(destination.Space().OwnedRows()) == route.DestinationRows(),
                              "checkpoint equation fields or row mapping differ");
        if (destination.Device() != Runtime::Device::Host())
        {
            DNDS_check_throw_info(execution.device == destination.Device(), "checkpoint upload context differs from destination");
            _host.emplace(EquationDofOperations::NewVectorOn(destination, Runtime::Device::Host()));
            _host->Fields().SetName("Cauchy/checkpoint/ingress", DNDS_ALLOCATION_SITE());
        }
        auto &target = _host ? *_host : destination;
        _direct = source.storage == DescribeEquationStorage(target);
        for (index i = 0; i < index(source.fields.size()); ++i)
            if (_direct)
                _targets.push_back(target.PhysicalField(i).Owned());
            else
                _targets.emplace_back(Runtime::RowLayout::Dense(route.DestinationRows(), source.fields[i].Layout().Width()));
    }

    void StateArchive::Ingress::Finish()
    {
        auto &target = _host ? *_host : _destination;
        if (!_direct)
        {
            auto write = target.WriteOwned();
            for (index iBlock = 0; iBlock < target.BlockNumber(); ++iBlock)
            {
                const auto &block = _source.storage.at("blocks").at(iBlock);
                const auto read = _targets[block.at("field").get<index>()].Read();
                const auto input = read.View<Runtime::UniformTableRows>();
                const auto output = write.Block(iBlock);
                const index first = block.at("first").get<index>();
                for (index iCell = 0; iCell < index(target.Space().OwnedRows()); ++iCell)
                    for (index j = 0; j < output.ComponentNumber(); ++j)
                        output(iCell, j) = input(iCell, first + j);
            }
        }
        if (_host)
            for (index iField = 0; iField < _destination.PhysicalFieldNumber(); ++iField)
                _destination.PhysicalField(iField).Owned().CopyFrom(_host->PhysicalField(iField).Owned(), _execution).Wait();
    }

    void StateArchive::Restore(EquationDofs &destination, const Runtime::RowTransferPlan &route,
                               const std::shared_ptr<Runtime::CommunicationContext> &context, Runtime::ExecutionContext execution) const
    {
        const MPIInfo mpi(route.Communicator());
        std::optional<Ingress> ingress;
        MPI::LocalStage(mpi, [&]
                        { ingress.emplace(*this, destination, route, execution); });
        for (size_t i = 0; i < fields.size(); ++i)
        {
            const auto &target = ingress->Target(i);
            Runtime::PayloadPlan(route, fields[i].Layout(), target.Layout(), Runtime::ElementSchema::Arithmetic<real>())
                .Bind(fields[i], target, Runtime::TransferTransport::Direct, {Runtime::TransferMode::Transient, context, 0})
                .Begin()
                .Wait();
        }
        MPI::LocalStage(mpi, [&]
                        { ingress->Finish(); });
    }
}
