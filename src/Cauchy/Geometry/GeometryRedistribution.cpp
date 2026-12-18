#include "Cauchy/Geometry/GeometryRedistribution.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    struct PreparedGeometryRedistribution::Data
    {
        std::unique_ptr<Geom::MeshTransitionHandle> unstructuredHandle;
        std::unique_ptr<Geom::PreparedMeshTransition> unstructured;
        std::unique_ptr<CFV::DerivedDataTransfer> transfer;
        bool published = false;
    };
    PreparedGeometryRedistribution::PreparedGeometryRedistribution(std::unique_ptr<Data> data) : _data(std::move(data)) {}
    PreparedGeometryRedistribution::~PreparedGeometryRedistribution() = default;

    std::unique_ptr<PreparedGeometryRedistribution> PreparedGeometryRedistribution::Prepare(
        const PreparedDomainGeometry &source, const DomainRedistributionInput &input,
        int ghostLayers, std::shared_ptr<R::CommunicationContext> context)
    {
        DNDS_check_throw_info(context, "geometry redistribution needs an admitted communicator");
        context->LocalStage([&]
                            {
            source.Validate();
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(MPI_Comm_compare(context->Communicator(), source.Communicator(), &relation) == MPI_SUCCESS &&
                (relation == MPI_IDENT || relation == MPI_CONGRUENT) && ghostLayers > 0,
                "geometry redistribution communicator or ghost layers differ");
            DNDS_check_throw_info(source.IsCartesian() == std::holds_alternative<CartesianSfcRedistribution>(input),
                "geometry redistribution request kind differs from source"); });
        const index mode = source.IsCartesian() ? index(std::get<CartesianSfcRedistribution>(input).mode) + 1 : 0;
        index agreement[]{mode, -mode, ghostLayers, -index(ghostLayers)};
        MPI_Allreduce(MPI_IN_PLACE, agreement, 4, DNDS_MPI_INDEX, MPI_MAX, context->Communicator());
        context->LocalStage([&]
                            { DNDS_check_throw_info(agreement[0] == -agreement[1] && agreement[2] == -agreement[3],
                                                    "geometry redistribution mode or ghost layers differ between ranks"); });
        auto result = std::make_unique<Data>();
        if (!source.IsCartesian())
        {
            result->unstructuredHandle = std::make_unique<Geom::MeshTransitionHandle>(source.UnstructuredOwner());
            result->unstructured = std::make_unique<Geom::PreparedMeshTransition>(Geom::PreparedMeshTransition::Prepare(
                *result->unstructuredHandle, std::get<Geom::ReorderInput>(input), std::vector<Geom::CompanionEntry>{},
                std::function<void(const char *)>{}, ghostLayers));
            result->transfer = std::make_unique<CFV::DerivedDataTransfer>(*result->unstructured);
        }
        else
            source.VisitSource([&](const auto &geometry)
                               {
                if constexpr (!std::is_same_v<std::decay_t<decltype(geometry)>, ssp<Geom::UnstructuredMesh>>)
                {
                    const auto &request = std::get<CartesianSfcRedistribution>(input);
                    const auto &tree = geometry.space.Mesh().Topology();
                    const auto treeContext = tree.Context();
                    treeContext->LocalStage([&]
                    {
                        DNDS_check_throw_info(ghostLayers == 1, "Cartesian redistribution uses its numerical query closure; explicit ghost layers must be one");
                        DNDS_check_throw_info((request.mode == CartesianSfcRedistribution::Mode::Cuts && request.ownedWeights.empty()) ||
                            (request.mode == CartesianSfcRedistribution::Mode::Weighted && request.cuts.empty()),
                            "choose only explicit SFC cuts or owned positive weights");
                    });
                    const auto cuts = request.mode == CartesianSfcRedistribution::Mode::Weighted
                        ? tree.WeightedCuts(request.ownedWeights, request.cutRule) : request.cuts;
                    std::optional<R::RowTransferPlan> route;
                    auto destinationTree = tree.Repartition(cuts, &route);
                    auto destination = geometry.space;
                    if (route)
                        destination = std::decay_t<decltype(destination)>::Build(geometry.space.Mesh().Rebuilt(std::move(destinationTree)));
                    else
                    {
                        const MPIInfo mpi(treeContext->Communicator());
                        std::vector<std::vector<index>> send(size_t(mpi.size)), receive(size_t(mpi.size));
                        treeContext->LocalStage([&]
                        {
                            send[size_t(mpi.rank)].resize(size_t(tree.OwnedCount()));
                            std::iota(send[size_t(mpi.rank)].begin(), send[size_t(mpi.rank)].end(), index(0));
                            receive[size_t(mpi.rank)] = send[size_t(mpi.rank)];
                        });
                        route.emplace(R::RowTransferPlan::Known(treeContext, tree.OwnedCount(), tree.OwnedCount(), std::move(send), std::move(receive)));
                    }
                    result->transfer = std::make_unique<CFV::DerivedDataTransfer>(geometry.space, geometry.solid, destination, std::move(*route));
                } });
        return std::unique_ptr<PreparedGeometryRedistribution>(new PreparedGeometryRedistribution(std::move(result)));
    }

    CFV::DerivedDataTransfer &PreparedGeometryRedistribution::Transfer() const
    {
        DNDS_check_throw_info(_data && _data->transfer && !_data->published, "geometry redistribution was published or moved");
        return *_data->transfer;
    }
    void PreparedGeometryRedistribution::Publish()
    {
        DNDS_check_throw_info(_data && _data->transfer && !_data->published, "geometry redistribution was published or moved");
        if (_data->unstructured)
            _data->unstructured->Publish();
        // Cartesian owners are immutable. The same controller's candidate
        // Domain swap is their publication; no source facade is mutated here.
        _data->published = true;
    }
}
