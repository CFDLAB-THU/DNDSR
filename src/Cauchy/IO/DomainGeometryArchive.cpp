#include "DomainGeometryArchive.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/IO/NativeMeshArchive.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Cauchy
{
    struct DomainGeometryArchive::Data
    {
        using Source = std::variant<Geom::NativeOwnedMeshData,
                                    Geom::Cartesian::CartesianSolidSnapshot<2>, Geom::Cartesian::CartesianSolidSnapshot<3>>;
        Source source;
        template <class T>
        explicit Data(T value) : source(std::move(value)) {}
    };

    DomainGeometryArchive DomainGeometryArchive::Capture(const PreparedDomainGeometry &geometry, Geom::DyadicTree::BalanceMode balance)
    {
        return geometry.VisitSource([&](const auto &source) -> DomainGeometryArchive
                                    {
            using Source = std::decay_t<decltype(source)>;
            if constexpr (std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
                return DomainGeometryArchive(std::make_shared<Data>(
                    Geom::NativeMeshAssembler::CaptureOwned(*source->CurrentNativeState(), MPIInfo(geometry.Communicator()))));
            else
            {
                constexpr int dim = std::is_same_v<Source, CartesianDomainSource<2>> ? 2 : 3;
                return DomainGeometryArchive(std::make_shared<Data>(
                    Geom::Cartesian::CartesianSolidSnapshot<dim>::Capture(source.space, source.solid, balance)));
            } });
    }

    DomainGeometryArchive DomainGeometryArchive::CaptureLocal(const PreparedDomainGeometry &geometry, std::string &inventory)
    {
        return geometry.VisitSource([&](const auto &source) -> DomainGeometryArchive
                                    {
            using Source = std::decay_t<decltype(source)>;
            if constexpr (std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
                return CaptureMaterialLocal(geometry, inventory);
            else
            {
                constexpr int dim = std::is_same_v<Source, CartesianDomainSource<2>> ? 2 : 3;
                return DomainGeometryArchive(std::make_shared<Data>(
                    Geom::Cartesian::CartesianSolidSnapshot<dim>::CaptureFaceLocal(source.space, source.solid, inventory)));
            } });
    }

    DomainGeometryArchive DomainGeometryArchive::CaptureMaterialLocal(
        const PreparedDomainGeometry &geometry, std::string &inventory)
    {
        const auto &mesh = geometry.UnstructuredOwner();
        return DomainGeometryArchive(std::make_shared<Data>(
            Geom::NativeMeshAssembler::CaptureLocal(*mesh->CurrentNativeState(), MPIInfo(geometry.Communicator()), inventory)));
    }

    void DomainGeometryArchive::Write(const std::shared_ptr<Runtime::CommunicationContext> &io,
                                      const Serializer::SerializerBaseSSP &serializer) const
    {
        DNDS_check_throw_info(_data && io, "empty geometry archive or I/O context");
        std::visit([&](const auto &source)
                   {
            using Source = std::decay_t<decltype(source)>;
            if constexpr (std::is_same_v<Source, Geom::NativeOwnedMeshData>)
                Geom::WriteNativeMeshArchive(source, MPIInfo(io->Communicator()), serializer, "native_mesh");
            else
            {
                source.WriteTreeArchive(io, serializer, "cartesian_tree");
                source.WriteArchive(io, serializer, "cartesian_solid");
            } }, _data->source);
    }

    namespace
    {
        template <int dim>
        PreparedDomainGeometry ReadTree(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                        const Serializer::SerializerBaseSSP &serializer, Serializer::ArrayGlobalOffset partition)
        {
            auto [space, solid] = Geom::Cartesian::CartesianSolidSnapshot<dim>::ReadMesh(context, serializer, partition);
            return PreparedDomainGeometry(std::move(space), std::move(solid));
        }
    }

    PreparedDomainGeometry DomainGeometryArchive::ReadCartesian(
        int dimension, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const Serializer::SerializerBaseSSP &serializer, Serializer::ArrayGlobalOffset partition)
    {
        DNDS_check_throw_info(context, "geometry archive requires a communication context");
        context->LocalStage([&]
                            { DNDS_check_throw_info(dimension == 2 || dimension == 3, "invalid Cartesian archive dimension"); });
        return dimension == 2 ? ReadTree<2>(context, serializer, partition) : ReadTree<3>(context, serializer, partition);
    }
}
