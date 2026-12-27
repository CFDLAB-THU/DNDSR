#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "DNDS/Runtime/Communication/CollectiveValidation.hpp"
#include "Geom/Setup/RecordBatch.hpp"

namespace DNDS::Cauchy
{
    PreparedDomainGeometry::PreparedDomainGeometry(ssp<Geom::UnstructuredMesh> mesh)
        : _source(mesh), _publication(mesh), _communicator(mesh ? mesh->getMPI().comm : MPI_COMM_NULL)
    {
        DNDS_check_throw_info(mesh, "prepared domain geometry requires an unstructured owner");
        _unstructuredStamp = mesh->versions.Stamp(Runtime::Change::Topology | Runtime::Change::Geometry |
                                                  Runtime::Change::Distribution | Runtime::Change::Layout);
        Validate();
    }

    PreparedDomainGeometry PreparedDomainGeometry::PrepareNumericalSpace() const
    {
        return VisitSource([&](const auto &source) -> PreparedDomainGeometry
                           {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                return *this;
            else
            {
                const auto &context = source.space.Mesh().Topology().Context();
                Geom::Setup::AgreeControl(context, std::array<uint64_t, 2>{bool(source.numbering), bool(_active)});
                if (source.numbering) return *this;
                const auto numbering = Geom::Cartesian::CartesianCellNumbering::Build(_active ? *_active : source.solid.Faces());
                return WithCartesianNumbering(numbering);
            } });
    }

    PreparedDomainGeometry PreparedDomainGeometry::WithCartesianNumbering(const Geom::Cartesian::CartesianCellNumbering &numbering) const
    {
        Validate();
        DNDS_check_throw_info(IsCartesian(), "Cartesian support requires a tree domain");
        auto result = *this;
        std::visit([&](auto &source)
                   {
            if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
            {
                DNDS_check_throw_info(numbering.Leaves().SameOrder(source.space.Cells()), "Cartesian support belongs to a different leaf order");
                source.numbering = std::make_shared<const Geom::Cartesian::CartesianCellNumbering>(numbering);
            } }, result._source);
        return result;
    }

    const Geom::Cartesian::CartesianCellNumbering &PreparedDomainGeometry::CartesianNumbering() const
    {
        const auto *ptr = std::visit([](const auto &source) -> const Geom::Cartesian::CartesianCellNumbering *
                                     {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                return nullptr;
            else return source.numbering.get(); }, _source);
        DNDS_check_throw_info(ptr, "Cartesian numerical support has not been prepared");
        return *ptr;
    }

    PreparedDomainGeometry PreparedDomainGeometry::WithActivity(Geom::TreeOverset::ActiveCellFaces active, int interfaceZone,
                                                                std::optional<Runtime::Array<uint32_t>> age) const
    {
        Validate();
        active.Validate();
        const bool compatible = VisitSource([&](const auto &source)
                                            {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                return source->Entities(Geom::EntityKind::Cell).SameOrder(active.Cells());
            else
                return source.space.Cells().SameOrder(active.Cells()); });
        DNDS_check_throw_info(compatible && interfaceZone > 0 && active.GetDevice() == Runtime::Device::Host(),
                              "overset activity requires matching host cell order and an interface label");
        auto result = *this;
        DNDS_check_throw_info(!age || (IsCartesian() && age->RowCount() == active.Cells().NumOwned() &&
                                       age->Layout().Width() == 1),
                              "invalid overset lifetime table");
        result._backgroundAge = std::move(age);
        std::visit([](auto &source)
                   {
            if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                source.numbering.reset(); }, result._source);
        result._active = std::make_shared<const Geom::TreeOverset::ActiveCellFaces>(std::move(active));
        result._interfaceZone = interfaceZone;
        return result;
    }

    bool PreparedDomainGeometry::IsCurrent() const
    {
        if (!_publication)
            return false;
        try
        {
            if (_active)
                _active->Validate();
            return std::visit([&](const auto &source)
                              {
                using T = std::decay_t<decltype(source)>;
                if constexpr (std::is_same_v<T, ssp<Geom::UnstructuredMesh>>)
                    return bool(source) && _unstructuredStamp && _unstructuredStamp->Valid();
                else
                {
                    source.space.ValidateFor(source.space.Mesh());
                    source.solid.ValidateFor(source.space);
                    return source.space.Mesh().Publication() == _publication;
                } }, _source);
        }
        catch (...)
        {
            return false;
        }
    }

    bool PreparedDomainGeometry::SameDomain(const PreparedDomainGeometry &other) const
    {
        if (!IsCurrent() || !other.IsCurrent() || _active != other._active || _wallSampling != other._wallSampling || _source.index() != other._source.index())
            return false;
        return std::visit([&](const auto &source)
                          {
            using T = std::decay_t<decltype(source)>;
            const auto &target = std::get<T>(other._source);
            if constexpr (std::is_same_v<T, ssp<Geom::UnstructuredMesh>>)
                return source == target;
            else
                return source.space.Mesh().Publication() == target.space.Mesh().Publication() &&
                       source.solid.Publication() == target.solid.Publication(); }, _source);
    }

    void PreparedDomainGeometry::Validate() const
    {
        DNDS_check_throw_info(IsCurrent(), "prepared domain geometry is moved or stale");
        std::visit([](const auto &source)
                   {
            using T = std::decay_t<decltype(source)>;
            if constexpr (std::is_same_v<T, ssp<Geom::UnstructuredMesh>>)
            {
                DNDS_check_throw_info(source->getDim() == 2 || source->getDim() == 3,
                                      "prepared domain geometry requires dimension 2 or 3");
                source->Entities(Geom::EntityKind::Cell).Validate();
            }
            else
                DNDS_check_throw_info(source.space.Mesh().GetDevice() == Runtime::Device::Host() &&
                                          source.solid.GetDevice() == Runtime::Device::Host(),
                                      "prepared Cartesian domain source must retain host geometry and solid mask"); }, _source);
    }

    int PreparedDomainGeometry::Dimension() const
    {
        return VisitSource([](const auto &source)
                           {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                return source->getDim();
            else if constexpr (std::is_same_v<std::decay_t<decltype(source)>, CartesianDomainSource<2>>)
                return 2;
            else return 3; });
    }

    MPI_Comm PreparedDomainGeometry::Communicator() const
    {
        return _communicator;
    }

    Geom::MeshFacade PreparedDomainGeometry::MeshFacade() const
    {
        return VisitSource([](const auto &source)
                           {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                return Geom::MeshFacade(source);
            else return Geom::MeshFacade(source.space); });
    }

    const ssp<Geom::UnstructuredMesh> &PreparedDomainGeometry::UnstructuredOwner() const
    {
        Validate();
        DNDS_check_throw_info(!IsCartesian(), "unstructured owner requested from Cartesian domain geometry");
        return std::get<ssp<Geom::UnstructuredMesh>>(_source);
    }

    PreparedDomainGeometry PrepareUnstructuredDomainGeometry(
        ssp<Geom::UnstructuredMesh> mesh, MPI_Comm admittedComm, bool collectiveChecks)
    {
        DNDS_check_throw_info(admittedComm != MPI_COMM_NULL, "unstructured domain conversion requires an admitted communicator");
        Runtime::CommunicationDetail::AgreePolicy(admittedComm, collectiveChecks);
        std::optional<PreparedDomainGeometry> geometry;
        Runtime::CommunicationDetail::LocalStage(admittedComm, collectiveChecks, [&]
                                                 {
            DNDS_check_throw_info(mesh, "prepared domain geometry requires an unstructured owner");
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(mesh->getMPI().comm != MPI_COMM_NULL &&
                MPI_Comm_compare(admittedComm, mesh->getMPI().comm, &relation) == MPI_SUCCESS &&
                (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                "unstructured source communicator differs from the admitted domain");
            geometry.emplace(std::move(mesh)); }, "invalid unstructured domain geometry on another rank");
        return std::move(*geometry);
    }
}
