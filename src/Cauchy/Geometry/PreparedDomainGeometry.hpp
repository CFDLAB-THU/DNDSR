#pragma once

#include "Geom/Geometry/WallDistanceSampling.hpp"

#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "Geom/Cartesian/SourceMotion.hpp"
#include <optional>
#include <variant>

namespace DNDS::Geom
{
    class PreparedBoundaryQueries;
}

namespace DNDS::Cauchy
{
    struct ImmersedWall;

    template <int dim>
    struct CartesianDomainSource
    {
        Geom::Cartesian::CartesianCellSpace<dim> space;
        Geom::Cartesian::CartesianSolidMask<dim> solid;
        std::shared_ptr<const Geom::Cartesian::CartesianCellNumbering> numbering{};
    };

    /// Prepared host geometry retained independently of numerical placement.
    /// Optional active faces project the settled overset epoch. Cartesian input
    /// always supplies a matching solid publication, including all-fluid trees.
    /// Construction and validation are local; the caller coordinates setup.
    /// Copies retain the same source, not a second topology/metric cache.
    class PreparedDomainGeometry
    {
        using Source = std::variant<ssp<Geom::UnstructuredMesh>, CartesianDomainSource<2>, CartesianDomainSource<3>>;
        Source _source;
        std::optional<Runtime::VersionStamp> _unstructuredStamp;
        std::shared_ptr<const void> _publication;
        std::shared_ptr<const Geom::TreeOverset::ActiveCellFaces> _active;
        std::optional<Runtime::Array<uint32_t>> _backgroundAge;
        std::shared_ptr<const Geom::Cartesian::PreparedMeshSizing> _passive;
        std::shared_ptr<const ImmersedWall> _immersed;
        std::shared_ptr<const Geom::PreparedBoundaryQueries> _importedWall;
        std::shared_ptr<const Geom::WallDistanceSampling> _wallSampling;
        int _interfaceZone = 0;
        MPI_Comm _communicator = MPI_COMM_NULL;

    public:
        explicit PreparedDomainGeometry(ssp<Geom::UnstructuredMesh> mesh);
        template <int dim>
        PreparedDomainGeometry(Geom::Cartesian::CartesianCellSpace<dim> space,
                               Geom::Cartesian::CartesianSolidMask<dim> solid,
                               std::shared_ptr<const ImmersedWall> immersed = {},
                               std::shared_ptr<const Geom::WallDistanceSampling> wallSampling = {},
                               std::shared_ptr<const Geom::PreparedBoundaryQueries> importedWall = {},
                               std::shared_ptr<const Geom::Cartesian::PreparedMeshSizing> passive = {})
            : _source(CartesianDomainSource<dim>{space, std::move(solid)}), _publication(space.Mesh().Publication()),
              _passive(std::move(passive)), _immersed(std::move(immersed)), _importedWall(std::move(importedWall)),
              _wallSampling(std::move(wallSampling)), _communicator(space.Mesh().Topology().Context()->Communicator())
        {
            Validate();
        }
        /// False on a moved owner or stale source. Performs no MPI, device
        /// transfers, searches or synchronization. Source validation callbacks
        /// obey the corresponding Geom pure-local readiness contract.
        bool IsCurrent() const;
        /// Explicit collective on the domain communicator. Pure geometry
        /// operations and constructors never create a numerical halo.
        PreparedDomainGeometry PrepareNumericalSpace() const;
        PreparedDomainGeometry WithCartesianNumbering(const Geom::Cartesian::CartesianCellNumbering &numbering) const;
        const Geom::Cartesian::CartesianCellNumbering &CartesianNumbering() const;
        PreparedDomainGeometry WithActivity(Geom::TreeOverset::ActiveCellFaces active, int interfaceZone,
                                            std::optional<Runtime::Array<uint32_t>> age = {}) const;
        const auto &BackgroundAge() const { return _backgroundAge; }
        const auto &PassiveSizing() const { return _passive; }
        const auto &Immersed() const { return _immersed; }
        const auto &ImportedWall() const { return _importedWall; }
        const auto &ExternalWallSampling() const { return _wallSampling; }
        const auto &Activity() const { return _active; }
        int InterfaceZone() const { return _interfaceZone; }
        /// Exact physical-domain identity, independent of numerical degree,
        /// DOF schema and placement. Stale or moved sources never compare equal.
        /// Cartesian identity includes the solid-mask publication, even when
        /// two masks happen to contain identical activity flags. Purely local.
        bool SameDomain(const PreparedDomainGeometry &other) const;
        void Validate() const;
        int Dimension() const;
        /// Retained setup communicator, independent of source freshness. A
        /// caller must enter its collective admission before Validate(), so a
        /// stale source on one rank cannot strand peers in their next MPI call.
        MPI_Comm Communicator() const;
        bool IsCartesian() const { return !std::holds_alternative<ssp<Geom::UnstructuredMesh>>(_source); }
        Geom::MeshFacade MeshFacade() const;
        /// Legacy access is deliberately checked; no synthetic unstructured
        /// mesh is manufactured for a Cartesian source.
        const ssp<Geom::UnstructuredMesh> &UnstructuredOwner() const;
        template <class F>
        decltype(auto) VisitSource(F &&fn) const
        {
            Validate();
            return std::visit(std::forward<F>(fn), _source);
        }
    };

    /// Matching setup collective for converting an already returned legacy
    /// source. The admitted communicator belongs to the caller's domain; it
    /// must be available even if one rank has a null or invalid mesh. Only
    /// local validation/construction occurs inside the coordinated stage.
    /// A mesh factory that performs communication must run before this call
    /// and coordinate its own failures. MPI_COMM_NULL is never substituted.
    PreparedDomainGeometry PrepareUnstructuredDomainGeometry(
        ssp<Geom::UnstructuredMesh> mesh, MPI_Comm admittedComm, bool collectiveChecks);
}
