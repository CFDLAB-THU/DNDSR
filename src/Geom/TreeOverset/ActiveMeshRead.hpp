#pragma once

#include "ActiveAssembly.hpp"
#include "Geom/Access/MeshFacade.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// CPU geometry for a single domain of an admitted interval. Material
    /// incidence is retained separately from the active operator incidence.
    /// Sampling/search continues to use the exact FaceSamplingLayout path.
    struct ActiveMeshView
    {
        MeshFacadeView material;
        ActiveCellFacesView active;
        tGPoint rotation;
        tPoint translation;
        bool background;

        MeshPointMap ToWorld(MeshPointMap map) const
        {
            if (!background)
            {
                map.point = rotation * map.point + translation;
                map.normal = rotation * map.normal;
                map.derivative = rotation * map.derivative;
            }
            return map;
        }
        MeshPointMap CellMap(index cell, const tPoint &reference) const
        {
            DNDS_check_throw_info(cell >= 0 && cell < material.NumLocal() && active.IsActive(cell), "inactive overset cell");
            return ToWorld(material.CellMap(cell, reference));
        }
        /// The normal is outward from the active cell, including parent one.
        MeshPointMap FaceMap(index cell, rowsize slot, const tPoint &reference) const
        {
            DNDS_check_throw_info(cell >= 0 && cell < material.NumOwned() && active.IsActive(cell), "inactive or non-owned overset face");
            const auto faces = active.CellFaces(cell);
            DNDS_check_throw_info(slot >= 0 && size_t(slot) < faces.size(), "invalid active incidence");
            return ToWorld(material.IncidenceMap(cell, faces[slot].slot, reference));
        }
    };

    template <int dim>
    class ActiveMeshRead
    {
        ActiveAssembly<dim> _assembly;
        size_t _domain;
        real _lambda;
        uint64_t _layout;
        MeshFacade::Read _mesh;
        ActiveCellFaces::Read _active;
        tGPoint _rotation = tGPoint::Identity();
        tPoint _translation = tPoint::Zero();

        static MeshFacade Source(const ActiveAssembly<dim> &assembly, size_t domain)
        {
            assembly.Validate();
            const auto &epoch = assembly.AssemblyEpoch();
            if (domain == epoch.Foreground().size())
                return MeshFacade(epoch.BackgroundCells());
            DNDS_check_throw_info(domain < assembly.Foreground().size() && assembly.Foreground()[domain], "absent foreground domain");
            return MeshFacade(epoch.Foreground()[domain].mesh);
        }

    public:
        ActiveMeshRead(ActiveAssembly<dim> assembly, size_t domain, real lambda, uint64_t layout)
            : _assembly(std::move(assembly)), _domain(domain), _lambda(lambda), _layout(layout),
              _mesh(Source(_assembly, domain).AcquireRead()),
              _active((domain == _assembly.Foreground().size() ? _assembly.Background() : *_assembly.Foreground()[domain]).AcquireRead())
        {
            DNDS_check_throw_info(lambda >= 0 && lambda <= 1, "time outside active interval");
            if (domain < _assembly.Foreground().size())
            {
                const auto pose = _assembly.AssemblyEpoch().Motion().Poses(lambda)[domain];
                _rotation = pose.Rotation();
                _translation = pose.Apply(ElementsGeometry::GeometryPoint::FromCoordinates(tPoint::Zero())).Approximate().value;
            }
        }
        ActiveMeshView HostView() const
        {
            return {_mesh.HostView(), _active.HostView(), _rotation, _translation, _domain == _assembly.Foreground().size()};
        }
        const MeshFacade::Read &Material() const { return _mesh; }
        void ValidateFor(const ActiveAssembly<dim> &assembly, size_t domain, real lambda, uint64_t layout) const
        {
            assembly.Validate();
            DNDS_check_throw_info(assembly.Publication() == _assembly.Publication() && domain == _domain &&
                                      lambda == _lambda && layout == _layout,
                                  "active read belongs to another domain, time or layout");
        }
    };
}
