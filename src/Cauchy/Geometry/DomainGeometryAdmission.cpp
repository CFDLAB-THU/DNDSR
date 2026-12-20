#include "DomainGeometryAdmission.hpp"
#include "PreparedDomainGeometry.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Geom/Cartesian/CartesianActiveComponents.hpp"

namespace DNDS::Cauchy
{
    void ValidateDomainGeometry(const FiniteVolume &finiteVolume, const EquationSystem &equation)
    {
        if (const auto &activity = finiteVolume.PreparedGeometry().Activity())
        {
            const auto count = MPI::AllreduceValue<MPI::Reduction::Sum>(activity->NumActiveOwned(), finiteVolume.Metrics().Communicator());
            DNDS_check_throw_info(count > 0, "overset domain has no active volume");
            return; // Pressure components use all domain and donor edges together.
        }
        finiteVolume.PreparedGeometry().VisitSource([&](const auto &source)
                                                    {
            using Source = std::decay_t<decltype(source)>;
            if constexpr (!std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
            {
                const auto context = source.space.Mesh().Topology().Context();
                std::vector<uint8_t> anchors;
                context->LocalStage([&]
                {
                    const auto &summary = source.solid.Summary();
                    const auto holes = size_t(Geom::Cartesian::SolidCellKind::Hole);
                    DNDS_check_throw_info(summary.volumeUnits[holes] < summary.rootVolumeUnits,
                                          "Cartesian domain has no positive active volume");
                    if (!equation.IsACM())
                        return;
                    anchors.resize(size_t(source.space.Cells().NumOwned()), 0);
                    const auto read = source.solid.Faces().AcquireRead();
                    const auto faces = read.HostView();
                    for (index cell = 0; cell < faces.ownedCells; ++cell)
                        for (const auto &face : faces.CellFaces(cell))
                            if (face.kind != Geom::TreeOverset::ActiveFaceKind::Neighbor &&
                                finiteVolume.IsPressureAnchorZone(face.zone))
                                anchors[size_t(cell)] = 1;
                });
                if (!equation.IsACM())
                    return;
                const auto components = Geom::Cartesian::FindActiveComponents(source.space, source.solid, anchors);
                context->LocalStage([&]
                {
                    DNDS_check_throw_info(components.components > 0 &&
                        (components.anchoredComponents == components.components ||
                         (components.components == 1 && components.anchoredComponents == 0)),
                        "Cartesian ACM domain has multiple pressure nullspaces; each disconnected component needs a pressure boundary");
                    DNDS_check_throw_info(finiteVolume.HasPressureBoundary() == (components.anchoredComponents > 0),
                                          "Cartesian component pressure anchors disagree with boundary admission");
                });
            } });
    }
}
