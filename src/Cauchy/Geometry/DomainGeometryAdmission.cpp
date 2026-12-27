#include "DomainGeometryAdmission.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <climits>
#include "PreparedDomainGeometry.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Geom/Cartesian/CartesianActiveComponents.hpp"

namespace DNDS::Cauchy
{
    bool AdmitDomainActivity(const MPIInfo &control, const std::vector<DomainActivityInput> &inputs)
    {
        // Slot count and ordered memberships come from the admitted placement.
        // A bit for "some active row" is sufficient. No global cell count is needed.
        enum Slot
        {
            Masked,
            Active,
            Independent,
            Checked,
            Unchecked,
            PrepareWall,
            SkipWall,
            Width
        };
        std::vector<int> flags;
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(inputs.size()<=size_t(INT_MAX/Width),"too many numerical domains");
            flags.resize(inputs.size()*Width);
            for(size_t k=0;k<inputs.size();++k)
                if (const auto source = inputs[k].source)
                {
                    source->Validate();
                    auto *slot=flags.data()+k*Width;
                    slot[inputs[k].collectiveChecks ? Checked : Unchecked]=1;
                    const bool prepare=inputs[k].rans && !source->IsCartesian() && !source->Activity();
                    slot[prepare ? PrepareWall : SkipWall]=1;
                    if(const auto &active=source->Activity())
                    {
                        slot[Masked]=1;
                        slot[Active]=active->NumActiveOwned()>0;
                        if(inputs[k].rans && !source->IsCartesian())
                            DNDS_check_throw_info(source->UnstructuredOwner()->HasNodeWallDist(),
                                                  "missing prepared fitted numerical distance after placement");
                    }
                    else slot[Independent]=1;
                } });
        if (!flags.empty())
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<int>{flags.data(), flags.size()}, control.comm);
        bool needsWalls = false;
        for (size_t k = 0; k < inputs.size(); ++k)
        {
            const auto *slot = flags.data() + k * Width;
            DNDS_check_throw_info(slot[Masked] + slot[Independent] == 1, "inconsistent domain activity across members");
            DNDS_check_throw_info(slot[Checked] + slot[Unchecked] == 1, "collective preflight policy differs between domain members");
            DNDS_check_throw_info(slot[PrepareWall] + slot[SkipWall] == 1, "inconsistent wall-distance preparation across members");
            DNDS_check_throw_info(!slot[Masked] || slot[Active], "overset domain has no active volume");
            needsWalls |= slot[PrepareWall] != 0;
        }
        return needsWalls;
    }

    void ValidateDomainGeometry(const FiniteVolume &finiteVolume, const EquationSystem &equation)
    {
        AdmitDomainActivity(MPIInfo(finiteVolume.Metrics().Communicator()), {{std::cref(finiteVolume.PreparedGeometry()), equation.HasRANS(),
                                                                              finiteVolume.Settings().implicit.collectiveChecks}});
        ValidateIndependentGeometry(finiteVolume, equation);
    }

    namespace
    {
        namespace CT = Geom::Cartesian;

        DNDS_LOCAL_OPERATOR std::optional<CT::ActiveComponentInput> ComponentInput(const IndependentGeometryInput &input)
        {
            const auto &geometry = input.volume.PreparedGeometry();
            if (geometry.Activity() || !geometry.IsCartesian())
                return {};
            std::optional<CT::ActiveComponentInput> request;
            geometry.VisitSource([&](const auto &source)
                                 {
                using Source = std::decay_t<decltype(source)>;
                if constexpr (!std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
                {
                    const auto &summary = source.solid.Summary();
                    const auto holes = size_t(CT::SolidCellKind::Hole);
                    DNDS_check_throw_info(summary.volumeUnits[holes] < summary.rootVolumeUnits,
                                          "Cartesian domain has no positive active volume");
                    if (!input.equation.IsACM())
                        return;
                    source.solid.ValidateFor(source.space);
                    DNDS_check_throw_info(source.solid.GetDevice() == Runtime::Device::Host(),
                                          "active-component setup requires host solid metadata");
                    auto &slot = request.emplace(CT::ActiveComponentInput{source.solid.Faces()});
                    slot.ownedAnchors.resize(size_t(source.space.Cells().NumOwned()), 0);
                    const auto read = slot.faces.AcquireRead();
                    const auto faces = read.HostView();
                    for (index cell = 0; cell < faces.ownedCells; ++cell)
                        for (const auto &face : faces.CellFaces(cell))
                            if (face.kind != Geom::TreeOverset::ActiveFaceKind::Neighbor &&
                                input.volume.IsPressureAnchorZone(face.zone))
                                slot.ownedAnchors[size_t(cell)] = 1;
                } });
            return request;
        }
    }

    void ValidateIndependentGeometries(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                       const std::vector<std::optional<IndependentGeometryInput>> &inputs)
    {
        DNDS_check_throw_info(control, "geometry admission needs a control communicator");
        const MPIInfo mpi(control->Communicator());
        std::vector<std::optional<CT::ActiveComponentInput>> requests;
        int needed = 0;
        MPI::LocalStage(mpi, [&]
                        {
            requests.reserve(inputs.size());
            for (const auto &input : inputs)
            {
                requests.push_back(input ? ComponentInput(*input) : std::nullopt);
                needed |= int(bool(requests.back()));
            } }, "geometry validation failed on another rank");
        if (!MPI::AllreduceValue<MPI::Reduction::Max>(needed, mpi.comm))
            return;
        const auto summaries = CT::FindActiveComponentsBatch(control, requests);
        MPI::LocalStage(mpi, [&]
                        {
            for (size_t i = 0; i < summaries.size(); ++i)
                if (const auto &components = summaries[i])
                {
                    DNDS_check_throw_info(components->components > 0 &&
                        (components->anchoredComponents == components->components ||
                         (components->components == 1 && components->anchoredComponents == 0)),
                        "Cartesian ACM domain has multiple pressure nullspaces; each disconnected component needs a pressure boundary");
                    DNDS_check_throw_info(inputs[i]->volume.HasPressureBoundary() == (components->anchoredComponents > 0),
                                          "Cartesian component pressure anchors disagree with boundary admission");
                } }, "component pressure admission failed on another rank");
    }

    void ValidateIndependentGeometry(const FiniteVolume &finiteVolume, const EquationSystem &equation)
    {
        ValidateIndependentGeometries(finiteVolume.Metrics().Communication(), {IndependentGeometryInput{finiteVolume, equation}});
    }
}
