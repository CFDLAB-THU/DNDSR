#pragma once

#include "Geom/Cartesian/CartesianSolid.hpp"

namespace SolidPlacementTest
{
    namespace G = DNDS::Geom;
    namespace C = G::Cartesian;
    namespace D = G::DyadicTree;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;
    enum class Case
    {
        Fluid,
        Hole,
        Band,
        Mixed
    };

    template <int dim>
    C::CartesianCellSpace<dim> Space(DNDS::MPIInfo mpi, Case kind, D::SfcOrdering ordering)
    {
        auto context = R::CommunicationContext::Duplicate(mpi.comm);
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 5, kind == Case::Mixed ? 3 : 0, ordering);
        std::array<int32_t, 2 * dim> zones;
        zones.fill(9);
        return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(std::move(tree), {}, nullptr, zones));
    }

    template <int dim>
    std::vector<C::SolidBodyCertificate> Bodies(Case kind, std::shared_ptr<bool> ready = {})
    {
        if (kind == Case::Fluid)
            return {};
        G::tPoint center = G::tPoint::Zero(), upper = G::tPoint::Zero();
        for (int axis = 0; axis < dim; ++axis)
        {
            center[axis] = .5;
            upper[axis] = 1;
        }
        auto body = C::SolidBodyCertificate::Analytic(17, 5, G::AnalyticRegion::Sphere(dim, center, .25));
        if (kind != Case::Mixed)
        {
            body.support = {G::tPoint::Zero(), upper};
            body.definition = kind == Case::Hole ? "whole-root-cube" : "unresolved-whole-root";
            body.classify = [kind](const auto &)
            { return kind == Case::Hole ? G::RegionBoxRelation::Inside : G::RegionBoxRelation::Uncertain; };
        }
        if (ready)
            body.validate = [ready]
            { DNDS_check_throw_info(*ready, "solid source epoch is stale"); };
        return {body};
    }

    template <int dim>
    C::CartesianSolidMask<dim> Mask(const C::CartesianCellSpace<dim> &space, Case kind)
    {
        C::SolidGuardSettings settings;
        settings.generation = 73;
        return C::CartesianSolidMask<dim>::Prepare(space, Bodies<dim>(kind), settings);
    }

    struct CellProbe
    {
        I body = -1, incidences = 0;
        int32_t zone = 0;
        uint8_t kind = 0, active = 0, faceActive = 0, ownedActive = 0;
        DNDS::real chi = 0;
    };
    DNDS_DEVICE_CALLABLE inline CellProbe Probe(C::CartesianSolidMaskView view, I cell)
    {
        CellProbe result;
        const auto record = view.Record(cell);
        result.body = record.body;
        result.zone = record.zone;
        result.kind = uint8_t(record.kind);
        result.active = view.IsActive(cell);
        result.faceActive = view.faces.IsActive(cell);
        result.chi = view.Chi(cell);
        if (cell < view.faces.ownedCells)
        {
            result.ownedActive = view.activity.IsActive(cell);
            result.incidences = view.faces.CellFaces(cell).size();
        }
        return result;
    }
}
