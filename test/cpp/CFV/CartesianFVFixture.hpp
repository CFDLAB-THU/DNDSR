#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "Geom/Access/MeshFacade.hpp"

namespace CartesianFVTest
{
    namespace C = DNDS::Geom::Cartesian;
    namespace D = DNDS::Geom::DyadicTree;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;

    template <int dim>
    C::CartesianCellSpace<dim> Space(D::SfcOrdering ordering, bool adaptive, bool rotated = true,
                                     unsigned uniformLevel = 0, MPI_Comm communicator = MPI_COMM_WORLD)
    {
        const auto context = R::CommunicationContext::Duplicate(communicator);
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 5, adaptive ? 1 : uniformLevel, ordering);
        if (adaptive)
        {
            std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
            for (I row = 0; row < tree.OwnedCount(); ++row)
                refine[size_t(row)] = tree.OwnedNode(row).anchor[0] == 0;
            tree = tree.RefineOwned(refine).Balance(5);
        }
        C::CartesianRoot<dim> root;
        root.side = 2.5;
        root.origin.fill(-1.25);
        if (rotated)
        {
            const double angle = .37;
            root.axes[0][0] = std::cos(angle);
            root.axes[0][1] = -std::sin(angle);
            root.axes[1][0] = std::sin(angle);
            root.axes[1][1] = std::cos(angle);
        }
        if (ordering == D::SfcOrdering::Hilbert)
            for (auto &row : root.axes)
                row[0] = -row[0];
        std::array<int32_t, 2 * dim> zones;
        for (size_t side = 0; side < zones.size(); ++side)
            zones[side] = int32_t(side + 7);
        return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, root, nullptr, zones));
    }

    struct IntegralProbe
    {
        double volume = 0, surface = 0, divergence = 0;
        std::array<double, 3> first{}, normal{};
        std::array<double, 9> second{};
    };
    template <int dim>
    DNDS_DEVICE_CALLABLE IntegralProbe Integrate(DNDS::CFV::CartesianFiniteVolumeView<dim> metric, I cell)
    {
        IntegralProbe result;
        const auto center = metric.GetCellCent(cell);
        for (I q = metric.CellQuadratureBegin(cell); q < metric.CellQuadratureEnd(cell); ++q)
        {
            const DNDS::Geom::tPoint p = metric.GetCellPoint(q) - center;
            const auto w = metric.GetCellWeight(q);
            result.volume += w;
            for (int a = 0; a < dim; ++a)
            {
                result.first[a] += w * p[a];
                for (int b = 0; b < dim; ++b)
                    result.second[3 * a + b] += w * p[a] * p[b];
            }
        }
        if (cell < metric.mesh.ownedCells)
            for (const auto face : metric.mesh.CellFaces(cell))
            {
                const double sign = metric.mesh.FaceCells(face)[0] == cell ? 1 : -1;
                for (I q = metric.FaceQuadratureBegin(face); q < metric.FaceQuadratureEnd(face); ++q)
                {
                    const DNDS::Geom::tPoint n = metric.GetFaceNorm(q) * sign;
                    const DNDS::Geom::tPoint p = metric.GetFacePoint(q) - center;
                    const auto w = metric.GetFaceWeight(q);
                    result.surface += w;
                    for (int a = 0; a < dim; ++a)
                    {
                        result.normal[a] += n[a] * w;
                        result.divergence += p[a] * n[a] * w;
                    }
                }
            }
        return result;
    }
    template <int dim>
    void CheckIntegral(const IntegralProbe &actual, double side, bool owned)
    {
        const double volume = std::pow(side, dim);
        CHECK(actual.volume == doctest::Approx(volume).epsilon(3e-13));
        for (int a = 0; a < dim; ++a)
        {
            CHECK(std::abs(actual.first[a]) < 2e-13 * volume * side);
            for (int b = 0; b < dim; ++b)
                CHECK(actual.second[3 * a + b] / (volume * side * side) ==
                      doctest::Approx(a == b ? 1. / 12 : 0).epsilon(3e-13).scale(1));
            if (owned)
                CHECK(std::abs(actual.normal[a]) < 3e-13 * std::pow(side, dim - 1));
        }
        if (owned)
        {
            CHECK(actual.surface == doctest::Approx(2 * dim * std::pow(side, dim - 1)).epsilon(3e-13));
            CHECK(actual.divergence == doctest::Approx(dim * volume).epsilon(3e-13));
        }
    }
}
