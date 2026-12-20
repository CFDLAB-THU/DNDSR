#pragma once
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Plans/GradientPlan.hpp"
#include "../Geom/NativePeriodicFixtures.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <Eigen/Geometry>

namespace MirroredWBAPTest
{
    namespace C = DNDS::CFV;
    namespace G = DNDS::Geom;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;

    inline Eigen::Matrix3d Frame(int dimension)
    {
        const G::tPoint axis = dimension == 2 ? G::tPoint::UnitZ().eval() : G::tPoint(1, 2, 3).normalized();
        return Eigen::AngleAxisd(.63, axis).toRotationMatrix();
    }

    // Receiver occupies 0<x<1 in local coordinates. The optional genuine donor
    // occupies -1<x<0 and is owned by rank 1 when two or more ranks participate.
    inline std::shared_ptr<G::UnstructuredMesh> Build(DNDS::MPIInfo mpi, int dimension, bool donor)
    {
        const I nx = donor ? 3 : 2, nz = dimension == 3 ? 2 : 1;
        const auto node = [=](I x, I y, I z)
        { return x + nx * (y + 2 * z); };
        std::vector<std::vector<I>> cones, walls;
        std::vector<G::t_index> zoneIds;
        G::Elem::Element element{dimension == 3 ? G::Elem::Hex8 : G::Elem::Quad4};
        for (int block = 0; block < (donor ? 2 : 1); ++block)
        {
            if (mpi.rank != block % mpi.size)
                continue;
            const I x = donor && block == 0 ? 1 : 0;
            std::vector<I> cone{node(x, 0, 0), node(x + 1, 0, 0), node(x + 1, 1, 0), node(x, 1, 0)};
            if (dimension == 3)
                cone.insert(cone.end(), {node(x, 0, 1), node(x + 1, 0, 1), node(x + 1, 1, 1), node(x, 1, 1)});
            for (int f = 0; f < element.GetNumFaces(); ++f)
            {
                std::vector<I> vertices(dimension == 3 ? 4 : 2);
                element.ExtractFaceNodes(f, cone, vertices);
                const bool seam = std::all_of(vertices.begin(), vertices.end(), [=](I id)
                                              { return id % nx == I(donor); });
                if (seam && donor)
                    continue;
                const bool top = std::all_of(vertices.begin(), vertices.end(), [=](I id)
                                             { return (id / nx) % 2 == 1; });
                const bool right = std::all_of(vertices.begin(), vertices.end(), [=](I id)
                                               { return id % nx == nx - 1; });
                zoneIds.push_back(seam ? 8 : right ? 31
                                         : top     ? 12
                                                   : 7);
                walls.push_back(std::move(vertices));
            }
            cones.push_back(std::move(cone));
        }
        auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, mpi.rank == 0 ? nx * 2 * nz : 0);
        auto cells = nodes.CreateSibling(G::EntityKind::Cell, I(cones.size()));
        auto boundaries = nodes.CreateSibling(G::EntityKind::Bnd, I(walls.size()));
        G::NativeMeshInput input{mpi, dimension, cells, nodes, boundaries, NativePeriodicFixtures::Rows(cones), NativePeriodicFixtures::Rows(walls),
                                 R::Array<double>(R::RowLayout::Dense(nodes.NumOwned(), 3)), R::Array<G::ElemInfo>(R::RowLayout::Dense(cells.NumOwned(), 1)),
                                 R::Array<G::ElemInfo>(R::RowLayout::Dense(boundaries.NumOwned(), 1))};
        {
            auto xyz = input.coordinates.Write();
            const auto rotation = Frame(dimension);
            for (I id = 0; id < nodes.NumOwned(); ++id)
            {
                const G::tPoint local(double(id % nx) - int(donor), (id / nx) % 2, id / (2 * nx));
                const G::tPoint point = rotation * local + G::tPoint(.31, -.17, 0);
                for (int d = 0; d < 3; ++d)
                    xyz.View()(id, d) = point[d];
            }
            auto ci = input.cellInfo.Write(), bi = input.boundaryInfo.Write();
            for (I i = 0; i < cells.NumOwned(); ++i)
                ci.View()(i, 0) = {element.type, G::INTERNAL_ZONE};
            for (I i = 0; i < boundaries.NumOwned(); ++i)
                bi.View()(i, 0) = {dimension == 3 ? G::Elem::Quad4 : G::Elem::Line2, zoneIds[i]};
        }
        auto mesh = G::UnstructuredMesh::FromNative(mpi, G::ConstructNativeMesh(std::move(input)));
        mesh->PrepareNativeTopology();
        return mesh;
    }

    // Independent coefficients of (a.x)^k, including every quadratic and cubic
    // mixed term. Reflect the direction of this analytic polynomial on the real
    // donor. Momentum (or ACM velocity) also reflects in component space.
    inline Eigen::VectorXd Coefficients(const C::Math::TaylorBasis &polynomial, int mode, bool donor,
                                        int dimension, int vectorFirst)
    {
        const G::tPoint normal = Frame(dimension).col(0);
        const Eigen::Matrix3d h = Eigen::Matrix3d::Identity() - 2 * normal * normal.transpose();
        const auto &alpha = polynomial.MultiIndex(mode);
        const int k = polynomial.Degree(mode);
        const int factorial[] = {1, 1, 2, 6};
        Eigen::VectorXd values(6);
        for (int v = 0; v < 6; ++v)
        {
            G::tPoint a(.65 - .09 * v, -.31 + .13 * v, dimension == 2 ? 0 : .39 + .03 * v);
            if (donor)
                a = (h * a).eval();
            values[v] = (1 + .15 * v + .25 * k) * factorial[k];
            for (int d = 0; d < 3; ++d)
                values[v] *= std::pow(a[d], alpha[d]) / factorial[alpha[d]];
        }
        if (donor)
            values.segment<3>(vectorFirst) = (h * values.segment<3>(vectorFirst)).eval();
        return values;
    }

    inline std::vector<double> Evaluate(DNDS::MPIInfo mpi, int dimension, bool donor, bool mirror,
                                        R::Device device, int vectorFirst)
    {
        auto mesh = Build(mpi, dimension, donor);
        C::FiniteVolumeMetricOptions options;
        if (mirror)
            options.wbapMirrorZones = {8};
        auto metrics = C::FiniteVolumePlan::ConstructMetrics(mesh, options);
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        auto placedMetrics = metrics.Placed(device, context);
        std::vector<double> receiver;
        auto append = [&](const C::FVField &field)
        {
            if (mpi.rank != 0)
                return;
            const auto host = field.Owned().To(R::Device::Host());
            const auto read = host.Read();
            for (I j = 0; j < field.Width(); ++j)
                receiver.push_back(read.View()(0, j));
        };
        for (const int degree : {1, 2, 3})
        {
            const C::Math::TaylorBasis polynomial(dimension, degree);
            const int modes = polynomial.Size() - 1;
            auto host = metrics.BuildField(6 * modes);
            {
                auto write = host.Owned().Write();
                for (I cell = 0; cell < metrics.NumCell(); ++cell)
                    for (int m = 0; m < modes; ++m)
                    {
                        const auto values = Coefficients(polynomial, m + 1, metrics.Cells().LocalToGlobal(cell) == 1, dimension, vectorFirst);
                        for (int v = 0; v < 6; ++v)
                            write.View()(cell, v * modes + m) = values[v];
                    }
            }
            metrics.BindHalo(host).Begin().Wait();
            auto input = placedMetrics.BuildField(6 * modes);
            input.Owned().CopyFrom(host.Owned(), context).Wait();
            input.Ghost().CopyFrom(host.Ghost(), context).Wait();
            if (degree == 1)
            {
                auto gradient = C::GradientPlan::Prepare(*mesh, metrics).Placed(placedMetrics, context);
                auto output = placedMetrics.BuildField(6 * modes);
                gradient.LimitWBAP3(input, output, {vectorFirst});
                append(output);
            }
            else
            {
                C::ReconstructionSettings settings;
                settings.maxOrder = degree;
                settings.SORInstead = false;
                const auto plan = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings).Place(device, context, {}, &placedMetrics);
                auto workspace = plan.BuildWorkspace(6, {vectorFirst});
                for (int order = degree; order >= 1; --order)
                {
                    plan.DoLimiterWBAP_3OrderTo(input, workspace, order);
                    append(workspace.temporary);
                }
            }
        }
        return receiver;
    }
}
