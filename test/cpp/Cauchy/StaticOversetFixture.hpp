#pragma once

#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Geometry/PrepareCartesianDomainGeometry.hpp"
#include "Geom/Unstructured/UnstructuredMeshHelpers.hpp"
#include <numeric>

namespace StaticOversetTest
{
    namespace C = DNDS::Cauchy;
    namespace R = DNDS::Runtime;
    namespace G = DNDS::Geom;
    using I = DNDS::index;

    inline C::PreparedDomainGeometry Geometry(I domain, const C::DomainConfig &config, const DNDS::MPIInfo &mpi)
    {
        if (!domain)
            return C::PrepareCartesianDomainGeometry(2, config.settings.mesh.cartesian, R::CommunicationContext::Duplicate(mpi.comm));
        G::NativeSerialMeshData serial;
        if (!mpi.rank)
        {
            constexpr int n = 32, layers = 5;
            constexpr int nodes = n * (layers + 1), cells = n * layers;
            serial.coordinates = R::Array<double>(R::RowLayout::Dense(nodes, 3));
            serial.cellNodes = R::Array<I>(R::RowLayout::Dense(cells, 4));
            serial.boundaryNodes = R::Array<I>(R::RowLayout::Dense(2 * n, 2));
            serial.cellInfo = R::Array<G::ElemInfo>(R::RowLayout::Dense(cells, 1));
            serial.boundaryInfo = R::Array<G::ElemInfo>(R::RowLayout::Dense(2 * n, 1));
            serial.nodeIds = R::Array<I>(R::RowLayout::Dense(nodes, 1));
            serial.cellIds = R::Array<I>(R::RowLayout::Dense(cells, 1));
            serial.boundaryIds = R::Array<I>(R::RowLayout::Dense(2 * n, 1));
            auto x = serial.coordinates.Write();
            auto c = serial.cellNodes.Write(), b = serial.boundaryNodes.Write();
            auto ci = serial.cellInfo.Write(), bi = serial.boundaryInfo.Write();
            auto ni = serial.nodeIds.Write(), ids = serial.cellIds.Write(), bid = serial.boundaryIds.Write();
            for (int j = 0; j < nodes; ++j)
            {
                const int k = j / n, a = j % n, next = k * n + (a + 1) % n;
                const double r = 1. + double(k) / layers, angle = 2. * std::acos(-1.) * a / n;
                x.View()(j, 0) = (domain == 1 ? -1.65 : 1.65) + r * std::cos(angle);
                x.View()(j, 1) = r * std::sin(angle);
                x.View()(j, 2) = 0;
                ni.View()(j, 0) = j;
                if (k < layers)
                {
                    const std::array<int, 4> vertices{j, j + n, next + n, next};
                    for (int s = 0; s < 4; ++s)
                        c.View()(j, s) = vertices[s];
                    ci.View()(j, 0) = {G::Elem::Quad4, G::INTERNAL_ZONE};
                    ids.View()(j, 0) = j;
                }
                if (k == 0 || k == layers)
                {
                    const int row = a + (k ? n : 0);
                    b.View()(row, 0) = k ? j : next;
                    b.View()(row, 1) = k ? next : j;
                    bi.View()(row, 0) = {G::Elem::Line2, k ? 102 : 101};
                    bid.View()(row, 0) = row;
                }
            }
        }
        auto owned = G::DistributeNativeSerialMeshOwned(mpi, std::move(serial), 2, 0);
        owned = G::DeriveAndPartitionNativeMeshOwned(std::move(owned), mpi, {}, 0, 0);
        G::PrepareMeshOptions prepare;
        prepare.buildSerialOut = false;
        prepare.reorderCells = 1;
        return C::PreparedDomainGeometry(G::UnstructuredMesh::FromNative(mpi, G::PrepareNativeMeshForSolverOwned(std::move(owned), mpi, prepare)));
    }

    inline C::PreparedDomainGeometry BoxShell(I domain, const C::DomainConfig &config, const DNDS::MPIInfo &mpi)
    {
        if (!domain)
            return C::PrepareCartesianDomainGeometry(3, config.settings.mesh.cartesian, R::CommunicationContext::Duplicate(mpi.comm));
        G::NativeSerialMeshData serial;
        if (!mpi.rank)
        {
            constexpr double position[]{-2.25, -.75, .75, 2.25};
            constexpr int offsets[]{0, 1, 5, 4, 16, 17, 21, 20};
            constexpr int faces[6][4]{{0, 4, 7, 3}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 7, 6, 2}, {0, 3, 2, 1}, {4, 5, 6, 7}};
            serial.coordinates = R::Array<double>(R::RowLayout::Dense(64, 3));
            serial.cellNodes = R::Array<I>(R::RowLayout::Dense(26, 8));
            serial.boundaryNodes = R::Array<I>(R::RowLayout::Dense(60, 4));
            serial.cellInfo = R::Array<G::ElemInfo>(R::RowLayout::Dense(26, 1));
            serial.boundaryInfo = R::Array<G::ElemInfo>(R::RowLayout::Dense(60, 1));
            serial.nodeIds = R::Array<I>(R::RowLayout::Dense(64, 1));
            serial.cellIds = R::Array<I>(R::RowLayout::Dense(26, 1));
            serial.boundaryIds = R::Array<I>(R::RowLayout::Dense(60, 1));
            auto x = serial.coordinates.Write();
            auto c = serial.cellNodes.Write(), b = serial.boundaryNodes.Write();
            auto ci = serial.cellInfo.Write(), bi = serial.boundaryInfo.Write();
            auto ni = serial.nodeIds.Write(), ids = serial.cellIds.Write(), bid = serial.boundaryIds.Write();
            for (int node = 0; node < 64; ++node)
            {
                for (int axis = 0; axis < 3; ++axis)
                    x.View()(node, axis) = position[(node >> (2 * axis)) % 4];
                ni.View()(node, 0) = node;
            }
            int cell = 0, boundary = 0;
            for (int k = 0; k < 27; ++k)
            {
                if (k == 13)
                    continue;
                const int p[]{k % 3, (k / 3) % 3, k / 9};
                const int start = p[0] + 4 * p[1] + 16 * p[2];
                for (int j = 0; j < 8; ++j)
                    c.View()(cell, j) = start + offsets[j];
                ci.View()(cell, 0) = {G::Elem::Hex8, G::INTERNAL_ZONE};
                ids.View()(cell, 0) = cell;
                ++cell;
                for (int side = 0; side < 6; ++side)
                {
                    const int axis = side / 2;
                    const int step = side % 2 ? 1 : -1;
                    const bool outside = p[axis] + step < 0 || p[axis] + step > 2;
                    const bool wall = p[axis] + step == 1 && p[(axis + 1) % 3] == 1 && p[(axis + 2) % 3] == 1;
                    if (!outside && !wall)
                        continue;
                    for (int j = 0; j < 4; ++j)
                        b.View()(boundary, j) = start + offsets[faces[side][j]];
                    bi.View()(boundary, 0) = {G::Elem::Quad4, wall ? 101 : 102};
                    bid.View()(boundary, 0) = boundary;
                    ++boundary;
                }
            }
        }
        auto owned = G::DistributeNativeSerialMeshOwned(mpi, std::move(serial), 3, 0);
        owned = G::DeriveAndPartitionNativeMeshOwned(std::move(owned), mpi, {}, 0, 0);
        G::PrepareMeshOptions prepare;
        prepare.buildSerialOut = false;
        return C::PreparedDomainGeometry(G::UnstructuredMesh::FromNative(mpi, G::PrepareNativeMeshForSolverOwned(std::move(owned), mpi, prepare)));
    }

    inline C::Json Input(int size, bool split, bool joint, std::string reconstruction = "gradient")
    {
        std::vector<int> bg, fg;
        for (int r = size - 1; r >= 0; --r)
        {
            if (!split || !(r % 2))
                bg.push_back(r);
            if (!split || r % 2)
                fg.push_back(r);
        }
        C::CartesianMeshSettings cart;
        cart.side = 10;
        cart.origin = {-5, -5, 0};
        cart.height = 9;
        cart.maximumLevel = 6;
        cart.baseSize = .3125;
        cart.periodicAxes = {true, true, false};
        C::Json input;
        input["domains"] = C::Json::array();
        input["domains"].push_back({{"name", "bg"}, {"ranks", bg}, {"overrides", {{"mesh", {{"kind", "cartesian"}, {"dimension", 2}, {"cartesian", cart}}}}}});
        C::TreeOversetSettings settings;
        settings.background = "bg";
        settings.placement = joint ? "weightedSFC" : "retain";
        settings.forceCuts = joint;
        settings.overlap = .08;
        for (int i = 0; i < 2; ++i)
        {
            const std::string name = i ? "right" : "left";
            input["domains"].push_back({{"name", name}, {"ranks", fg}, {"overrides", {{"boundaries", {{"101", {{"kind", "slipWall"}}}}}}}});
            settings.foreground.push_back({name, {101}, {102}, {i ? 1.65 : -1.65, 0, 0}});
            settings.foreground.back().wallDistanceSource = "preprocess";
        }
        input["treeOverset"] = settings;
        input["time"]["method"] = "ssprk3";
        input["defaults"] = {{"initialPrimitive", {1., .05, 0., 0., 1.}}, {"mesh", {{"dimension", 2}}}, {"numerics", {{"reconstruction", reconstruction}, {"flux", "rusanov"}, {"limiter", "none"}, {"positivity", false}}}};
        return input;
    }

    inline C::Json ShellInput(int ranks)
    {
        auto input = Input(ranks, false, false);
        input["domains"].erase(2);
        input["treeOverset"]["foreground"].erase(1);
        input["treeOverset"]["foreground"][0]["solidPoint"] = {0, 0, 0};
        input["defaults"]["mesh"]["dimension"] = 3;
        C::CartesianMeshSettings mesh;
        mesh.origin = {-4, -4, -4};
        mesh.side = 8;
        mesh.baseSize = 1;
        mesh.height = 7;
        mesh.maximumLevel = 4;
        mesh.periodicAxes = {true, true, true};
        mesh.balance = "faceEdge";
        C::CartesianSizeRegionSettings local;
        local.region.center = {2., 0., 0.};
        local.region.radius = .7;
        local.size = .5;
        mesh.sizeRegions.push_back(local);
        input["domains"][0]["overrides"]["mesh"] = {{"kind", "cartesian"}, {"dimension", 3}, {"cartesian", mesh}};
        return input;
    }

    inline C::Json ImplicitOverset(int ranks, bool split, const std::string &reconstruction)
    {
        auto input = Input(ranks, split, !split, reconstruction);
        input["time"]["method"] = "bdf1";
        input["linearCoupling"] = "rankLocal";
        input["defaults"]["implicit"] = {{"iterations", 3}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"rejectUnconvergedStages", false}, {"linear", {{"method", "ilu"}, {"stopping", "fixedCount"}, {"iterations", 2}}}};
        return input;
    }

    inline C::Json MovingInput(int ranks, bool split, std::string method = "bdf1")
    {
        auto input = ImplicitOverset(ranks, split, "gradient");
        input["time"]["method"] = method;
        auto &group = input["treeOverset"];
        group["motionInterval"] = .005;
        for (int b = 0; b < 2; ++b)
        {
            group["foreground"][b]["motionRadius"] = 2.01;
            group["foreground"][b]["displacement"] = .009;
            auto &motion = input["domains"][b + 1]["overrides"]["motion"];
            motion["center"] = {b ? 1.65 : -1.65, 0., 0.};
            motion["translationVelocity"] = {b ? .05 : -.05, 0., 0.};
            motion["angularVelocity"] = {0., 0., b ? -.4 : .4};
        }
        return input;
    }

    inline C::Json FreePressureInput(int ranks)
    {
        auto input = MovingInput(ranks, false);
        auto &defaults = input["defaults"];
        defaults.erase("initialPrimitive");
        defaults["equation"] = {{"system", "incompressibleACM"}, {"eos", "none"}, {"referenceScales", {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}}}};
        defaults["initialState"] = {{"type", "primUP"}, {"state", {.05, 0., 0., -2.}}};
        defaults["numerics"]["viscousGradient"] = "polynomial";
        return input;
    }
}
