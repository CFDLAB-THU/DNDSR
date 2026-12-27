#pragma once

#include "Geom/IO/BoundaryCGNS.hpp"
#include <cgnslib.h>
#include <algorithm>
#include <filesystem>
#include <map>
#include <unistd.h>

namespace BoundaryWallTest
{
    struct Box
    {
        DNDS::Geom::tPoint lower, upper;
        DNDS::index body = 23;
        bool reverse = false;
    };
    inline void CG(int code)
    {
        DNDS_check_throw_info(code == CG_OK, cg_get_error());
    }
    /// Maintained small CGNS fixture. Coordinates and connectivity are explicit
    /// boxes; multiple boxes may be components of one body or different bodies.
    struct Fixture
    {
        DNDS::MPIInfo mpi;
        std::string path;
        DNDS::Geom::BoundaryCGNSOptions options;
        Fixture(DNDS::MPIInfo communicator, int dimension, const std::vector<Box> &boxes,
                bool quads = false, double warp = 0, double notchOuter = 0, bool openNotchBase = false) : mpi(communicator)
        {
            long long pid = getpid();
            MPI_Bcast(&pid, 1, MPI_LONG_LONG, 0, mpi.comm);
            static unsigned serial = 0;
            path = (std::filesystem::temp_directory_path() /
                    ("dndsr-cartesian-wall-" + std::to_string(pid) + "-" + std::to_string(serial++) + ".cgns"))
                       .string();
            options.physicalDimension = dimension;
            options.readerRank = mpi.size - 1;
            std::map<DNDS::index, std::vector<DNDS::Geom::BoundarySelector>> selected;
            for (size_t box = 0; box < boxes.size(); ++box)
                selected[boxes[box].body].push_back({-1, "Box" + std::to_string(box)});
            for (const auto &body : selected)
                options.walls.push_back({body.first, "body" + std::to_string(body.first), body.second});
            DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm)->LocalStage([&]
                                                                                 {
                if (mpi.rank != 0)
                    return;
                int file = -1;
                CG(cg_open(path.c_str(), CG_MODE_WRITE, &file));
                try
                {
                    int base;
                    CG(cg_base_write(file, "Boundary", dimension - 1, dimension, &base));
                    for (size_t ordinal = 0; ordinal < boxes.size(); ++ordinal)
                    {
                        const auto &box = boxes[ordinal];
                        std::vector<DNDS::Geom::tPoint> points(size_t(1u << dimension));
                        for (unsigned corner = 0; corner < (1u << dimension); ++corner)
                        {
                            points[corner].setZero();
                            for (int axis = 0; axis < dimension; ++axis)
                                points[corner][axis] = (corner >> axis) & 1u ? box.upper[axis] : box.lower[axis];
                        }
                        if (dimension == 3)
                            points[7][2] += warp;
                        std::vector<cgsize_t> connectivity;
                        const int nodes = dimension == 2 ? 2 : quads ? 4 : 3;
                        if (dimension == 2)
                            connectivity = {1, 2, 2, 4, 4, 3, 3, 1};
                        else
                            for (unsigned axis = 0; axis < 3; ++axis)
                                for (unsigned side = 0; side < 2; ++side)
                                {
                                    std::array<cgsize_t, 4> face;
                                    for (unsigned vertex = 0; vertex < 4; ++vertex)
                                    {
                                        unsigned bits = side << axis;
                                        bits |= unsigned(vertex == 1 || vertex == 2) << ((axis + 1) % 3);
                                        bits |= unsigned(vertex >= 2) << ((axis + 2) % 3);
                                        face[vertex] = cgsize_t(bits + 1);
                                    }
                                    if (!side)
                                        std::reverse(face.begin(), face.end());
                                    if (quads)
                                        connectivity.insert(connectivity.end(), face.begin(), face.end());
                                    else
                                    {
                                        for (unsigned vertex : {0u, 1u, 2u, 0u, 2u, 3u})
                                            connectivity.push_back(face[vertex]);
                                    }
                                }
                        if (notchOuter > 0)
                        {
                            DNDS_check_throw_info(!quads, "notched wall fixture uses segments and triangles");
                            points = {{0,0,0},{notchOuter,0,0},{notchOuter,5,0},{4,5,0},
                                      {4,1,0},{2,1,0},{2,5,0},{0,5,0}};
                            connectivity.clear();
                            if (dimension == 3)
                            {
                                for (int i = 0; i < 8; ++i)
                                    points.emplace_back(points[i].x(), points[i].y(), 2.);
                                constexpr int triangles[][3] = {{1,2,5},{1,5,6},{2,3,5},{3,4,5},{1,6,8},{6,7,8}};
                                for (const auto &t : triangles)
                                {
                                    for (int j = 2; j >= 0; --j) connectivity.push_back(t[j]);
                                    for (int j = 0; j < 3; ++j) connectivity.push_back(8+t[j]);
                                }
                            }
                            // A supplied half-wall fixture has no physical
                            // segment between the two bottom seam vertices.
                            DNDS_check_throw_info(!openNotchBase || dimension == 2, "open notched fixture is 2D");
                            for (cgsize_t a = openNotchBase ? 2 : 1; a <= 8; ++a)
                            {
                                const cgsize_t b = a%8+1;
                                if (dimension == 2)
                                    connectivity.insert(connectivity.end(), {a,b});
                                else
                                    connectivity.insert(connectivity.end(), {a,b,b+8,a,b+8,a+8});
                            }
                        }
                        if (box.reverse)
                            for (size_t cell = 0; cell < connectivity.size(); cell += size_t(nodes))
                                std::reverse(connectivity.begin() + cell, connectivity.begin() + cell + size_t(nodes));
                        int zone, coordinate, section, bc;
                        const cgsize_t sizes[]{cgsize_t(points.size()), cgsize_t(connectivity.size() / size_t(nodes)), 0};
                        const std::string name = "Box" + std::to_string(ordinal);
                        CG(cg_zone_write(file, base, name.c_str(), sizes, Unstructured, &zone));
                        const char *names[]{"CoordinateX", "CoordinateY", "CoordinateZ"};
                        for (int axis = 0; axis < dimension; ++axis)
                        {
                            std::vector<double> values;
                            for (const auto &point : points)
                                values.push_back(point[axis]);
                            CG(cg_coord_write(file, base, zone, RealDouble, names[axis], values.data(), &coordinate));
                        }
                        CG(cg_section_write(file, base, zone, "Elements", dimension == 2 ? BAR_2 : quads ? QUAD_4 : TRI_3,
                            1, sizes[1], 0, connectivity.data(), &section));
                        const int patches = 2 * dimension;
                        for (int patch = 0; patch < patches; ++patch)
                        {
                            const cgsize_t stride = dimension == 3 && !quads ? 2 : 1;
                            const cgsize_t range[]{stride * patch + 1, stride * (patch + 1)};
                            const std::string label = "b" + std::to_string(ordinal) + "s" + std::to_string(patch);
                            CG(cg_boco_write(file, base, zone, label.c_str(), BCWall, PointRange, 2, range, &bc));
                            CG(cg_boco_gridlocation_write(file, base, zone, bc, CellCenter));
                        }
                    }
                    CG(cg_close(file));
                    file = -1;
                }
                catch (...)
                {
                    if (file >= 0)
                        cg_close(file);
                    throw;
                } });
        }
        ~Fixture()
        {
            MPI_Barrier(mpi.comm);
            if (mpi.rank == 0)
                std::filesystem::remove(path);
        }
        DNDS::Geom::BoundaryGeometry Read(DNDS::Geom::BoundaryDistribution distribution = DNDS::Geom::BoundaryDistribution::Even) const
        {
            auto selected = options;
            selected.distribution = distribution;
            return DNDS::Geom::ReadBoundaryCGNS(mpi, path, selected);
        }
    };
}
