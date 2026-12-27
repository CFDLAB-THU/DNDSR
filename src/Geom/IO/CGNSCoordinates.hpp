#pragma once

#include "DNDS/Core/Types.hpp"
#include "DNDS/Core/Errors.hpp"
#include "Geom/IO/NativeMeshCGNS.hpp"
#include <cgnslib.h>
#include <array>
#include <cmath>
#include <set>
#include <string>
#include <vector>

namespace DNDS::Geom
{

    // Strict mode is used for bare walls; volume import historically accepts
    // extra arrays. All coordinates retained in the mesh must be finite.
    inline std::vector<std::array<real, 3>> ReadCGNSCartesianCoordinates(
        int file, int base, int zone, index nodes, int dimension, CGNSZPolicy policy, bool strict)
    {
        auto check = [](int code)
        { DNDS_check_throw_info(code == CG_OK, std::string("CGNS coordinates: ") + cg_get_error()); };
        DNDS_check_throw_info((dimension == 2 || dimension == 3) &&
                                  (policy == CGNSZPolicy::Automatic || policy == CGNSZPolicy::PreserveZ ||
                                   (policy == CGNSZPolicy::ZeroZ && dimension == 2)),
                              "invalid CGNS coordinate policy");
        int count = 0;
        check(cg_ncoords(file, base, zone, &count));
        const int axes = dimension == 3 || policy == CGNSZPolicy::PreserveZ ? 3 : 2;
        if (strict)
        {
            DNDS_check_throw_info(count == axes, "bare-boundary CGNS requires Cartesian coordinate arrays matching PhysicalDimension");
            std::set<std::string> names;
            for (int i = 1; i <= count; ++i)
            {
                DataType_t type;
                char name[33];
                check(cg_coord_info(file, base, zone, i, &type, name));
                names.insert(name);
            }
            const char *expected[]{"CoordinateX", "CoordinateY", "CoordinateZ"};
            for (int axis = 0; axis < axes; ++axis)
                DNDS_check_throw_info(names.count(expected[axis]), "bare-boundary CGNS requires CoordinateX/Y/Z");
        }
        std::vector<std::array<real, 3>> points(size_t(nodes), std::array<real, 3>{});
        std::vector<double> values(size_t(nodes), 0);
        const cgsize_t first = 1, last = cgsize_t(nodes);
        const char *names[]{"CoordinateX", "CoordinateY", "CoordinateZ"};
        for (int axis = 0; axis < axes; ++axis)
        {
            check(cg_coord_read(file, base, zone, names[axis], RealDouble, &first, &last, values.data()));
            for (index node = 0; node < nodes; ++node)
            {
                DNDS_check_throw_info(std::isfinite(values[size_t(node)]), "nonfinite CGNS coordinate");
                points[size_t(node)][axis] = values[size_t(node)];
            }
        }
        return points;
    }
}
