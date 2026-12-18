#pragma once

#include "Geom/Elements/Geometry/P1Queries.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>

namespace DNDS::Geom::TreeOverset
{
    enum class MaterialRole : uint8_t
    {
        Foreground,
        Solid
    };

    /// Owned material data, with no partition-dependent global-sized index.
    /// A solid primitive is a certified part of the represented physical solid,
    /// never an extrapolated negative distance. Its union must equal the solid
    /// specified by the original FG wall representation (region-adapter input
    /// contract). It carries no numerical distance samples.
    struct MaterialCell
    {
        uint32_t body = 0;
        MaterialRole role = MaterialRole::Foreground;
        index persistentId = -1;
        Elem::ElemType type = Elem::UnknownElem;
        std::array<real, 24> coordinates{};
        std::array<real, 8> distance{}, nodalError{};
        real interpolationError = 0;

        ElementsGeometry::P1GeometryView Geometry() const
        {
            return {type, coordinates.data(), ElementsGeometry::Capabilities(type).nodes};
        }
        void Validate(int dimension) const;
    };

    /// Geometry and distance payload shared by overlay and solid migration.
    /// The overlay routes identity separately. Solid records prefix three words.
    struct MaterialPayload
    {
        static constexpr size_t Coordinates = std::tuple_size_v<decltype(MaterialCell::coordinates)>;
        static constexpr size_t Nodes = std::tuple_size_v<decltype(MaterialCell::distance)>;
        static constexpr size_t Width = Coordinates + 2 * Nodes + 1;
        static constexpr size_t IdentityWords = 3;
        static constexpr size_t SolidWords = IdentityWords + Width;
        static_assert(sizeof(real) == sizeof(uint64_t));
        using Values = std::array<real, Width>;
        using SolidRecord = std::array<uint64_t, SolidWords>;

        static Values Encode(const MaterialCell &cell)
        {
            Values values;
            auto next = std::copy(cell.coordinates.begin(), cell.coordinates.end(), values.begin());
            next = std::copy(cell.distance.begin(), cell.distance.end(), next);
            next = std::copy(cell.nodalError.begin(), cell.nodalError.end(), next);
            *next = cell.interpolationError;
            return values;
        }

        template <class Row>
        static void Decode(const Row &values, MaterialCell &cell)
        {
            DNDS_check_throw_info(values.size() == Width, "incomplete material geometry payload");
            std::copy_n(values.begin(), Coordinates, cell.coordinates.begin());
            std::copy_n(values.begin() + Coordinates, Nodes, cell.distance.begin());
            std::copy_n(values.begin() + Coordinates + Nodes, Nodes, cell.nodalError.begin());
            cell.interpolationError = values[Width - 1];
        }

        static SolidRecord EncodeSolid(const MaterialCell &cell)
        {
            DNDS_check_throw_info(cell.role == MaterialRole::Solid && cell.persistentId >= 0, "expected a solid cell identity");
            SolidRecord record{cell.body, uint64_t(cell.type), uint64_t(cell.persistentId)};
            const auto values = Encode(cell);
            std::memcpy(record.data() + IdentityWords, values.data(), Width * sizeof(real));
            return record;
        }

        template <class Row>
        static MaterialCell DecodeSolid(const Row &record, size_t bodies)
        {
            DNDS_check_throw_info(record.size() == SolidWords && record[0] < bodies && record[0] <= UINT32_MAX &&
                                      record[1] > Elem::UnknownElem && record[1] < Elem::ElemType_NUM && record[2] <= INT64_MAX,
                                  "invalid migrated solid record");
            MaterialCell cell;
            cell.body = uint32_t(record[0]);
            cell.type = Elem::ElemType(record[1]);
            cell.persistentId = index(record[2]);
            cell.role = MaterialRole::Solid;
            Values values;
            std::memcpy(values.data(), &record[IdentityWords], Width * sizeof(real));
            Decode(values, cell);
            return cell;
        }
    };

    /// Scratch for a single set of body poses. Incident material cells share
    /// exact binary vertices even when they arrived from different owners.
    class MaterialBounds
    {
        std::vector<ElementsGeometry::RigidPose> _poses;
        std::vector<std::map<std::array<real, 3>, ElementsGeometry::QueryBox>> _vertices;

    public:
        explicit MaterialBounds(const std::vector<ElementsGeometry::RigidPose> &poses)
            : _poses(poses), _vertices(poses.size()) {}

        ElementsGeometry::QueryBox Bounds(const MaterialCell &cell)
        {
            const auto &pose = _poses.at(cell.body);
            const auto geometry = cell.Geometry();
            if (pose.IsIdentity())
                return geometry.Bounds();
            const auto nodes = geometry.Coordinates();
            auto &cache = _vertices[cell.body];
            ElementsGeometry::QueryBox bounds;
            for (index i = 0; i < nodes.cols(); ++i)
            {
                const std::array<real, 3> key{nodes(0, i), nodes(1, i), nodes(2, i)};
                auto it = cache.lower_bound(key);
                if (it == cache.end() || it->first != key)
                    it = cache.emplace_hint(it, key, pose.PointBounds(nodes.col(i)));
                const auto &vertex = it->second;
                if (i == 0)
                    bounds = vertex;
                else
                {
                    bounds.lower = bounds.lower.cwiseMin(vertex.lower);
                    bounds.upper = bounds.upper.cwiseMax(vertex.upper);
                }
            }
            bounds.Validate();
            return bounds;
        }
    };
}
