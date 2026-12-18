#pragma once

#include "Geom/Geometry/AnalyticRegion.hpp"
#include "DNDS/Runtime/Storage/ElementSchema.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace DNDS::Geom::Cartesian
{
    enum class SolidCellKind : uint8_t
    {
        Fluid,
        ForcingBand,
        Hole
    };

    struct SolidCellRecord
    {
        index body = UnInitIndex;
        int32_t zone = 0;
        SolidCellKind kind = SolidCellKind::Fluid;
        DNDS_DEVICE_CALLABLE bool IsActive() const { return kind != SolidCellKind::Hole; }
        DNDS_DEVICE_CALLABLE real Chi() const { return kind == SolidCellKind::ForcingBand ? 1 : 0; }
    };

    /// Small replicated body catalog, with rank-local prepared geometry behind
    /// its callbacks. The definition/version identify the SAME mathematical
    /// body on all ranks. Support is a conservative enclosure of the whole body.
    /// Callbacks cover owned query boxes AND configured fluid probes, perform
    /// no MPI, and never infer Outside merely from missing local wall facets.
    struct SolidBodyCertificate
    {
        index id = UnInitIndex;
        int32_t zone = 0;
        uint64_t version = 1;
        ElementsGeometry::QueryBox support;
        std::string definition;
        std::function<RegionBoxRelation(const ElementsGeometry::QueryBox &)> classify;
        /// Local readiness/version check, also used at host acquisition of a
        /// placed mask. It must do no MPI or geometric searching. Device views
        /// contain no callbacks; acquisition cost includes the bounded catalog.
        std::function<void()> validate;
        /// Optional patch-aware wall assignment. Every active-hole face uses
        /// this resolver when present; zone above is the cell/default zone.
        /// Bounds and center refer to the exact represented Cartesian face.
        /// Its support must already be prepared locally, with no MPI here.
        std::function<int32_t(index body, const ElementsGeometry::QueryBox &faceBounds,
                              const ElementsGeometry::GeometryPoint &faceCenter)>
            faceZone;
        std::string faceZoneDefinition;
        /// Optional finite prepared support binds to this immutable geometry.
        /// Analytic/global providers leave it empty. The mask checks identity
        /// before invoking a rank-local cached classifier on a new target.
        std::shared_ptr<const void> preparedGeometry;

        static SolidBodyCertificate Analytic(index id, int32_t zone, AnalyticRegion region, uint64_t version = 1)
        {
            const auto geometry = std::make_shared<const AnalyticRegion>(std::move(region));
            return {id, zone, version, geometry->Bounds(), geometry->Definition(),
                    [geometry](const ElementsGeometry::QueryBox &query)
                    { return geometry->Classify(query); },
                    [] {}};
        }
    };

    struct SolidGuardSettings
    {
        real maximumHoleVolumeFraction = 1;
        real minimumActiveVolumeFraction = 0;
        std::vector<tPoint> requiredFluidProbes;
        uint64_t generation = 1;
    };

    struct SolidMaskSummary
    {
        /// Global owned-only totals, ordered Fluid, ForcingBand, Hole.
        std::array<uint64_t, 3> cells{}, volumeUnits{};
        uint64_t rootVolumeUnits = 0;
        real rootVolume = 0;
        real Volume(SolidCellKind kind) const
        {
            const auto slot = size_t(kind);
            DNDS_check_throw_info(slot < volumeUnits.size() && rootVolumeUnits, "invalid solid summary kind");
            return rootVolume * (real(volumeUnits[slot]) / real(rootVolumeUnits));
        }
    };
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Geom::Cartesian::SolidCellRecord>
    {
        static ElementSchema Get()
        {
            using Record = Geom::Cartesian::SolidCellRecord;
            return ElementSchema::Record("Geom.Cartesian.SolidCellRecord.v1", sizeof(Record),
                                         {{"body", offsetof(Record, body), ElementScalar::I64},
                                          {"zone", offsetof(Record, zone), ElementScalar::I32},
                                          {"kind", offsetof(Record, kind), ElementScalar::U8}},
                                         "DNDS::Geom::Cartesian::SolidCellRecord", alignof(Record));
        }
    };
}
