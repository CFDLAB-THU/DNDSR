#pragma once

#include "Geom/Boundary/BoundaryGeometry.hpp"
#include <optional>

namespace DNDS::Geom::Detail
{
    /// Import/build implementation detail, never a mutable consumer facade.
    struct BoundaryGeometryData
    {
        int dimension = 0;
        bool supportsClassification = true;
        index globalPrimitives = 0, globalSourceElements = 0;
        std::shared_ptr<Runtime::CommunicationContext> distribution;
        std::vector<BoundaryLabel> labels;
        std::vector<BoundaryBody> bodies;
        Runtime::Array<index> records;
        Runtime::Array<real> coordinates, errors;
        std::optional<Runtime::Array<index>::ReadLease> recordRead;
        std::optional<Runtime::Array<real>::ReadLease> coordinateRead, errorRead;
    };
    struct BoundaryGeometryBuilder
    {
        static BoundaryGeometry Publish(std::shared_ptr<BoundaryGeometryData> data);
    };
}
