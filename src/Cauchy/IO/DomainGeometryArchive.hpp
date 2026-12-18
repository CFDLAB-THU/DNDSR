#pragma once

#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "DNDS/Serializer/SerializerBase.hpp"

namespace DNDS::Cauchy
{
    /// Immutable controller-captured geometry. The writer only serializes
    /// retained owned arrays on its explicit I/O context. No setup collectives,
    /// wall queries or calls on the live numerical communicator occur there.
    class DomainGeometryArchive
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit DomainGeometryArchive(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static DomainGeometryArchive Capture(const PreparedDomainGeometry &geometry,
                                             Geom::DyadicTree::BalanceMode balance = Geom::DyadicTree::BalanceMode::Face);
        void Write(const std::shared_ptr<Runtime::CommunicationContext> &io,
                   const Serializer::SerializerBaseSSP &serializer) const;
        /// Authoritative Cartesian ingress, before Domain/state construction.
        /// Apply one row selection to the leaf keys, holes and solid records.
        /// The default redistributes evenly. Use ArrayGlobalOffset_Unknown
        /// to replay the writer's SFC cuts on the same number of ranks.
        static PreparedDomainGeometry ReadCartesian(
            int dimension, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const Serializer::SerializerBaseSSP &serializer,
            Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_EvenSplit);
    };
}
