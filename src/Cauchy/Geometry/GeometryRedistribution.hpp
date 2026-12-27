#pragma once

#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include <variant>

namespace DNDS::Cauchy
{
    struct CartesianSfcRedistribution
    {
        enum class Mode
        {
            Cuts,
            Weighted
        };
        Mode mode = Mode::Cuts;
        std::vector<uint64_t> cuts;
        std::vector<real> ownedWeights;
        Geom::DyadicTree::CutRule cutRule = Geom::DyadicTree::CutRule::NearestPrefix;
    };
    using DomainRedistributionInput = std::variant<Geom::ReorderInput, CartesianSfcRedistribution>;

    /// One geometry selection per configured domain. Indivisible tree leaves
    /// obey the existing SFC cut rule; this requests no graph/imbalance bound.
    struct GeometryRedistributionRequest
    {
        std::vector<DomainRedistributionInput> domains;
        explicit GeometryRedistributionRequest(std::vector<DomainRedistributionInput> selections)
            : domains(std::move(selections)) {}
    };

    /// Geometry preparation beneath the common Simulation transaction. Old
    /// geometry remains intact until the controller publishes all candidates.
    /// Cartesian preparation proves pure ownership; no AMR/motion is inferred.
    class PreparedGeometryRedistribution
    {
        struct Data;
        std::unique_ptr<Data> _data;
        explicit PreparedGeometryRedistribution(std::unique_ptr<Data>);

    public:
        ~PreparedGeometryRedistribution();
        PreparedGeometryRedistribution(const PreparedGeometryRedistribution &) = delete;
        PreparedGeometryRedistribution &operator=(const PreparedGeometryRedistribution &) = delete;
        static std::unique_ptr<PreparedGeometryRedistribution> Prepare(
            const PreparedDomainGeometry &, const DomainRedistributionInput &,
            int ghostLayers, std::shared_ptr<Runtime::CommunicationContext>);
        struct Request
        {
            const PreparedDomainGeometry &source;
            const DomainRedistributionInput &input;
            int ghostLayers;
            std::shared_ptr<Runtime::CommunicationContext> domain;
        };
        /// Submit all local geometry requests in the configured domain
        /// order. Omit nonmembers. One transaction pins the resulting parent
        /// routes through numerical setup and publishes all handles together.
        static std::unique_ptr<PreparedGeometryRedistribution> PrepareBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &control,
            const std::vector<std::optional<Request>> &requests);
        CFV::DerivedDataTransfer &Transfer() const;
        CFV::DerivedDataTransfer &Transfer(size_t slot) const;
        void Publish();
    };
}
