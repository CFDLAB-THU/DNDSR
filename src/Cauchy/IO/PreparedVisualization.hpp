#pragma once

#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "Cauchy/Core/StateEpoch.hpp"

namespace DNDS::Cauchy
{
    class DomainPlacement;
    struct BoundaryOutputGeometry;
    class PreparedDomainGeometry;
    class TemporalStatistics;
    struct StatisticsFrame
    {
        /// Owned numerical cells and FiniteVolume::BoundaryFaces() order,
        /// independent of output mesh numbering and file writer placement.
        Runtime::Array<real> cells, faces;
        std::vector<std::string> cellNames, faceNames;
        nlohmann::ordered_json metadata;
    };
    /// Provenance of an internal spatial evaluation or accepted endpoint.
    /// A refreshed endpoint uses the accepted clock and iteration -1.
    struct BoundaryFluxOrigin
    {
        StateEpoch epoch;
        index iteration = -1;
        real evaluationTime = 0;
    };
    /** @brief Detached numerical output with a retained immutable mesh read.
     * @details The controller completes device-to-host staging on the producing
     * stream. The writer owns host fields and retains immutable geometry. It
     * gathers boundary rows in file order and writes both parallel HDF5 files.
     */
    class PreparedVisualization
    {
        friend class FiniteVolume;
        friend class HistoryBatch;
        void AttachStatistics(StatisticsFrame);

        struct Data;
        struct Writer;
        std::shared_ptr<Data> _data;
        PreparedVisualization(const PreparedDomainGeometry &, Runtime::Array<real>,
                              std::vector<std::string>, std::shared_ptr<const BoundaryOutputGeometry>,
                              std::optional<Runtime::Array<real>>, std::vector<std::string>, real time, int deflate, bool sharedMesh,
                              index chunkSize, bool bitshuffleLZ4, std::string compression, int compressionLevel,
                              bool includeHoles, std::optional<BoundaryFluxOrigin> origin);

    public:
        using Images = std::vector<std::optional<PreparedVisualization>>;
        using Contexts = std::vector<std::shared_ptr<Runtime::CommunicationContext>>;

        /// Route all face samples in one control round, then open each file on
        /// its own group. Slots have global domain order even on control-only
        /// ranks. Each nonmember supplies an empty image and writer context.
        static void WriteBatch(const DomainPlacement &, const Images &, const std::vector<std::string> &prefixes);
        /// Detached workers use their own duplicate control and file contexts.
        static void WriteBatch(const std::shared_ptr<Runtime::CommunicationContext> &control, const Images &,
                               const std::vector<std::string> &prefixes, const Contexts &writers);
        /// One participating group. Multidomain controllers call WriteBatch.
        void Write(const std::string &prefix, std::shared_ptr<Runtime::CommunicationContext>) const;
    };
}
