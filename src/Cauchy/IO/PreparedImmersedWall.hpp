#pragma once

#include "Cauchy/Discretization/ImmersedDiagnostics.hpp"
#include "Geom/Cartesian/ImmersedSurface.hpp"
#include "Geom/IO/VTKHDFTypes.hpp"

namespace DNDS::Cauchy
{
    struct OutputSettings;
    Geom::VTKHDFSettings ImmersedOutputSettings(const OutputSettings &output);

    struct ImmersedObservationMetadata
    {
        uint64_t acceptedStep = 0, trial = 0;
        index attempt = -1, iteration = -1, sequence = 0;
        int stage = -1, coupledStage = -1;
        bool internal = false;
    };
    /// Detached physical observation. Route and freeze rows before asynchronous
    /// output, while the matching field publication and pose are still valid.
    class PreparedImmersedWall
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit PreparedImmersedWall(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static PreparedImmersedWall Capture(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                            std::vector<Geom::Cartesian::PhysicalWallCell> cells,
                                            const std::vector<ImmersedSiteObservation> &rows,
                                            real time, int dimension, bool acm, ImmersedObservationMetadata metadata);
        void Write(const std::string &prefix, const std::shared_ptr<Runtime::CommunicationContext> &context,
                   const Geom::VTKHDFSettings &settings = {}) const;
    };
}
