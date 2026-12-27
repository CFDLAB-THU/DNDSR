#pragma once

#include "DNDS/Core/Defines.hpp"

namespace DNDS::Cauchy
{
    /// Address of a mapped receiver sample in simulation rank numbering.
    struct InterfaceDonorRow
    {
        index receiver, packetRow, donor, donorOwnedCell;
        int donorRank;
        bool center;
    };

    /// Global point-coupling diagnostics. Donor changes count query rematches
    /// between successive posed maps, not distinct queries; non-monotone stage
    /// times and rejected trials remain part of this observed work. Map builds
    /// count directed collective preparations once, not once per MPI rank.
    struct InterfaceDiagnostics
    {
        index queryPoints = 0, changedDonors = 0;
        uint64_t mapBuilds = 0;
        real maximumGap = 0;
        /// Global logical sampled-value payload sent across ranks.
        index remoteValueBytes = 0;
        /// Inadmissible volume samples replaced by their whole donor mean.
        index meanFallbacks = 0;
        /// Rank-local lifecycle counters. Bind once per participating field
        /// and slot. Retirements count completed transfers, including discard.
        uint64_t bindings = 0, launches = 0, retirements = 0;
    };
}
