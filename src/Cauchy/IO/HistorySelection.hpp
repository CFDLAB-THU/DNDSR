#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace DNDS::Cauchy
{
    /// Page boundaries and cursors count complete, unfiltered CSV records.
    struct HistoryCursor
    {
        uint64_t position = 0;
        bool reset = false;
        static constexpr uint64_t blockSize = 256;
        static HistoryCursor Resume(const std::string &text, uint64_t generation, uint64_t total);
        static constexpr uint64_t Block(uint64_t localRow) { return localRow / blockSize; }
    };

    struct HistorySelection
    {
        uint64_t limit = 2000;
        int status = -1; // all kinds
        std::string axis;
        double lo = -std::numeric_limits<double>::infinity();
        double hi = std::numeric_limits<double>::infinity();

        HistorySelection(const std::string &count, const std::string &kind, const std::string &column,
                         const std::string &start, const std::string &end);
        bool HasInterval() const { return std::isfinite(lo) || std::isfinite(hi); }
        bool Contains(double value) const { return value >= lo && value <= hi; }
    };
}
