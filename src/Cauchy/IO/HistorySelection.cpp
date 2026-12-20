#include "Cauchy/IO/HistorySelection.hpp"
#include "DNDS/IO/CsvRecords.hpp"
#include <stdexcept>

namespace DNDS::Cauchy
{
    namespace
    {
        uint64_t Unsigned(const std::string &s)
        {
            if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("expected nonnegative integer");
            return std::stoull(s);
        }
    }

    HistoryCursor HistoryCursor::Resume(const std::string &text, uint64_t generation, uint64_t total)
    {
        if (text.empty())
            return {};
        const auto colon = text.find(':');
        if (colon == std::string::npos)
            throw std::invalid_argument("invalid cursor");
        const auto row = Unsigned(text.substr(colon + 1));
        if (Unsigned(text.substr(0, colon)) != generation || row > total)
            return {0, true};
        return {row, false};
    }

    HistorySelection::HistorySelection(const std::string &count, const std::string &kind, const std::string &column,
                                       const std::string &start, const std::string &end)
        : limit(Unsigned(count)), axis(column)
    {
        if (limit == 0 || limit > 10000)
            throw std::invalid_argument("limit must be 1..10000");
        if (kind == "nonlinear")
            status = 0;
        else if (kind == "stage")
            status = 1;
        else if (kind == "step")
            status = 2;
        else if (kind != "all")
            throw std::invalid_argument("invalid kind");
        if (axis != "iteration" && axis != "time" && axis != "step" && axis != "wall")
            throw std::invalid_argument("invalid axis");
        if (!start.empty())
            lo = Csv::ParseFinite(start);
        if (!end.empty())
            hi = Csv::ParseFinite(end);
        if (lo > hi)
            throw std::invalid_argument("reversed interval");
    }
}
