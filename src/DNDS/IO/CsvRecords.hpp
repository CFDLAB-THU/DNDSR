#pragma once

#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

namespace DNDS::Csv
{
    /// Quote a CSV field only when needed and double embedded quotes.
    void WriteText(std::ostream &output, const std::string &value);

    /// Split one complete numeric-history record. Embedded newlines are unsupported.
    std::vector<std::string> SplitRecord(const std::string &line);

    /// Parse the entire field, rejecting non-finite data and trailing characters.
    double ParseFinite(const std::string &text);

    /// Return the base file and numbered siblings in numeric segment order.
    std::vector<std::filesystem::path> SegmentPaths(const std::filesystem::path &base);
}
