#include "DNDS/IO/CsvRecords.hpp"

#include <cmath>
#include <cstdint>
#include <map>
#include <ostream>
#include <stdexcept>

namespace DNDS::Csv
{
    void WriteText(std::ostream &output, const std::string &value)
    {
        const bool quote = value.find_first_of(",\"\r\n") != std::string::npos;
        if (!quote)
        {
            output << value;
            return;
        }
        output << '"';
        for (const char c : value)
            output << c << (c == '"' ? "\"" : "");
        output << '"';
    }

    std::vector<std::string> SplitRecord(const std::string &line)
    {
        std::vector<std::string> fields;
        std::string value;
        bool quoted = false;
        for (size_t i = 0; i < line.size(); ++i)
        {
            const char c = line[i];
            if (c == '"')
            {
                if (quoted && i + 1 < line.size() && line[i + 1] == '"')
                    value += line[++i];
                else
                    quoted = !quoted;
            }
            else if (c == ',' && !quoted)
            {
                fields.push_back(value);
                value.clear();
            }
            else if (c != '\r')
                value += c;
        }
        if (quoted)
            throw std::runtime_error("multiline CSV records are not supported by numeric history");
        fields.push_back(value);
        return fields;
    }

    double ParseFinite(const std::string &text)
    {
        std::size_t used = 0;
        double value = 0;
        // stod writes the consumed count synchronously to this local. Keep
        // the same number grammar and check the entire field below.
#ifdef __SAFE_CXX__
        __unsafe
#endif
        {
            value = std::stod(text, &used);
        }
        if (used != text.size() || !std::isfinite(value))
            throw std::invalid_argument("invalid interval");
        return value;
    }

    std::vector<std::filesystem::path> SegmentPaths(const std::filesystem::path &base)
    {
        std::map<std::uint64_t, std::filesystem::path> sorted;
        const auto parent = base.has_parent_path() ? base.parent_path() : std::filesystem::path(".");
        if (!std::filesystem::exists(parent))
            return {};
        const auto stem = base.stem().string(), ext = base.extension().string();
        for (const auto &entry : std::filesystem::directory_iterator(parent))
        {
            if (!entry.is_regular_file())
                continue;
            const auto p = entry.path();
            if (p.filename() == base.filename())
                sorted[0] = p;
            else if (p.extension() == ext && p.stem().string().find(stem + "_") == 0)
            {
                const auto suffix = p.stem().string().substr(stem.size() + 1);
                if (!suffix.empty() && suffix.find_first_not_of("0123456789") == std::string::npos)
                    sorted[std::stoull(suffix)] = p;
            }
        }
        std::vector<std::filesystem::path> result;
        for (const auto &item : sorted)
            result.push_back(item.second);
        return result;
    }
}
