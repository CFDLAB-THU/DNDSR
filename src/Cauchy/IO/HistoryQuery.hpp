#pragma once

#include "Cauchy/IO/HistorySelection.hpp"
#include "Cauchy/IO/RunControl.hpp"
#include "DNDS/IO/CsvRecords.hpp"
#include <algorithm>
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <map>
#include <sstream>
#include <chrono>

namespace DNDS::Cauchy
{
    /// HTTP-worker-owned index of complete numeric CSV records. No solver/MPI
    /// callbacks, retained field state or per-row JSON cache. One offset per 256
    /// rows permits bounded page reads; append scans begin at the last newline.
    class HistoryQuery
    {
        struct Segment
        {
            std::filesystem::path path;
            uintmax_t size = 0, end = 0, rows = 0;
            std::filesystem::file_time_type stamp{};
            std::string tail;
            std::vector<uintmax_t> offsets;
            std::vector<std::string> header;
        };
        struct Series
        {
            std::vector<Segment> segments;
            uint64_t generation = 0;
        };
        std::mutex mutex;
        std::map<std::string, Series> series;
        uint64_t serial = uint64_t(std::chrono::system_clock::now().time_since_epoch().count());

        static std::string Tail(const Segment &s)
        {
            std::ifstream in(s.path, std::ios::binary);
            const auto n = std::min<uintmax_t>(64, s.end);
            in.seekg(std::streamoff(s.end - n));
            std::string text(size_t(n), '\0');
            in.read(text.data(), std::streamsize(n));
            text.resize(size_t(in.gcount()));
            return text;
        }
        static void Scan(Segment &s)
        {
            std::ifstream in(s.path, std::ios::binary);
            if (!in)
                throw std::runtime_error("cannot read history segment");
            in.seekg(std::streamoff(s.end));
            std::string line;
            while (true)
            {
                const auto start = in.tellg();
                if (!std::getline(in, line) || in.eof())
                    break; // defer incomplete tail
                if (s.header.empty())
                    s.header = Csv::SplitRecord(line);
                else
                {
                    if (s.rows % HistoryCursor::blockSize == 0)
                        s.offsets.push_back(uintmax_t(start));
                    ++s.rows;
                }
                s.end = uintmax_t(in.tellg());
            }
            s.size = std::filesystem::file_size(s.path);
            s.stamp = std::filesystem::last_write_time(s.path);
            s.tail = Tail(s);
        }

    public:
        /// Parameters: cursor (opaque generation:raw-row), limit (1..10000),
        /// kind (all/nonlinear/stage/step), axis (iteration/time/step/wall),
        /// start/end inclusive, columns comma separated. Cursor positions refer
        /// to raw rows, before filtering. Replacements return reset=true.
        Json Query(const std::filesystem::path &base, const std::map<std::string, std::string> &q)
        {
            std::lock_guard<std::mutex> lock(mutex);
            const auto arg = [&](const std::string &key, const std::string &fallback = "")
            { const auto it = q.find(key); return it == q.end() ? fallback : it->second; };
            const HistorySelection page(arg("limit", "2000"), arg("kind", "all"), arg("axis", "iteration"), arg("start"), arg("end"));
            auto &cache = series[base.string()];
            const auto paths = Csv::SegmentPaths(base);
            bool changed = cache.generation == 0 || paths.size() < cache.segments.size();
            for (size_t i = 0; !changed && i < cache.segments.size(); ++i)
            {
                const auto &s = cache.segments[i];
                const auto size = std::filesystem::file_size(paths[i]);
                changed = paths[i] != s.path || size < s.size || Tail(s) != s.tail ||
                          (size == s.size && std::filesystem::last_write_time(paths[i]) != s.stamp) ||
                          (i + 1 < cache.segments.size() && size != s.size);
            }
            if (changed)
            {
                cache.segments.clear();
                cache.generation = ++serial;
            }
            for (size_t i = 0; i < paths.size(); ++i)
            {
                if (i == cache.segments.size())
                {
                    Segment s;
                    s.path = paths[i];
                    cache.segments.push_back(std::move(s));
                }
                Scan(cache.segments[i]);
            }
            uint64_t total = 0;
            std::vector<std::string> header;
            for (const auto &s : cache.segments)
            {
                total += s.rows;
                if (header.empty())
                    header = s.header;
                else if (!s.header.empty() && header != s.header)
                    throw std::runtime_error("history segment schema changed");
            }
            auto [position, reset] = HistoryCursor::Resume(arg("cursor"), cache.generation, total);
            auto columns = arg("columns").empty() ? header : Csv::SplitRecord(arg("columns"));
            for (const auto &c : columns)
                if (std::find(header.begin(), header.end(), c) == header.end() && !header.empty())
                    throw std::invalid_argument("unknown column");
            Json rows = Json::array(), indices = Json::array();
            uint64_t baseRow = 0;
            for (const auto &s : cache.segments)
            {
                if (position >= baseRow + s.rows)
                {
                    baseRow += s.rows;
                    continue;
                }
                std::ifstream in(s.path, std::ios::binary);
                auto local = position - baseRow;
                const auto block = HistoryCursor::Block(local);
                in.seekg(std::streamoff(s.offsets.at(size_t(block))));
                std::string line;
                for (auto skip = block * HistoryCursor::blockSize; skip < local; ++skip)
                    std::getline(in, line);
                for (; local < s.rows && rows.size() < page.limit; ++local)
                {
                    std::getline(in, line);
                    const auto values = Csv::SplitRecord(line);
                    if (values.size() != header.size())
                        throw std::runtime_error("malformed complete CSV row");
                    Json row = Json::object();
                    for (size_t j = 0; j < header.size(); ++j)
                    {
                        try
                        {
                            row[header[j]] = Csv::ParseFinite(values[j]);
                        }
                        catch (...)
                        {
                            row[header[j]] = nullptr;
                        }
                    }
                    const auto ordinal = baseRow + local;
                    position = ordinal + 1;
                    if (page.status >= 0 && row.value("status", Json()) != page.status)
                        continue;
                    if (page.HasInterval() &&
                        (!row.contains(page.axis) || !row[page.axis].is_number() || !page.Contains(row[page.axis].get<double>())))
                        continue;
                    Json selected = Json::object();
                    for (const auto &c : columns)
                        selected[c] = row[c];
                    rows.push_back(std::move(selected));
                    indices.push_back(ordinal);
                }
                if (rows.size() == page.limit)
                    break;
                baseRow += s.rows;
            }
            return {{"schema", "dndsr.cauchy.history-query.v1"}, {"source", "csv"}, {"header", columns}, {"rows", rows}, {"indices", indices}, {"totalRows", total}, {"returnedRows", rows.size()}, {"generation", std::to_string(cache.generation)}, {"reset", reset}, {"hasMore", position < total}, {"nextCursor", std::to_string(cache.generation) + ":" + std::to_string(position)}};
        }
    };
}
