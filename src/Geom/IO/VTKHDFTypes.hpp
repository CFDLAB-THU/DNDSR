#pragma once

#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Core/Span.hpp"
#include <string>
#include <vector>

namespace DNDS::Geom
{
    struct VTKHDFSettings
    {
        size_t chunkSize = 0;
        int deflateLevel = 0;
        bool coll_on_data = false, coll_on_meta = true, sharedMesh = false;
        bool bitshuffleLZ4 = false;
        std::string compression = "none";
        int compressionLevel = 1;
    };

    /// Owned source rows; arbitrary positive component widths. Point rows are
    /// mapped through output-only periodic images by the common writer.
    using VTKHDFArrayList = std::vector<std::pair<std::string, Runtime::Array<real>>>;

    struct VTKHDFExtraFields
    {
        std::vector<std::pair<std::string, SpanView<const int>>> cellIntegers;
        std::vector<std::pair<std::string, std::vector<int>>> fieldIntegers;
        std::vector<std::pair<std::string, std::vector<std::string>>> fieldStrings;
        std::vector<std::pair<std::string, SpanView<const uint8_t>>> cellBytes;
        std::vector<std::pair<std::string, std::vector<real>>> fieldReals;
        VTKHDFArrayList cellArrays, pointArrays;
    };
}
