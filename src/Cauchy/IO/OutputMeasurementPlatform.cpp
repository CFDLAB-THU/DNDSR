#include "Cauchy/IO/OutputMeasurement.hpp"
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <unistd.h>

namespace DNDS::Cauchy
{
    std::optional<std::string> OutputMeasurement::EnabledPhase(const char *phase)
    {
        static const bool enabled = []
        {
            const auto *value = std::getenv("DNDS_CAUCHY_OUTPUT_PROFILE");
            return value && std::string_view(value) == "1";
        }();
        if (!enabled || !phase)
            return std::nullopt;
        return std::string(phase);
    }

    void OutputMeasurement::Emit(const std::string &phase, double seconds, size_t bytes, long long start, long long end) noexcept
    {
        std::fprintf(stderr, "CAUCHY_OUTPUT_PROFILE pid=%ld phase=%s seconds=%.9f bytes=%zu start_ns=%lld end_ns=%lld\n", long(getpid()), phase.c_str(), seconds, bytes, start, end);
    }
}
