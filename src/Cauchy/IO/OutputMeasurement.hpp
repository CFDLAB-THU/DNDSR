#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>

namespace DNDS::Cauchy
{
    /// Optional rank-local wall time. Capture and file work may overlap on
    /// different threads, so elapsed times are not additive solver costs.
    class OutputMeasurement
    {
        using Clock = std::chrono::steady_clock;
        std::optional<std::string> _phase;
        size_t _bytes = 0;
        Clock::time_point _start;

        static std::optional<std::string> EnabledPhase(const char *phase);
        static void Emit(const std::string &phase, double seconds, size_t bytes, long long start, long long end) noexcept;

    public:
        explicit OutputMeasurement(const char *phase, size_t bytes = 0);
        ~OutputMeasurement();
        OutputMeasurement(const OutputMeasurement &) = delete;
        OutputMeasurement &operator=(const OutputMeasurement &) = delete;
    };
}
