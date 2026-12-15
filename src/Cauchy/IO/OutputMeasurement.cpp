#include "Cauchy/IO/OutputMeasurement.hpp"

namespace DNDS::Cauchy
{
    OutputMeasurement::OutputMeasurement(const char *phase, size_t bytes) : _phase(EnabledPhase(phase)), _bytes(bytes)
    {
        if (_phase)
            _start = Clock::now();
    }
    OutputMeasurement::~OutputMeasurement()
    {
        if (_phase)
        {
            const auto end = Clock::now();
            const double seconds = std::chrono::duration<double>(end - _start).count();
            const auto nanos = [](auto t)
            { return static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count()); };
            Emit(*_phase, seconds, _bytes, nanos(_start), nanos(end));
        }
    }
}
