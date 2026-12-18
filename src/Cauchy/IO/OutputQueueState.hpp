#pragma once

#include <cstddef>

namespace DNDS::Cauchy
{
    /// Access under the queue mutex. The active writer owns a slot until it
    /// has released its snapshot. Closing wakes producers even at capacity.
    struct OutputQueueState
    {
        const unsigned capacity = 0;
        bool running = false;
        bool closing = false;

        bool MustWait(std::size_t pending) const
        {
            return !closing && (pending >= capacity || (running && pending + 1 == capacity));
        }
        bool Drained(std::size_t pending) const { return !running && pending == 0; }
    };
}
