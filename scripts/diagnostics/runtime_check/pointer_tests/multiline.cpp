#include "types.hpp"

// A changed type can live entirely above or below its unchanged name.
// clang-format off
struct API
{
    int *
        field;
    const int *
    Read(
        Values *
            input) const;
    auto Fetch(
        int count) const ->
        const double
            *;
};
// clang-format on
template <class T>
struct Slot
{
    T value;
};
Slot<int *> scalar;
Slot<Rows> borrowed;
