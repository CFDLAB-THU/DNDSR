#pragma once

#include <memory>

namespace DNDS::Runtime
{
    /// A shared handle whose empty state is part of its contract. Only the
    /// optional host checker needs an annotation to require guarded access.
#ifdef __SAFE_CXX__
    template <class T>
    using NullableOwner = std::shared_ptr<T> _Nullable;
#else
    template <class T>
    using NullableOwner = std::shared_ptr<T>;
#endif
}
