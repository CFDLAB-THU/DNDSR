#pragma once
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>
#include "external/external.hpp"
#include <system.hpp>

namespace DNDS::Runtime
{
    template <class T>
    struct ArrayHandle
    {
    };
    template <class T>
    using Array = ArrayHandle<T>;
}
namespace R = DNDS::Runtime;
using Values = R::Array<double>;
using Indices = std::vector<int>;
template <class T>
using Borrow = const T *;
using Rows = Borrow<Values>;
using Callback = int (*)(const char *);
