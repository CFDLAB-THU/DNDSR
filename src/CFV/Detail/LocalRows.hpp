#pragma once

#include "DNDS/Config/IndexWidths.hpp"
#include "DNDS/Runtime/Array/RowSelection.hpp"

namespace DNDS::CFV
{
    using LocalRowSelection = Runtime::BasicRowSelection<LocalIndex>;
}
