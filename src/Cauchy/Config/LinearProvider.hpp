#pragma once

#include "DNDS/Config/IndexWidths.hpp"
#include <string_view>

namespace DNDS::Cauchy
{
    enum class LinearIndexStorage
    {
        Int64,
        Int32
    };
    inline constexpr auto DefaultLinearStorage = sizeof(DefaultLinearIndex) == 4 ? LinearIndexStorage::Int32 : LinearIndexStorage::Int64;

    /// Settings validation handles unknown spellings before constructing the matrix.
    constexpr LinearIndexStorage ResolveLinearIndices(std::string_view name)
    {
        return name == "auto" ? DefaultLinearStorage : name == "int32" ? LinearIndexStorage::Int32
                                                                       : LinearIndexStorage::Int64;
    }
    /// Stationary methods apply their own correction. GMRES applies the configured
    /// preconditioner. The returned name borrows storage from settings.
    template <class Settings>
    std::string_view EffectiveLinearProvider(const Settings &settings)
    {
        return settings.method == "gmres" ? settings.preconditioner : settings.method;
    }
    inline bool KnownLinearProvider(std::string_view name)
    {
        return name == "sgs" || name == "jacobi" || name == "ilu" || name == "amg" || name == "amgx";
    }
    inline bool DeviceLinearProvider(std::string_view name)
    {
        return name == "jacobi" || name == "amgx";
    }
}
