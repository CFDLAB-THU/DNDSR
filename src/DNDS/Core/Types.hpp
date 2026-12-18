#pragma once
/// @brief DNDS scalar, index and container types shared by host and device APIs.

#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

static_assert(sizeof(uint8_t) == 1, "bad uint8_t");

namespace DNDS
{
    /// @brief Canonical floating-point scalar used throughout DNDSR (double precision).
    using real = double;
    /// @brief Global row / DOF index type (signed 64-bit; handles multi-billion-cell meshes).
    using index = int64_t;
    /// @brief Row-width / per-row element-count type (signed 32-bit).
    using rowsize = int32_t;
    /// @brief Integer type with the same width as #real (used for type-punning / packing).
    using real_sized_index = int64_t;
    /// @brief Integer type with half the width of #real.
    using real_half_sized_index = int32_t;
    static_assert(sizeof(real_sized_index) == sizeof(real) && sizeof(real_half_sized_index) == sizeof(real) / 2);

#define DNDS_INDEX_MAX INT64_MAX
#define DNDS_INDEX_MIN INT64_MIN
#define DNDS_ROWSIZE_MAX INT32_MAX
#define DNDS_ROWSIZE_MIN INT32_MIN

    /// @brief Shortened alias for `std::shared_ptr` used pervasively in DNDSR.
    template <typename T>
    using ssp = std::shared_ptr<T>;

    /// @brief Type trait that detects whether a type is a std::shared_ptr wrapping.
    template <typename T>
    struct is_ssp : std::false_type
    {
    };

    template <typename T>
    struct is_ssp<ssp<T>> : std::true_type
    {
    };

    template <typename T>
    inline constexpr bool is_ssp_v = is_ssp<T>::value;

    /// @brief Convenience `remove_cv` + `remove_reference` composition (C++17 port of C++20's `std::remove_cvref_t`).
    template <typename T>
    using remove_cvref_t = std::remove_cv_t<std::remove_reference_t<T>>;

    /// @brief Vector of row widths (one `rowsize` per row).
    using t_RowsizeVec = std::vector<rowsize>;
    /// @brief Vector of index values (global offsets, local ids, etc.).
    using t_IndexVec = std::vector<index>;
    /// @brief Shared pointer alias to t_IndexVec (used by mapping tables shared
    /// between arrays, see IndexMapping.hpp).
    using t_pIndexVec = ssp<t_IndexVec>;

    /// @brief Paired indices, typically `(start, size)` or `(first, last)`.
    using t_indexerPair = std::tuple<index, index>;
}
