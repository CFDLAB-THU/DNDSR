#pragma once
/// @brief Execution annotations for headers that do not need Eigen or the solver utilities.

#include "DNDS/Core/Macros.hpp"

#ifdef DNDS_USE_CUDA
#    include <cuda_runtime.h>
#endif

#if defined(DNDS_USE_CUDA)
#    define DNDS_DEVICE_CALLABLE __host__ __device__
#    define DNDS_DEVICE __device__
#    define DNDS_HOST __host__
#    define DNDS_GLOBAL __global__
#    define DNDS_CONSTANT __constant__
#else
#    define DNDS_DEVICE_CALLABLE
#    define DNDS_DEVICE
#    define DNDS_HOST
#    define DNDS_GLOBAL
#    define DNDS_CONSTANT
#endif

// NOLINTBEGIN(bugprone-macro-parentheses)
// Rationale: T and T_Self are type names used in constructor / assignment
// operator signatures; parenthesizing a type in a parameter list is not
// valid C++.
#define DNDS_DEVICE_TRIVIAL_COPY_DEFINE(T, T_Self)               \
    DNDS_DEVICE_CALLABLE T() = default;                          \
    DNDS_DEVICE_CALLABLE T(const T_Self &) = default;            \
    DNDS_DEVICE_CALLABLE T(T_Self &&) = default;                 \
    DNDS_DEVICE_CALLABLE T &operator=(const T_Self &) = default; \
    DNDS_DEVICE_CALLABLE T &operator=(T_Self &&) = default;      \
    DNDS_DEVICE_CALLABLE ~T() = default;

#define DNDS_DEVICE_TRIVIAL_COPY_DEFINE_NO_EMPTY_CTOR(T, T_Self) \
    DNDS_DEVICE_CALLABLE T(const T_Self &) = default;            \
    DNDS_DEVICE_CALLABLE T(T_Self &&) = default;                 \
    DNDS_DEVICE_CALLABLE T &operator=(const T_Self &) = default; \
    DNDS_DEVICE_CALLABLE T &operator=(T_Self &&) = default;      \
    DNDS_DEVICE_CALLABLE ~T() = default;
// NOLINTEND(bugprone-macro-parentheses)

#if defined(_MSC_VER)
/// @brief `restrict`-pointer attribute (MSVC spelling).
#    define DNDS_RESTRICT __restrict
/// @brief Force-inline attribute (MSVC spelling).
#    define DNDS_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
/// @brief `restrict`-pointer attribute (GCC/Clang spelling).
#    define DNDS_RESTRICT __restrict__
/// @brief Force-inline attribute (GCC/Clang spelling).
#    define DNDS_FORCEINLINE inline __attribute__((always_inline))
#else
#    define DNDS_RESTRICT
#    define DNDS_FORCEINLINE
#endif

/// Inline a host/device definition in headers and require inlining in CUDA
/// translation units. Reserve this for small accessors and measured call
/// boundaries. Large numerical routines can incur register and code-size costs.
#if defined(__CUDACC__)
#    define DNDS_HD_INLINE DNDS_DEVICE_CALLABLE __forceinline__
#else
#    define DNDS_HD_INLINE DNDS_DEVICE_CALLABLE inline
#endif
