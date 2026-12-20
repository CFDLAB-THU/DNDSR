#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace DNDS::IndexBounds
{
    // Failure only. Do not enter MPI from an OpenMP setup worker.
    template <class A, class B>
    [[noreturn]] inline void Fail(const char *table, const char *operation, A a, B b, std::uintmax_t limit, int rank) noexcept
    {
        std::fprintf(stderr, "DNDS index overflow in %s (rank ", table);
        if (rank >= 0)
            std::fprintf(stderr, "%d", rank);
        else
        {
            const char *id = std::getenv("OMPI_COMM_WORLD_RANK");
            if (!id)
                id = std::getenv("PMI_RANK");
            if (!id)
                id = std::getenv("SLURM_PROCID");
            std::fprintf(stderr, "%s", id ? id : "local");
        }
        const auto operand = [](auto value)
        {
            if constexpr (std::is_signed_v<decltype(value)>)
                std::fprintf(stderr, "%lld", static_cast<long long>(value));
            else
                std::fprintf(stderr, "%llu", static_cast<unsigned long long>(value));
        };
        std::fputs("): ", stderr);
        operand(a);
        std::fprintf(stderr, " %s ", operation);
        operand(b);
        std::fprintf(stderr, ", maximum representable %llu\n", static_cast<unsigned long long>(limit));
        std::fflush(stderr);
        std::abort();
    }

    /// Setup-side narrowing. A lossless conversion has no runtime guard.
    template <class To, class From>
    constexpr To Cast(From value, const char *table, int rank = -1) noexcept
    {
        static_assert(std::is_integral_v<To> && std::is_integral_v<From>);
        using D = std::numeric_limits<To>;
        if constexpr (std::is_signed_v<From> && (!std::is_signed_v<To> || std::numeric_limits<From>::digits > D::digits))
            if (value < static_cast<From>(D::min()))
                Fail(table, "<", value, D::min(), D::max(), rank);
        if constexpr (std::numeric_limits<From>::digits > D::digits)
            if (value > static_cast<From>(D::max()))
                Fail(table, ">", value, D::max(), D::max(), rank);
        return static_cast<To>(value);
    }

    /// Append nonnegative extents without evaluating an overflowing sum.
    template <class To, class A, class B>
    constexpr To Add(A base, B count, const char *table, int rank = -1) noexcept
    {
        using D = std::numeric_limits<To>;
        const auto a = Cast<std::uintmax_t>(base, table, rank);
        const auto b = Cast<std::uintmax_t>(count, table, rank);
        if constexpr (std::numeric_limits<A>::digits >= D::digits || std::numeric_limits<B>::digits >= D::digits)
            if (b > std::uintmax_t(D::max()) || a > std::uintmax_t(D::max()) - b)
                Fail(table, "+", base, count, D::max(), rank);
        return static_cast<To>(a + b);
    }

    /// Nonnegative element/byte products, including MPI displacement arithmetic.
    template <class To, class A, class B>
    constexpr To Multiply(A extent, B stride, const char *table, int rank = -1) noexcept
    {
        using D = std::numeric_limits<To>;
        const auto a = Cast<std::uintmax_t>(extent, table, rank);
        const auto b = Cast<std::uintmax_t>(stride, table, rank);
        if constexpr (std::numeric_limits<A>::digits + std::numeric_limits<B>::digits > D::digits)
            if (b && a > std::uintmax_t(D::max()) / b)
                Fail(table, "*", extent, stride, D::max(), rank);
        return static_cast<To>(a * b);
    }
}
