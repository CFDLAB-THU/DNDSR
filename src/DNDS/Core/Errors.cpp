/// @file Errors.cpp
/// @brief Host failure reporting for the assertion and exception macros.

#include "DNDS/Core/Errors.hpp"

#include <array>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>

namespace DNDS
{
    void assert_false(const char *expr, const char *file, int line)
    {
        std::cerr << getTraceString() << "\n";
        std::cerr << "\033[91m DNDS_assertion failed\033[39m: \"" << expr << "\"  at [  " << file << ":" << line << "  ]" << std::endl;
        std::abort();
    }

    void assert_false_info(const char *expr, const char *file, int line, const std::string &info)
    {
        std::cerr << getTraceString() << "\n";
        std::cerr << "\033[91m DNDS_assertion failed\033[39m: \"" << expr << "\"  at [  " << file << ":" << line << "  ]\n"
                  << info << std::endl;
        std::abort();
    }

    void assert_false_infof(const char *expr, const char *file, int line,
                            const char *info, ...)
    {
        va_list args;
        va_start(args, info);
        std::cerr << getTraceString() << "\n";
        std::cerr << "\033[91m DNDS_assertion failed\033[39m: \"" << expr << "\"  at [  " << file << ":" << line << "  ]\n";
        // Compile-time constant 1024 * 512 = 524288 fits in int32_t;
        // no runtime overflow is possible.
        // NOLINTNEXTLINE(bugprone-implicit-widening-of-multiplication-result)
        std::array<char, 1024 * 512> format_buf{};
        std::vsnprintf(format_buf.data(), format_buf.size(), info, args);
        va_end(args);
        std::cerr << format_buf.data() << std::endl;
        std::abort();
    }

    void ErrorDetail::ThrowCheck(const char *expr, const char *file, int line, const std::string &info, bool report)
    {
        if (report)
            std::cerr << "DNDS solver check at " << file << ":" << line << ": " << info
                      << " [" << expr << "]" << std::endl;
        std::stringstream ss;
        ss << getTraceString() << "\n";
        ss << "\033[91m DNDS_assertion failed\033[39m: \"" << expr << "\"  at [  " << file << ":" << line << "  ]\n"
           << info << std::endl;
        throw std::runtime_error(ss.str());
    }
}
