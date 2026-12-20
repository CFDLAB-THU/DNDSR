#pragma once
/// @brief Host stream and progress reporting interface.

#include "DNDS/Core/Types.hpp"
#include <iosfwd>
#include <string>

namespace DNDS
{
    /// @brief Shared output stream: where `DNDS::log()` writes progress / diagnostics.
    /// @details Defaults to `std::cout` when #useCout is true; otherwise refers
    /// to the file/stream installed via #setLogStream.
    extern ssp<std::ostream> logStream;

    /// @brief Whether `DNDS::log()` is currently routed to `std::cout`.
    extern bool useCout;

    /// @brief Return the current DNDSR log stream (either `std::cout` or the installed file).
    std::ostream &log();

    /// @brief Heuristic detection of whether `ostream` is attached to a terminal.
    bool ostreamIsTTY(std::ostream &ostream);

    /// @brief Convenience: #ostreamIsTTY applied to the current #log() stream.
    bool logIsTTY();

    /// @brief Redirect `log()` output to a user-supplied stream. Ownership is shared.
    void setLogStream(ssp<std::ostream> nstream);

    /// @brief Redirect `log()` to a file at @p path while duplicating output to `std::cout`.
    void setLogFile(const std::string &path);

    /// @brief Restore the default `std::cout` routing for `log()`.
    void setLogStreamCout();

    /// @brief Terminal width in columns (falls back to a fixed default when not a TTY).
    int get_terminal_width();

    /// @brief Render a textual progress bar to `os` for `progress` in `[0, 1]`.
    void print_progress(std::ostream &os, double progress);
}
