#pragma once

#include <string>
#include <string_view>

namespace DNDS::Config::JsonPointer
{
    /// Escape a single RFC 6901 reference token before appending it to a path.
    std::string EscapeToken(std::string_view key);

    /// Show the root as a slash in diagnostics only.
    std::string DisplayPath(const std::string &path);

    /// Match a path or its descendants, respecting complete token boundaries.
    bool Under(std::string_view path, std::string_view parent);
}
