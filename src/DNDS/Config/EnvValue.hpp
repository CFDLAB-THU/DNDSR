#pragma once

#include <string>

/// Typed conversion only. EnvReader owns lookup, caching and MPI logging.
/// Preserve the std::stoi/std::stod prefix and out-of-range behavior.
namespace DNDS::EnvValue
{
    int Integer(const std::string &s, int defaultValue);
    double Double(const std::string &s, double defaultValue);
    bool Boolean(const std::string &s, bool defaultValue);
}
