#include "DNDS/Config/EnvValue.hpp"
#include <cctype>

namespace DNDS::EnvValue
{
    int Integer(const std::string &s, int defaultValue)
    {
        try
        {
            return std::stoi(s);
        }
        catch (...)
        {
            return defaultValue;
        }
    }

    double Double(const std::string &s, double defaultValue)
    {
        try
        {
            return std::stod(s);
        }
        catch (...)
        {
            return defaultValue;
        }
    }

    bool Boolean(const std::string &s, bool defaultValue)
    {
        if (s.empty())
            return defaultValue;
        std::string lower;
        lower.reserve(s.size());
        for (auto c : s)
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        if (lower == "1" || lower == "true" || lower == "yes" || lower == "on")
            return true;
        if (lower == "0" || lower == "false" || lower == "no" || lower == "off")
            return false;
        // Unrecognized → return caller's default, not hardcoded false
        return defaultValue;
    }
}
