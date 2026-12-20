#include "DNDS/Config/JsonPointer.hpp"

namespace DNDS::Config::JsonPointer
{
    std::string EscapeToken(std::string_view key)
    {
        std::string result;
        for (char c : key)
        {
            if (c == '~')
                result += "~0";
            else if (c == '/')
                result += "~1";
            else
                result += c;
        }
        return result;
    }

    std::string DisplayPath(const std::string &path)
    {
        return path.empty() ? std::string("/") : path;
    }

    bool Under(std::string_view path, std::string_view parent)
    {
        return path == parent ||
               (path.size() > parent.size() && path[parent.size()] == '/' && path.substr(0, parent.size()) == parent);
    }
}
