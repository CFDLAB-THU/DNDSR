#include "Physics/StateInput.hpp"
#include "nlohmann/json.hpp"
#include <utility>

namespace DNDS::Physics
{
    StateInput StateInput::Parse(const nlohmann::ordered_json &input)
    {
        if (input.is_array())
            return FromTag("consSensible", input.get<std::vector<real>>());
        DNDS_check_throw_info(input.is_object() && input.size() == 2 && input.contains("type") && input.contains("state"),
                              "state input requires {type,state} or a consSensible array");
        auto type = input.at("type").get<std::string>();
        return FromTag(std::move(type), input.at("state").get<std::vector<real>>());
    }
    nlohmann::ordered_json StateInput::Schema()
    {
        using Json = nlohmann::ordered_json;
        const Json values{{"type", "array"}, {"items", {{"type", "number"}}}, {"minItems", 5}};
        const auto tagged = [](Json types, Json state)
        {
            return Json{{"type", "object"}, {"required", {"type", "state"}}, {"additionalProperties", false}, {"properties", {{"type", {{"enum", types}}}, {"state", state}}}};
        };
        auto velocityPressure = values;
        velocityPressure["minItems"] = 4;
        auto object = tagged({"cons", "consSensible", "primRhoP", "primRhoT", "primTP", "totalPT",
                              "cons_phy", "consSensible_phy", "primRhoP_phy", "primRhoT_phy",
                              "primTP_phy", "totalPT_phy", "primUP", "primUP_phy"},
                             velocityPressure);
        // The partial-config validator selects oneOf by JSON type. Use one
        // object branch for tagged vectors. Parse enforces the same width
        // condition that external JSON Schema consumers evaluate below.
        object["if"] = {{"properties", {{"type", {{"enum", {"primUP", "primUP_phy"}}}}}}};
        object["else"] = {{"properties", {{"state", values}}}};
        return {{"oneOf", Json::array({Json{{"type", "null"}}, values, object})}};
    }
}
