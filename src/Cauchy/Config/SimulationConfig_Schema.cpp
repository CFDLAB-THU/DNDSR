#include "Cauchy/Config/SimulationConfig.hpp"

namespace DNDS::Cauchy
{
    Json SimulationConfig::InputSchema()
    {
        const auto inputDomainSchema = [](const char *description)
        {
            auto schema = DomainSettings::schema(description);
            // The standalone C++ API keeps its checked library default.
            schema.at("properties").at("implicit").at("properties").at("collectiveChecks").at("default") = false;
            auto &numerics = schema.at("properties").at("numerics").at("properties");
            numerics.at("cfv").at("properties").at("boundaryDerivativeWeights").at("default") = NumericsSettings{}.cfv.boundaryDerivativeWeights;
            auto &fields = numerics.at("riemann").at("properties");
            for (const auto &[legacy, current] : RiemannSettings::pressureInputAliases)
            {
                Json alias = std::string_view(legacy) == "pressureLLFBlend"
                                 ? Json{{"type", "boolean"}, {"default", false}}
                                 : fields.at(current);
                alias["description"] = std::string("Deprecated alias for ") + current;
                fields[legacy] = std::move(alias);
            }
            return schema;
        };
        const Json domain{{"type", "object"},
                          {"additionalProperties", false},
                          {"required", {"name"}},
                          {"properties",
                           {{"name", {{"type", "string"}, {"description", "Unique domain name"}}},
                            {"ranks", {{"type", "array"}, {"items", {{"type", "integer"}}}, {"minItems", 1}}},
                            {"profiles", {{"type", "array"}, {"items", {{"type", "string"}}}}},
                            {"overrides", inputDomainSchema("Per-domain settings patch")}}}};
        Json schema{{"$schema", "http://json-schema.org/draft-07/schema#"},
                    {"title", "DNDSR Cauchy simulation input"},
                    {"type", "object"},
                    {"additionalProperties", false},
                    {"properties",
                     {{"$schema", {{"type", "string"}, {"description", "JSON Schema reference for editors"}}},
                      {"schemaVersion", {{"type", "integer"}, {"enum", {1}}, {"default", 1}}},
                      {"treeOverset", TreeOversetSettings::schema("Static CPU volume coupling")},
                      {"linearCoupling", {{"type", "string"}, {"enum", {"auto", "perDomain", "rankLocal"}}, {"default", "auto"}, {"description", "Implicit domains share the linear solver and polynomial cycle schedule. Auto selects rankLocal for supported connected systems and perDomain for separate matrices."}}},
                      {"profiles", {{"type", "object"}, {"additionalProperties", inputDomainSchema("Named settings patch")}}},
                      {"defaults", inputDomainSchema("Root domain-settings patch")},
                      {"domains", {{"type", "array"}, {"items", domain}, {"minItems", 1}}},
                      {"time", TimeSettings::schema("Physical-time settings patch")},
                      {"output", OutputSettings::schema("Output settings patch")},
                      {"restart", RestartSettings::schema("Checkpoint configuration selection")},
                      {"interfaces", {{"type", "array"}, {"items", InterfaceSettings::schema("Directed interface patch")}}}}}};
        return schema;
    }

}
