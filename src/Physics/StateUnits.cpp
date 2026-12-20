#include "Physics/StateInput.hpp"
#include <algorithm>
#include <utility>

namespace DNDS::Physics
{
    StateInput StateInput::FromTag(std::string type, std::vector<real> fields)
    {
        StateInput result{Form::Sensible, false, {}};
        if (type.size() > 4 && type.substr(type.size() - 4) == "_phy")
        {
            result.physical = true;
            type.resize(type.size() - 4);
        }
        if (type == "cons")
            result.form = Form::Conservative;
        else if (type == "consSensible")
            result.form = Form::Sensible;
        else if (type == "primRhoP")
            result.form = Form::RhoP;
        else if (type == "primRhoT")
            result.form = Form::RhoT;
        else if (type == "primTP")
            result.form = Form::TP;
        else if (type == "totalPT")
            result.form = Form::TotalPT;
        else if (type == "primUP")
            result.form = Form::VelocityPressure;
        else
            DNDS_check_throw_info(false, "unsupported physical state type: " + type);
        DNDS_check_throw_info(fields.size() >= (result.form == Form::VelocityPressure ? 4u : 5u) &&
                                  std::all_of(fields.begin(), fields.end(), [](real v)
                                              { return std::isfinite(v); }),
                              "physical state requires finite values and a complete flow block");
        result.values = std::move(fields);
        return result;
    }
    void StateInput::ToCodeUnits(const ReferenceScales &scales, const std::vector<real> &scalarScales)
    {
        scales.Validate();
        const index flowWidth = form == Form::VelocityPressure ? 4 : 5;
        DNDS_check_throw_info(index(values.size()) == flowWidth + index(scalarScales.size()), "state input component count differs from equation");
        if (!physical)
            return;
        const bool conservative = form == Form::Conservative || form == Form::Sensible;
        if (form == Form::VelocityPressure)
        {
            for (int d = 0; d < 3; ++d)
                values[d] /= scales.U0;
            values[3] /= scales.Pressure();
        }
        else if (form == Form::TotalPT)
        {
            values[0] /= scales.Pressure();
            values[1] /= scales.T0;
            // Direction is dimensionless. Its magnitude is not a speed.
        }
        else
        {
            values[0] /= form == Form::TP ? scales.T0 : scales.rho0;
            for (int d = 1; d <= 3; ++d)
                values[d] /= conservative ? scales.Momentum() : scales.U0;
            values[4] /= form == Form::RhoT ? scales.T0 : scales.Pressure();
        }
        for (index j = 0; j < index(scalarScales.size()); ++j)
        {
            DNDS_check_throw_info(std::isfinite(scalarScales[j]) && scalarScales[j] > 0, "invalid scalar input unit scale");
            values[flowWidth + j] /= scalarScales[j] * (conservative ? scales.rho0 : 1);
        }
        physical = false;
    }
    void StateInput::ToPhysicalUnits(const ReferenceScales &scales, const std::vector<real> &scalarScales)
    {
        scales.Validate();
        DNDS_check_throw_info(values.size() == (form == Form::VelocityPressure ? 4 : 5) + scalarScales.size(),
                              "state input component count differs from equation");
        if (physical)
            return;
        // Use the same factors as input conversion, without duplicating the
        // dimensional policy for each form and appended equation component.
        StateInput factors{form, true, std::vector<real>(values.size(), 1)};
        factors.ToCodeUnits(scales, scalarScales);
        for (index j = 0; j < index(values.size()); ++j)
            values[j] /= factors.values[j];
        physical = true;
    }
}
