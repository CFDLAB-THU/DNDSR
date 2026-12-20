#include "TreeOversetRuntime.hpp"
#include "Geom/Cartesian/StaticMesh.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        const DomainSettings &Settings(const SimulationConfig &config, const std::string &name)
        {
            for (const auto &domain : config.Domains())
                if (domain.placement.name == name)
                    return domain.settings;
            DNDS_check_throw_info(false, "missing overset sizing domain " + name);
            return config.Domains().front().settings;
        }

        CartesianRegionSettings Posed(CartesianRegionSettings region, const RigidFrame &frame)
        {
            region.center = frame.WorldPoint(region.center);
            // Sphere orientations are immaterial and use canonical identity axes.
            if (region.kind == "sphere")
                return region;
            for (int j = 0; j < 3; ++j)
            {
                const auto column = frame.WorldVector({region.axes[0][j], region.axes[1][j], region.axes[2][j]});
                for (int i = 0; i < 3; ++i)
                    region.axes[i][j] = column[i];
            }
            return region;
        }
    }

    std::optional<CartesianMeshSettings> PosedBackgroundSizing(const SimulationConfig &config, real time)
    {
        const auto &group = *config.TreeOverset();
        std::optional<CartesianMeshSettings> cart;
        for (const auto &body : group.foreground)
        {
            if (body.sizeRegions.empty() && body.sizingExclusions.empty())
                continue;
            if (!cart)
                cart = Settings(config, group.background).mesh.cartesian;
            const auto &s = Settings(config, body.domain);
            const auto frame = RigidMotion(s.motion, s.mesh.dimension).At(time);
            for (const auto &cap : body.sizeRegions)
                cart->sizeRegions.push_back({Posed(cap.region, frame), cap.size});
            for (const auto &region : body.sizingExclusions)
                cart->sizingExclusions.push_back(Posed(region, frame));
        }
        return cart;
    }

    OversetUpdateRequest ConfiguredOversetUpdate(const SimulationConfig &config, real time, uint64_t version)
    {
        OversetUpdateRequest request;
        auto cart = PosedBackgroundSizing(config, time);
        if (!cart)
            return request;
        auto &size = request.size.emplace();
        size.version = version;
        size.backgroundCap = cart->baseSize;
        size.settings.minimumSide = std::max(cart->minimumSide, std::ldexp(cart->side, -cart->maximumLevel));
        size.settings.maximumLevel = cart->maximumLevel;
        size.settings.balanceRoundLimit = cart->maximumLevel + 1;
        size.settings.balanceMode = Geom::Cartesian::StaticBalance(*cart);
        if (Settings(config, config.TreeOverset()->background).mesh.dimension == 2)
            size.field = Geom::Cartesian::RegionalSizing<2>(*cart, version);
        else
            size.field = Geom::Cartesian::RegionalSizing<3>(*cart, version);
        return request;
    }
}
