#include "TreeOversetRuntime.hpp"
#include "Geom/Cartesian/MaterialSizing.hpp"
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

    template <int dim>
    static void AddRegionalField(Geom::TreeOverset::BackgroundSizeUpdate &size, const CartesianMeshSettings &cart)
    {
        auto configured = Geom::Cartesian::RegionalSizing<dim>(cart, size.version);
        if (size.backgroundCap < cart.baseSize)
            configured = Geom::Cartesian::MinimumSizeField<dim>({configured, Geom::Cartesian::ConstantSize<dim>(size.backgroundCap, size.version)}, size.version);
        if (size.field.index())
        {
            const auto &extra = std::get<Geom::Cartesian::SizeField<dim>>(size.field);
            configured = Geom::Cartesian::MinimumSizeField<dim>({configured, extra}, size.version);
        }
        size.field = std::move(configured);
    }

    std::optional<Geom::TreeOverset::BackgroundSizeUpdate> ResolveOversetSizing(
        const SimulationConfig &config, real time, uint64_t version, const OversetUpdateRequest &extra, bool legacy)
    {
        if (extra.replaceSizing)
            return extra.size;
        const auto &group = *config.TreeOverset();
        const auto &mesh = Settings(config, group.background).mesh;
        auto posed = PosedBackgroundSizing(config, time);
        const bool native = !legacy && group.foregroundSizing;
        if (!native && !posed && !extra.size && mesh.cartesian.meshSizeSources.empty())
            return {};
        const auto &cart = posed ? *posed : mesh.cartesian;
        auto result = extra.size;
        if (!result)
        {
            auto &size = result.emplace();
            size.version = version;
            size.backgroundCap = cart.baseSize;
            size.settings.minimumSide = std::max(cart.minimumSide, std::ldexp(cart.side, -cart.maximumLevel));
            size.settings.maximumLevel = cart.maximumLevel;
            size.settings.balanceRoundLimit = cart.maximumLevel + 1;
            size.settings.balanceMode = Geom::Cartesian::StaticBalance(cart);
            Geom::Cartesian::ConfigureConstruction(size.settings, cart);
        }
        else
        {
            DNDS_check_throw_info(result->foreground.empty(), "complete FG sizing override requires replaceSizing");
            result->backgroundCap = std::min(result->backgroundCap, cart.baseSize);
        }
        if (native)
            for (const auto &body : group.foreground)
                result->foreground.push_back({body.sizeMultiplier, body.sizePadding,
                                              body.sizeField == "diameter" && !body.averageMinPasses ? std::string{} : body.sizeField});
        if (mesh.dimension == 2)
            AddRegionalField<2>(*result, cart);
        else
            AddRegionalField<3>(*result, cart);
        return result;
    }
}
