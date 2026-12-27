#include "ImmersedWall.hpp"
#include "FiniteVolume.hpp"
#include "Cauchy/Boundary/ShiftedWall.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "DNDS/Core/OMP.hpp"
#include <mutex>
#include <unordered_map>

namespace DNDS::Cauchy
{
    struct ImmersedWall::ProjectionCache
    {
        // Visibility depends on the fluid owner, including the owner-foot
        // fallback. Key exact operands so that distinct quadrature rules
        // and face center evaluations cannot alias by face ID or tolerance.
        using Key = std::pair<int, std::array<real, 7>>;
        struct Hash
        {
            size_t operator()(const Key &key) const
            {
                size_t hash = std::hash<int>{}(key.first);
                for (const real x : key.second)
                    hash ^= std::hash<real>{}(x) + size_t(0x9e3779b9u) + (hash << 6) + (hash >> 2);
                return hash;
            }
        };
        struct Shard
        {
            std::mutex mutex;
            std::unordered_map<Key, CFV::ImmersedSample, Hash> sites;
            size_t reused = 0;
        };
        std::array<Shard, 64> shards;

        CFV::ImmersedSample Project(const Geom::Cartesian::StationaryWallSupport &wall, int zone,
                                    const Geom::tPoint &point, const Geom::tPoint &owner, real h)
        {
            const Key key{zone, {point[0], point[1], point[2], owner[0], owner[1], owner[2], h}};
            auto &shard = shards[Hash{}(key) % shards.size()];
            std::lock_guard<std::mutex> guard(shard.mutex);
            if (auto it = shard.sites.find(key); it != shard.sites.end())
            {
                ++shard.reused;
                return it->second;
            }
            const auto site = wall.Project(point, 2 * h, owner);
            return shard.sites.emplace(key, CFV::ImmersedSample{site.point, site.normal}).first->second;
        }
    };

    std::pair<size_t, size_t> ImmersedWall::ProjectionPreparation::Counts() const
    {
        std::pair<size_t, size_t> result{};
        if (cache)
            for (auto &shard : cache->shards)
            {
                std::lock_guard<std::mutex> guard(shard.mutex);
                result.first += shard.sites.size();
                result.second += shard.reused;
            }
        return result;
    }

    ImmersedWall::ProjectionPreparation ImmersedWall::PrepareConstraints(const PreparedDomainGeometry &geometry,
                                                                         const DomainSettings &settings)
    {
        const auto wall = geometry.Immersed();
        DNDS_check_throw_info(wall && settings.immersedWall.Reconstructed() && settings.immersedWall.Stationary(),
                              "stationary wall projection needs matching stationary geometry");
        auto result = std::make_shared<CFV::ImmersedConstraints>();
        result->multiplier = settings.immersedWall.wallPenalty;
        result->absoluteCutoff = settings.immersedWall.absoluteCutoff;
        const bool gas = settings.equation.system == "compressible";
        result->gamma = gas ? settings.equation.gamma : 0;
        std::map<int, std::pair<Geom::tPoint, real>> balls;
        for (const auto &body : wall->bodies)
        {
            const int zone = body.surface.Zone();
            const auto &bc = settings.boundaries.at(std::to_string(zone));
            auto &physical = result->zones[zone];
            if (bc.kind == "slipWall")
                physical.law = CFV::ImmersedLaw::Slip;
            else if (gas && bc.thermal == "isothermal")
            {
                physical.law = CFV::ImmersedLaw::Isothermal;
                physical.gasConstantTimesTemperature = settings.equation.gasConstant * bc.temperature;
                DNDS_check_throw_info(physical.gasConstantTimesTemperature > 0, "invalid isothermal immersed temperature");
            }
            if (!wall->stationary)
                balls.emplace(zone, body.surface.BoundingBall({}));
        }
        auto cache = wall->stationary ? std::make_shared<ProjectionCache>() : nullptr;
        // Metrics can outlive this setup call. Keep only the projection
        // policy there. Setup owns the temporary cache until all consumers finish.
        result->project = [wall, cache = std::weak_ptr<ProjectionCache>(cache), balls = std::move(balls)](int zone, const Geom::tPoint &x,
                                                                                                          const Geom::tPoint &owner, real h) -> CFV::ImmersedSample
        {
            if (wall->stationary)
            {
                if (const auto prepared = cache.lock())
                    return prepared->Project(*wall->stationary, zone, x, owner, h);
                const auto b = wall->stationary->Project(x, 2 * h, owner);
                return {b.point, b.normal};
            }
            const auto &[center, radius] = balls.at(zone);
            const auto length = (x - center).norm();
            DNDS_check_throw_info(length > 0 && std::abs(length - radius) <= 2 * h, "unresolved analytical immersed sample");
            Geom::tPoint normal = (x - center) / length;
            // A nearly grazing owner can be outside the sphere but behind
            // the tangent at the radial foot of F. Its own radial foot is
            // visible by construction and is still within the local band.
            if (normal.dot(owner - center) <= radius)
                normal = (owner - center).normalized();
            const Geom::tPoint point = center + normal * radius;
            DNDS_check_throw_info(normal.dot(owner - point) > 0 && (x - point).norm() <= 2 * h,
                                  "unresolved analytical wall projection, refine the wall band");
            return {point, normal};
        };
        return {std::move(result), std::move(cache)};
    }

    ImmersedWall::Array ImmersedWall::PrepareFaceSites(const FiniteVolume &volume, const CFV::ImmersedConstraints &constraints, bool centers)
    {
        const auto &geometry = volume.PreparedGeometry();
        const auto &settings = volume.Settings();
        const bool modal = settings.numerics.reconstruction == "variational";
        Array result;
        volume.Metrics().Communication()->LocalStage([&]
                                                     {
            const auto rows = modal && !centers ? volume.BoundaryPoints() : volume.BoundaryFaces();
            result = Array(Runtime::RowLayout::Dense(rows.size(),ShiftedWall::Width));
            result.SetName("Cauchy/IBM/shiftedFaceSites", DNDS_ALLOCATION_SITE());
            const int dim = geometry.Dimension();
            auto output = result.Write();
            geometry.VisitSource([&](const auto &source){
                if constexpr (!std::is_same_v<std::decay_t<decltype(source)>,ssp<Geom::UnstructuredMesh>>)
                {
                    const auto read = source.space.Mesh().AcquireRead();
                    const auto mesh = read.HostView();
                    Geom::tGPoint axes = Geom::tGPoint::Identity();
                    for (int i=0;i<dim;++i)
                        for (int j=0;j<dim;++j) axes(i,j)=mesh.root.axes[i][j];
                    const auto basis = CFV::Math::MakeCartesianTaylorBasis(dim,modal ? settings.numerics.cfv.maxOrder : 1,axes);
                    const auto view = output.View();
                    OMP::ForSetupRows(0, index(rows.size()), [&](index i)
                                      {
                        const auto &row = rows[size_t(i)];
                        auto out = view.Row(i);
                        std::fill_n(out,ShiftedWall::Width,0.);
                        out[ShiftedWall::Law] = -1;
                        const auto found = constraints.zones.find(row.zone);
                        if (found==constraints.zones.end()) return;
                        const auto &bc = found->second;
                        const auto leaf = source.numbering->CellToLeaf(row.cell);
                        const auto x = mesh.CellCenter(leaf);
                        const real h = mesh.CellSide(leaf);
                        Geom::tPoint center = Geom::tPoint::Zero();
                        std::copy_n(x.begin(),dim,center.data());
                        const auto sample = constraints.project(row.zone,Geom::tPointConstMap(row.point.data()),center,h);
                        out[ShiftedWall::Law] = int(bc.law);
                        out[ShiftedWall::Gamma] = constraints.gamma;
                        out[ShiftedWall::RT] = bc.gasConstantTimesTemperature;
                        std::copy_n(sample.normal.data(),3,out+ShiftedWall::Normal);
                        const auto &b = sample.point;
                        if (modal)
                        {
                            const auto p = basis.Point<false>({b.x(),b.y(),b.z()},{center.x(),center.y(),center.z()},.5*h);
                            for (int m=0;m<basis.basis.size-1;++m)
                                out[ShiftedWall::Basis+m] = basis.ReconstructionDerivative<false>(0,m,p);
                        }
                        else
                            for (int a=0;a<dim;++a) out[ShiftedWall::Basis+a] = b[a]-center[a];
                    });
                }
            }); });
        return result;
    }
}
