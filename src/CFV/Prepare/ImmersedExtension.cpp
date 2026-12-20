#include "ImmersedExtension.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <Eigen/SVD>
#include <map>

namespace DNDS::CFV
{
    namespace
    {
        namespace R = Runtime;
        namespace C = Geom::Cartesian;
        using Geom::tPoint;
        using Matrix = Eigen::MatrixXd;

        struct Candidate
        {
            index slot;
            tPoint center;
            real side;
        };

        struct Weight
        {
            index slot;
            real value, laplacian, pressure, wallPressure, distance;
            tPoint gradient = tPoint::Zero();
        };

        struct Fit
        {
            ImmersedSite site;
            std::vector<Weight> support;
        };

        // Isotropic boxes have covariance h^2 I / 12 even in a rotated
        // root. The velocity constant is prescribed at the intercept.
        Eigen::VectorXd Moments(int dim, const tPoint &q, real side)
        {
            Eigen::VectorXd row(dim + dim * (dim + 1) / 2);
            int j = 2 * dim;
            for (int d = 0; d < dim; ++d)
            {
                row[d] = q[d];
                row[dim + d] = q[d] * q[d] + side * side / 12;
                for (int k = 0; k < d; ++k)
                    row[j++] = q[d] * q[k];
            }
            return row;
        }

        Matrix Inverse(Matrix a, const Eigen::VectorXd &weights, ImmersedFitCounters &stats)
        {
            a = weights.asDiagonal() * a;
            Eigen::JacobiSVD<Matrix> svd(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const auto &s = svd.singularValues();
            DNDS_check_throw_info(svd.info() == Eigen::Success && s[0] > 0 && s[s.size() - 1] > 1e-7 * s[0],
                                  "ill-conditioned immersed extension support");
            stats.worstCondition = std::max(stats.worstCondition, s[0] / s[s.size() - 1]);
            return svd.matrixV() * s.cwiseInverse().asDiagonal() * svd.matrixU().transpose() * weights.asDiagonal();
        }

        Fit FitSite(int dim, const ImmersedSite &site, std::vector<Candidate> &donors, ImmersedFitCounters &stats)
        {
            const auto &b = site.wall.point;
            const auto &n = site.wall.normal;
            const real h = site.scale;
            // Deterministic physical order, independent of rank or SFC.
            std::sort(donors.begin(), donors.end(), [&](const auto &l, const auto &r)
                      {
                const real dl = (l.center - b).squaredNorm(), dr = (r.center - b).squaredNorm();
                if (dl != dr) return dl < dr;
                for (int d = 0; d < dim; ++d)
                    if (l.center[d] != r.center[d]) return l.center[d] < r.center[d];
                return l.side < r.side; });
            const int terms = dim + dim * (dim + 1) / 2;
            const int count = int(std::min(donors.size(), size_t(dim == 2 ? 20 : 40)));
            DNDS_check_throw_info(count >= terms, "insufficient independent same-side immersed donors");
            const tPoint t1 = dim == 2 ? tPoint(-n.y(), n.x(), 0) : tPoint(n.unitOrthogonal());
            const tPoint t2 = n.cross(t1);
            Matrix v(count, terms), p(count, dim);
            Eigen::VectorXd weights(count);
            for (int i = 0; i < count; ++i)
            {
                const tPoint q = (donors[i].center - b) / h;
                weights[i] = 1 / (.5 + q.squaredNorm());
                v.row(i) = Moments(dim, q, donors[i].side / h).transpose();
                p(i, 0) = 1;
                p(i, 1) = t1.dot(q);
                if (dim == 3)
                    p(i, 2) = t2.dot(q);
            }
            const Matrix uFit = Inverse(v, weights, stats), pFit = Inverse(p, weights, stats);
            const tPoint target = (site.target - b) / h;
            const auto m = Moments(dim, target, site.targetSide / h);
            const Eigen::RowVectorXd u = m.transpose() * uFit;
            Eigen::RowVectorXd pressure = pFit.row(0) + t1.dot(target) * pFit.row(1);
            if (dim == 3)
                pressure += t2.dot(target) * pFit.row(2);
            const real amplification = std::max(u.cwiseAbs().sum(), pressure.cwiseAbs().sum());
            DNDS_check_throw_info(std::isfinite(amplification) && amplification < 32, "unsafe immersed extrapolation");
            stats.maximumAmplification = std::max(stats.maximumAmplification, amplification);
            Fit fit{site, {}};
            for (int i = 0; i < count; ++i)
            {
                Weight w{donors[i].slot, u[i], 0, pressure[i], pFit(0, i), n.dot(donors[i].center - b)};
                for (int d = 0; d < dim; ++d)
                {
                    w.gradient[d] = uFit(d, i) / h;
                    w.laplacian += 2 * uFit(dim + d, i) / (h * h);
                }
                fit.support.push_back(w);
            }
            return fit;
        }

        R::Array<uint8_t> FetchActivity(const R::RowTransferPlan &route, const std::vector<uint8_t> &flags)
        {
            const auto input = R::BuildArrayRows<uint8_t>(flags.size(), [](size_t)
                                                          { return size_t(1); }, [&](size_t i, auto row)
                                                          { row[0] = flags[i]; }, 1);
            const R::PayloadPlan plan(route, input.Layout(), R::ElementSchema::Arithmetic<uint8_t>());
            R::Array<uint8_t> dest(plan.DestinationLayout());
            auto binding = plan.Bind(input, dest);
            binding.Begin().Wait();
            return dest;
        }
    }

    struct ImmersedExtension::Data
    {
        std::shared_ptr<R::CommunicationContext> context;
        std::vector<Fit> fits;
        ImmersedFitCounters stats;
        std::optional<R::PayloadPlan> plan;
    };

    template <int dim>
    ImmersedExtension ImmersedExtension::Prepare(const C::CartesianCellSpace<dim> &space,
                                                 const C::CellActivity &active,
                                                 const std::vector<ImmersedSite> &sites)
    {
        const auto &tree = space.Mesh().Topology();
        const auto &context = tree.Context();
        const C::RootQueryGeometry<dim> root(space.Mesh().Root(), tree.Topology().Height());
        auto data = std::make_shared<Data>();
        data->context = context;
        data->stats.sites = index(sites.size());
        std::vector<Geom::DyadicTree::LatticeBox<dim>> boxes;
        context->LocalStage([&]
                            {
            active.ValidateFor(space.Cells());
            DNDS_check_throw_info(active.GetDevice() == R::Device::Host(), "immersed extension requires host activity");
            for (const auto &site : sites)
            {
                const auto &b = site.wall.point;
                const auto &n = site.wall.normal;
                const real h = site.scale;
                DNDS_check_throw_info(std::isfinite(h) && h > 0 && site.targetSide >= 0 && site.targetSide <= 2 * h &&
                    (site.target - b).norm() <= 2 * h && std::abs(n.norm() - 1) < 1e-10 &&
                    site.velocity.allFinite() && site.acceleration.allFinite() &&
                    (dim == 3 || (b.z() == 0 && n.z() == 0 && site.target.z() == 0)), "invalid immersed extension site");
                tPoint range = tPoint::Constant(SupportRadius * h);
                if (dim == 2) range.z() = 0;
                const auto box = root.LatticeEnclosure({b - range, b + range});
                DNDS_check_throw_info(box, "immersed support outside Cartesian root");
                boxes.push_back(*box);
            } });
        const auto hits = tree.IntersectBoxes(boxes);
        std::vector<R::RowRequest> requests;
        std::vector<std::vector<Candidate>> candidates(sites.size());
        context->LocalStage([&]
                            {
            tree.ValidateFor(hits);
            const auto read = hits.leaves.Read();
            std::map<std::pair<int, index>, index> unique;
            for (size_t q = 0; q < sites.size(); ++q)
            {
                const auto &site = sites[q];
                for (const auto &hit : read.View()[q])
                {
                    const tPoint x = root.Sample(hit.key, 1u << dim);
                    const tPoint delta = x - site.wall.point;
                    if (site.wall.normal.dot(delta) <= .01 * site.scale || delta.norm() > SupportRadius * site.scale)
                        continue;
                    const auto [it, inserted] = unique.try_emplace({hit.owner, hit.local}, index(requests.size()));
                    if (inserted) requests.push_back({hit.owner, hit.local, it->second});
                    candidates[q].push_back({it->second, x, std::ldexp(space.Mesh().Root().side, -int(hit.key.level))});
                }
            } });
        const R::RowTransferPlan lookup(context, tree.OwnedCount(), index(requests.size()), requests);
        const auto flags = FetchActivity(lookup, active.Flags());
        std::vector<R::RowRequest> selected;
        context->LocalStage([&]
                            {
            const auto read = flags.Read();
            std::vector<index> slots(requests.size(), -1);
            for (size_t q = 0; q < sites.size(); ++q)
            {
                auto &donors = candidates[q];
                donors.erase(std::remove_if(donors.begin(), donors.end(), [&](const auto &d) { return !read.View()(d.slot, 0); }), donors.end());
                auto fit = FitSite(dim, sites[q], donors, data->stats);
                for (auto &w : fit.support)
                {
                    auto &slot = slots[w.slot];
                    if (slot < 0)
                    {
                        slot = index(selected.size());
                        auto request = requests[w.slot];
                        request.destinationRow = slot;
                        selected.push_back(request);
                        data->stats.remoteDonors += request.sourceRank != tree.Rank();
                    }
                    w.slot = slot;
                }
                data->fits.push_back(std::move(fit));
            }
            data->stats.uniqueDonors = index(selected.size()); });
        const R::RowTransferPlan route(context, tree.OwnedCount(), index(selected.size()), selected);
        data->plan.emplace(route, R::RowLayout::Dense(tree.OwnedCount(), 4), R::ElementSchema::Arithmetic<real>());
        return ImmersedExtension(std::move(data));
    }

    const ImmersedFitCounters &ImmersedExtension::Counters() const { return _data->stats; }

    std::vector<ImmersedValue> ImmersedExtension::Apply(const R::Array<real> &owned, real viscosity) const
    {
        const auto &plan = *_data->plan;
        R::Array<real> values(plan.DestinationLayout());
        auto binding = plan.Bind(owned, values);
        binding.Begin().Wait();
        std::vector<ImmersedValue> output(_data->fits.size());
        _data->context->LocalStage([&]
                                   {
            DNDS_check_throw_info(std::isfinite(viscosity) && viscosity >= 0, "invalid immersed kinematic viscosity");
            const auto read = values.Read();
            const auto q = read.View();
            for (size_t i = 0; i < output.size(); ++i)
            {
                const auto &fit = _data->fits[i];
                const auto &site = fit.site;
                auto &v = output[i];
                v.velocity = site.velocity;
                for (const auto &w : fit.support)
                {
                    const tPoint delta = tPoint(q(w.slot, 0), q(w.slot, 1), q(w.slot, 2)) - site.velocity;
                    v.velocity += w.value * delta;
                    v.laplacian += w.laplacian * delta;
                    v.wallGradient.noalias() += delta * w.gradient.transpose();
                }
                // Tangential/constant pressure modes are fitted after
                // removing the known normal momentum contribution.
                const real normal = site.wall.normal.dot(viscosity * v.laplacian - site.acceleration);
                const real datum = q(fit.support.front().slot, 3);
                v.pressure = datum + normal * site.wall.normal.dot(site.target - site.wall.point);
                v.wallPressure = datum;
                for (const auto &w : fit.support)
                {
                    const real delta = q(w.slot, 3) - datum - normal * w.distance;
                    v.pressure += w.pressure * delta;
                    v.wallPressure += w.wallPressure * delta;
                }
                DNDS_check_throw_info(v.velocity.allFinite() && v.wallGradient.allFinite() && v.laplacian.allFinite() &&
                                      std::isfinite(v.pressure) && std::isfinite(v.wallPressure), "invalid immersed donor state");
            } });
        return output;
    }

    std::vector<tPoint> ImmersedExtension::ApplyMomentumRate(const R::Array<real> &ownedRate,
                                                             const std::vector<ImmersedValue> &state) const
    {
        const auto &plan = *_data->plan;
        R::Array<real> values(plan.DestinationLayout());
        auto binding = plan.Bind(ownedRate, values);
        binding.Begin().Wait();
        std::vector<tPoint> output(_data->fits.size());
        _data->context->LocalStage([&]
                                   {
            DNDS_check_throw_info(output.size() == state.size(), "immersed rate and state site counts differ");
            const auto read = values.Read();
            const auto q = read.View();
            for (size_t i = 0; i < output.size(); ++i)
            {
                const auto &fit = _data->fits[i];
                // Differentiate no-slip along the material trajectory,
                // then subtract convection to get the fixed-box rate.
                const tPoint datum = fit.site.acceleration - state[i].wallGradient * fit.site.velocity;
                output[i] = datum;
                for (const auto &w : fit.support)
                    output[i] += w.value * (tPoint(q(w.slot, 0), q(w.slot, 1), q(w.slot, 2)) - datum);
                DNDS_check_throw_info(output[i].allFinite(), "invalid immersed donor rate");
            } });
        return output;
    }

    template ImmersedExtension ImmersedExtension::Prepare(const C::CartesianCellSpace<2> &, const C::CellActivity &, const std::vector<ImmersedSite> &);
    template ImmersedExtension ImmersedExtension::Prepare(const C::CartesianCellSpace<3> &, const C::CellActivity &, const std::vector<ImmersedSite> &);
}
