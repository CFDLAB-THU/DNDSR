#include "SizeField.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace DNDS::Geom::Sizing
{
    namespace
    {
        void ValidateSize(double size)
        {
            DNDS_check_throw_info(std::isfinite(size) && size > 0, "requested size must be positive and finite");
        }
        template <int dim>
        void ValidateBox(const AxisAlignedBox<dim> &box)
        {
            for (int axis = 0; axis < dim; ++axis)
                DNDS_check_throw_info(std::isfinite(box.lower[axis]) && std::isfinite(box.upper[axis]) &&
                                          box.lower[axis] <= box.upper[axis],
                                      "invalid size query/region box");
        }
        template <int dim>
        struct ConstantProvider
        {
            SizeEnvelope value;

            SizeEnvelope operator()(const AxisAlignedBox<dim> &query) const
            {
                ValidateBox(query);
                return value;
            }
        };
    }

    template <int dim>
    SizeField<dim> ConstantSize(double size, uint64_t version)
    {
        static_assert(dim == 2 || dim == 3);
        ValidateSize(size);
        return ConstantProvider<dim>{{size, size, version}};
    }

    template <int dim>
    std::optional<SizeEnvelope> ConstantEnvelope(const SizeField<dim> &field)
    {
        if (const auto *provider = field.template target<ConstantProvider<dim>>())
            return provider->value;
        return std::nullopt;
    }

    template <int dim>
    SizeField<dim> BoxSize(AxisAlignedBox<dim> region, double inside, double outside, uint64_t version)
    {
        static_assert(dim == 2 || dim == 3);
        ValidateSize(inside);
        ValidateSize(outside);
        ValidateBox(region);
        return [region, inside, outside, version](const AxisAlignedBox<dim> &query)
        {
            ValidateBox(query);
            bool contained = true;
            for (int axis = 0; axis < dim; ++axis)
                contained = contained && query.lower[axis] >= region.lower[axis] && query.upper[axis] <= region.upper[axis];
            if (contained)
                return SizeEnvelope{inside, inside, version};
            if (!region.Intersects(query))
                return SizeEnvelope{outside, outside, version};
            return SizeEnvelope{std::min(inside, outside), std::max(inside, outside), version};
        };
    }

    template <int dim>
    SizeField<dim> RegionSize(AnalyticRegion region, double inside, double outside, uint64_t version)
    {
        static_assert(dim == 2 || dim == 3);
        ValidateSize(inside);
        ValidateSize(outside);
        DNDS_check_throw_info(region.Dimension() == dim, "region and size field dimensions differ");
        return [region = std::move(region), inside, outside, version](const AxisAlignedBox<dim> &query)
        {
            ValidateBox(query);
            ElementsGeometry::QueryBox box;
            for (int axis = 0; axis < dim; ++axis)
            {
                box.lower[axis] = query.lower[axis];
                box.upper[axis] = query.upper[axis];
            }
            const auto relation = region.Classify(box);
            if (relation == RegionBoxRelation::Inside)
                return SizeEnvelope{inside, inside, version};
            if (relation == RegionBoxRelation::Outside)
                return SizeEnvelope{outside, outside, version};
            return SizeEnvelope{std::min(inside, outside), std::max(inside, outside), version};
        };
    }

    template <int dim>
    SizeField<dim> MinimumSizeField(std::vector<SizeField<dim>> providers, uint64_t version)
    {
        static_assert(dim == 2 || dim == 3);
        DNDS_check_throw_info(!providers.empty(), "minimum size field has no providers");
        double minimum = std::numeric_limits<double>::infinity();
        bool constant = true;
        for (const auto &provider : providers)
        {
            DNDS_check_throw_info(provider, "empty size provider");
            if (const auto value = ConstantEnvelope<dim>(provider))
                minimum = std::min(minimum, value->lower);
            else
                constant = false;
        }
        if (constant)
            return ConstantSize<dim>(minimum, version);
        return [providers = std::move(providers), version](const AxisAlignedBox<dim> &query)
        {
            ValidateBox(query);
            SizeEnvelope result{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), version};
            for (const auto &provider : providers)
            {
                const auto bounds = provider(query);
                ValidateSize(bounds.lower);
                DNDS_check_throw_info(std::isfinite(bounds.upper) && bounds.upper >= bounds.lower, "invalid size provider envelope");
                result.lower = std::min(result.lower, bounds.lower);
                result.upper = std::min(result.upper, bounds.upper);
            }
            return result;
        };
    }

    template SizeField<2> ConstantSize<2>(double, uint64_t);
    template SizeField<3> ConstantSize<3>(double, uint64_t);
    template std::optional<SizeEnvelope> ConstantEnvelope<2>(const SizeField<2> &);
    template std::optional<SizeEnvelope> ConstantEnvelope<3>(const SizeField<3> &);
    template SizeField<2> BoxSize<2>(AxisAlignedBox<2>, double, double, uint64_t);
    template SizeField<3> BoxSize<3>(AxisAlignedBox<3>, double, double, uint64_t);
    template SizeField<2> RegionSize<2>(AnalyticRegion, double, double, uint64_t);
    template SizeField<3> RegionSize<3>(AnalyticRegion, double, double, uint64_t);
    template SizeField<2> MinimumSizeField<2>(std::vector<SizeField<2>>, uint64_t);
    template SizeField<3> MinimumSizeField<3>(std::vector<SizeField<3>>, uint64_t);
}
