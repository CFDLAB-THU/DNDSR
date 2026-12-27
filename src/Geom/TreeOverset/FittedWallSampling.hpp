#pragma once

#include "Geom/Geometry/WallDistanceSampling.hpp"
#include "ForegroundSnapshot.hpp"
#include "SpatialOverlay.hpp"

namespace DNDS::Geom::TreeOverset
{
    enum class NumericalWallSet : uint8_t
    {
        Empty,
        Competition,
        Separate
    };

    /// Freeze a local FG to BG sampler on the activated geometry. This uses
    /// all material support, including inactive foreground cells. Only a
    /// distinct no-slip field requires an extra sparse value exchange.
    template <int dim>
    std::shared_ptr<WallDistanceSampling> PrepareWallSampling(
        SpatialOverlay<dim> overlay, const std::vector<std::optional<ForegroundSnapshot>> &snapshots,
        std::vector<NumericalWallSet> selection, std::vector<ElementsGeometry::RigidPose> poses)
    {
        const auto &context = overlay.Tree().Context();
        const bool separate = std::find(selection.begin(), selection.end(), NumericalWallSet::Separate) != selection.end();
        using Rows = std::vector<std::array<real, 16>>;
        auto data = std::make_shared<Rows>();
        context->Preflight(selection.size() == snapshots.size() && selection.size() == poses.size(),
                           "inconsistent fitted material descriptors");
        if (separate)
        {
            Runtime::Array<real> own;
            context->LocalStage([&]
                                {
                own = Runtime::Array<real>(Runtime::RowLayout::Dense(overlay.Owned().size(),16));
                auto write = own.Write();
                std::vector<size_t> next(selection.size());
                for (size_t i = 0; i < overlay.Owned().size(); ++i)
                {
                    const auto &cell = overlay.Owned()[i];
                    auto dst = write.View().Row(i);
                    std::fill_n(dst,16,0.);
                    if (cell.role != MaterialRole::Foreground || selection.at(cell.body) != NumericalWallSet::Separate)
                        continue;
                    const auto &snapshot = snapshots.at(cell.body).value();
                    const auto row = next[cell.body]++;
                    DNDS_check_throw_info(snapshot.cells.at(row).persistentId == cell.persistentId,
                                          "wrong FG material order for the numerical wall field");
                    const auto &values = snapshot.numericalDistance.at(row);
                    std::copy(values.begin(),values.end(),dst);
                } });
            const Runtime::PayloadPlan payload(overlay.SourceToGeometry(), own.Layout(), Runtime::ElementSchema::Arithmetic<real>());
            Runtime::Array<real> remote(payload.DestinationLayout());
            auto binding = payload.Bind(own, remote);
            binding.Begin().Wait();
            context->LocalStage([&]
                                {
                data->resize(remote.RowCount());
                const auto read = remote.Read();
                for (size_t i = 0; i < data->size(); ++i)
                    std::copy_n(read.View().Row(i),16,(*data)[i].data()); });
        }
        auto result = std::make_shared<WallDistanceSampling>();
        auto support = std::make_shared<decltype(overlay.ReadLeafSupport())>(overlay.ReadLeafSupport());
        result->sample = [overlay = std::move(overlay), data, support, poses = std::move(poses),
                          selection = std::move(selection)](index leaf, const tPoint &point)
        {
            std::optional<real> minimum;
            for (auto entry : support->View()[leaf])
            {
                const auto &incidence = overlay.Support()[entry];
                const auto &cell = incidence.material;
                if (cell.role != MaterialRole::Foreground || selection[cell.body] == NumericalWallSet::Empty)
                    continue;
                const auto located = ElementsGeometry::PosedGeometryView(cell.Geometry(), poses[cell.body]).PointCell(point);
                DNDS_check_throw_info(located.status != ElementsGeometry::QueryStatus::Uncertain,
                                      "unresolved fitted distance on background leaf " + std::to_string(leaf));
                if (!located.Contained())
                    continue;
                const auto separate = selection[cell.body] == NumericalWallSet::Separate;
                const auto *values = separate ? data->at(incidence.geometryRow).data() : cell.distance.data();
                const auto *errors = separate ? values + 8 : cell.nodalError.data();
                real nominal = 0;
                ElementsGeometry::InterpolateScalar(located, values, errors, located.count, cell.interpolationError, &nominal);
                DNDS_check_throw_info(std::isfinite(nominal) && nominal >= 0, "invalid fitted wall interpolation");
                minimum = minimum ? std::min(*minimum, nominal) : nominal;
            }
            return minimum;
        };
        return result;
    }
}
