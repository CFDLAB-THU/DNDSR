#include "Cauchy/Discretization/FiniteVolumeReconstructionStateInternal.hpp"
#include "Cauchy/Core/FieldMigration.hpp"

namespace DNDS::Cauchy
{
    BoundaryInputs FiniteVolume::TransferBoundaryInputs(const FiniteVolume &source, const BoundaryInputs &input,
                                                        CFV::DerivedDataTransfer &transfer, BoundaryMigrationCache &cache,
                                                        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers) const
    {
        for (const auto &entry : cache)
            if (input.SamePublication(entry.first))
                return entry.second;
        auto result = BuildBoundaryInputs(std::move(workers));
        if (!input.IsPublished())
            return result;
        source.ValidateBoundaryInputs(input, input.Time());
        if (transfer.IsCartesian())
        {
            transfer.Cells().Context()->LocalStage([&]
                                                   {
                DNDS_check_throw_info(PreparedGeometry().IsCartesian() && source.PreparedGeometry().IsCartesian() &&
                    input.InterfaceSources().empty(), "Cartesian redistribution does not support coupled interface payloads");
                const auto noInterfaces = [](const FiniteVolume &owner)
                {
                    for (const auto &point : owner.BoundaryFaces()) if (point.interface) return false;
                    for (const auto &point : owner.BoundaryPoints()) if (point.interface) return false;
                    return true;
                };
                DNDS_check_throw_info(noInterfaces(source) && noInterfaces(*this),
                    "Cartesian redistribution does not support coupled interface receivers"); });
            // A published physical-boundary-only packet has no transported
            // interface values. Preserve its stage identity on the new layout.
            PublishBoundaryInputs(result, input.Time(), input.Epoch());
            cache.emplace_back(input, result);
            return result;
        }
        namespace R = Runtime;
        struct Row
        {
            index packet;
            bool center;
            BoundaryPoint geometry;
        };
        struct Rows
        {
            std::vector<index> prefix{0};
            std::vector<Row> rows;
        };
        const auto layout = [](const FiniteVolume &fv, Geom::UnstructuredMesh &mesh)
        {
            Rows result;
            const auto access = mesh.AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto view = access.HostView();
            std::vector<std::vector<Row>> parents(size_t(view.NumBnd()));
            const auto append = [&](const auto &points, bool center)
            {
                for (index row = 0; row < index(points.size()); ++row)
                    if (points[row].interface)
                    {
                        const auto boundaries = view.FaceBoundaries(points[row].face);
                        DNDS_check_throw_info(boundaries.size() == 1 && boundaries[0] >= 0 && boundaries[0] < view.NumBnd(),
                                              "interface migration needs its authoritative owned boundary parent");
                        parents[size_t(boundaries[0])].push_back({row, center, points[row]});
                    }
            };
            append(fv.BoundaryPoints(), false);
            append(fv.BoundaryFaces(), true);
            for (const auto &parent : parents)
            {
                result.rows.insert(result.rows.end(), parent.begin(), parent.end());
                result.prefix.push_back(IndexBounds::Cast<index>(result.rows.size(), "boundary migration rows"));
            }
            return result;
        };
        Rows old, next;
        transfer.Cells().Context()->LocalStage([&]
                                               {
            old = layout(source, *transfer.Mesh().SourceMesh());
            next = layout(*this, *transfer.Mesh().DestinationMesh()); });
        const auto parent = transfer.Mesh().ParentRows(Geom::EntityKind::Bnd);
        const CFV::ParentRangeTransfer ranges(parent, old.prefix);
        R::Array<real> oldGeometry(R::RowLayout::Dense(old.rows.size(), 7));
        R::Array<real> nextGeometry(R::RowLayout::Dense(next.rows.size(), 7));
        {
            auto write = oldGeometry.Write();
            const auto values = write.View();
            for (index i = 0; i < index(old.rows.size()); ++i)
            {
                for (int d = 0; d < 3; ++d)
                {
                    values(i, d) = old.rows[i].geometry.point[d];
                    values(i, d + 3) = old.rows[i].geometry.normal[d];
                }
                values(i, 6) = old.rows[i].center;
            }
        }
        ranges.Copy(oldGeometry, nextGeometry, 7);
        std::vector<index> permutation(next.rows.size());
        parent.Context()->LocalStage([&]
                                     {
            DNDS_check_throw_info(ranges.DestinationOffsets() == next.prefix, "interface child rule changed during redistribution");
            const auto read = nextGeometry.Read();
            const auto values = read.View();
            for (size_t b = 0; b + 1 < next.prefix.size(); ++b)
            {
                std::vector<bool> used(size_t(next.prefix[b + 1] - next.prefix[b]), false);
                for (index i = next.prefix[b]; i < next.prefix[b + 1]; ++i)
                {
                    index match = -1;
                    for (index j = next.prefix[b]; j < next.prefix[b + 1]; ++j)
                    {
                        if (used[size_t(j - next.prefix[b])] || values(j, 6) != real(next.rows[i].center)) continue;
                        real error = 0, scale = 1;
                        for (int d = 0; d < 3; ++d)
                        {
                            error = std::max(error, std::abs(values(j, d) - next.rows[i].geometry.point[d]));
                            error = std::max(error, std::abs(values(j, d + 3) - next.rows[i].geometry.normal[d]));
                            scale = std::max(scale, std::abs(next.rows[i].geometry.point[d]));
                        }
                        if (error < 1e-11 * scale) { match = j; break; }
                    }
                    DNDS_check_throw_info(match >= 0, "interface point order/frame has no same-geometry correspondence");
                    used[size_t(match - next.prefix[b])] = true;
                    permutation[i] = match;
                }
            } });
        BeginBoundaryUpdate(result);
        // Pack one logical field at a time; no persistent per-point route or
        // duplicate packet is retained. Component vectors remain in receiver
        // reference axes, whose correspondence was checked above.
        for (index field = 0; field < input._quadrature.PhysicalFieldNumber(); ++field)
        {
            const index width = input._quadrature.PhysicalField(field).Width();
            R::Array<real> packed(R::RowLayout::Dense(old.rows.size(), width));
            R::Array<real> received(R::RowLayout::Dense(next.rows.size(), width));
            {
                const auto quad = input._quadrature.PhysicalField(field).Owned().To(R::Device::Host());
                const auto center = input._faceCenters.PhysicalField(field).Owned().To(R::Device::Host());
                const auto qr = quad.Read(), cr = center.Read();
                auto pw = packed.Write();
                const auto q = qr.View(), c = cr.View();
                const auto p = pw.View();
                for (index i = 0; i < index(old.rows.size()); ++i)
                    for (index j = 0; j < width; ++j)
                        p(i, j) = old.rows[i].center ? c(old.rows[i].packet, j) : q(old.rows[i].packet, j);
            }
            ranges.Copy(packed, received, width);
            auto quad = result._quadrature.PhysicalField(field).Owned().To(R::Device::Host());
            auto center = result._faceCenters.PhysicalField(field).Owned().To(R::Device::Host());
            {
                const auto rr = received.Read();
                auto qw = quad.Write();
                auto cw = center.Write();
                const auto r = rr.View();
                const auto q = qw.View(), c = cw.View();
                for (index i = 0; i < index(next.rows.size()); ++i)
                    for (index j = 0; j < width; ++j)
                        (next.rows[i].center ? c(next.rows[i].packet, j) : q(next.rows[i].packet, j)) = r(permutation[i], j);
            }
            result._quadrature.PhysicalField(field).Owned().CopyFrom(quad, {Device(), nullptr}).Wait();
            result._faceCenters.PhysicalField(field).Owned().CopyFrom(center, {Device(), nullptr}).Wait();
            transfer.Record("Cauchy/interface/frozen", IndexBounds::Multiply<uint64_t>(next.rows.size(), width * sizeof(real), "interface bytes"), true);
        }
        auto origins = input.InterfaceSources();
        for (auto &origin : origins)
        {
            // Frozen trace identity survives, but the old donor allocation and
            // partition-specific search tree must not be retained after commit.
            origin.routeOwner = std::make_shared<const uint64_t>(origin.routeGeneration);
            origin.localDonor.reset();
        }
        PublishBoundaryInputs(result, input.Time(), input.Epoch(), std::move(origins));
        cache.emplace_back(input, result);
        return result;
    }

    void FiniteVolume::TransferReconstruction(ReconstructionState &destination, const ReconstructionState &source,
                                              CFV::DerivedDataTransfer &transfer) const
    {
        DNDS_check_throw_info(destination.owner == _data && bool(destination.coefficients) == bool(source.coefficients),
                              "reconstruction migration changed representation");
        const FieldMigration fields(*this, transfer);
        if (source.coefficients)
            fields.Copy(*destination.coefficients, *source.coefficients);
        if (source.distinctFinalized && source.FinalizedCurrent())
            fields.Copy(*destination.fluxCoefficients, *source.fluxCoefficients);
        if (source.FinalizedCurrent())
            destination.PublishFinalized();
        if (source.limitedVRHistory)
        {
            DNDS_check_throw_info(destination.limitedVRHistory, "LVR migration lost its gate-history owner");
            transfer.CopyCells(*source.limitedVRHistory, *destination.limitedVRHistory,
                               source.limitedVRHistory->Layout().Width(), "Cauchy/LVR/history");
        }
        destination.newLimitedVRStage = source.newLimitedVRStage;
        destination.meanEpoch = source.meanEpoch;
    }
}
