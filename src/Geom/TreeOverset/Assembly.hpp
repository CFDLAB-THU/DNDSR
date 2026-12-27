#pragma once

#include "SpatialOverlay.hpp"
#include "DistanceStack.hpp"
#include "BackgroundLifetime.hpp"
#include "SharedNodePolicy.hpp"
#include "Handoff.hpp"
#include "DNDS/Core/OMP.hpp"
#include <map>
#include <chrono>

namespace DNDS::Geom::TreeOverset
{
    struct AssemblyMargins
    {
        std::vector<real> displacement;
        real overlap = 0, clearance = 0;
        size_t coverPieceLimit = 4096;
        ForegroundPolicy foregroundPolicy = ForegroundPolicy::SharedQ1Boundary;
        /// Minimum number of published active intervals before optional re-holing.
        uint32_t backgroundMinActiveIntervals = 0;
        /// Shared-Q1 selection consumes the base labels. Build A erosion only when requested.
        bool buildErodedPermission = true;
        bool eagerTraceExchange = false;
        HandoffSettings handoff{};

        real GuardRadius(size_t body) const
        {
            return ForegroundGuardRadius(foregroundPolicy, displacement.at(body), clearance);
        }

        real SupportRadius(size_t body) const
        {
            return std::max(CoverageRadius(body), GuardRadius(body));
        }

        real CoverageRadius(size_t body) const
        {
            return ElementsGeometry::NonnegativeSumUpper(overlap, displacement.at(body));
        }
        void Validate() const
        {
            handoff.Validate();
            DNDS_check_throw_info(!handoff.Enabled() || foregroundPolicy == ForegroundPolicy::SharedQ1Boundary,
                                  "competition requires repaired foreground policy B");
            DNDS_check_throw_info(std::isfinite(overlap) && overlap >= 0 && std::isfinite(clearance) && clearance >= 0,
                                  "overset margins must be finite and nonnegative");
            DNDS_check_throw_info(coverPieceLimit > 0, "union-cover resource limit must be positive");
            DNDS_check_throw_info(foregroundPolicy == ForegroundPolicy::Staircase || foregroundPolicy == ForegroundPolicy::SharedQ1Nodes || foregroundPolicy == ForegroundPolicy::SharedQ1Boundary, "invalid foreground hole policy");
            for (size_t body = 0; body < displacement.size(); ++body)
                (void)CoverageRadius(body);
        }
    };

    struct AssemblyCounters
    {
        uint64_t pointTests = 0, reservationTests = 0, guardTests = 0;
        uint64_t reusedCornerSamples = 0, contourCovers = 0, contourExclusions = 0;
        uint64_t pointBoxRejects = 0, reservationBoxRejects = 0, posedBounds = 0, preparedSimplexes = 0;
        uint64_t preparedVolumes = 0, boundaryVertices = 0, boundaryTriangles = 0;
        uint64_t mappedExclusionBoxes = 0, unresolvedPointTests = 0, conservativeReservations = 0;
        uint64_t patchCoverQueries = 0, patchResidualFaces = 0, patchTriangleTests = 0;
        uint64_t gapPairs = 0, gapErasedLeaves = 0, stackEntries = 0;
        uint64_t gapCandidatePairs = 0, gapDistanceRejects = 0;
        bool gapLayoutReused = false;
        uint64_t coverQueries = 0, coverProcessedCells = 0, uncertainCovers = 0, peakCoverPieces = 0;
        uint64_t coverBoxPairs = 0, coverOverlapTests = 0, partitionCovers = 0;
        uint64_t coverSeparationTests = 0, coverPlaneSeparatedPairs = 0;
        uint64_t coverMaterialFramePairs = 0, coverBoxRejects = 0;
        uint64_t coverBoxPlaneClips = 0, coverWholeContainedCells = 0;
        /// Local phase wall time ends before collective error agreement. It
        /// observes setup work and is never a geometry or policy input.
        real localModeratorSeconds = 0, localCoverSeconds = 0;
        uint64_t activeForeground = 0, activeBackground = 0, heldActiveBackground = 0;
        uint64_t gapSentBytes = 0, gapReceivedBytes = 0;
        uint64_t voteSentBytes = 0, voteReceivedBytes = 0;
        uint64_t activeSentBytes = 0, activeReceivedBytes = 0;
        DyadicTree::TreeQueryCounters gapQueries;
        NodePolicyCounters nodes;
        HandoffCounters handoff;
    };

    /// Immutable reference-time assembly. Its guarantees during motion are
    /// conditional on forward/inverse displacement admission against Margins;
    /// this type does not infer a continuous-path bound from endpoint samples.
    template <int dim>
    class Assembly
    {
        struct GapNeighborhood
        {
            std::vector<size_t> offsets;
            // Nonnegative local base row or (-1 - remote payload row).
            std::vector<index> rows;
            std::optional<Runtime::RowTransferPlan> route;
            uint64_t candidates = 0, rejects = 0;
        };
        struct State
        {
            SpatialOverlay<dim> overlay;
            AssemblyMargins margins;
            Runtime::Array<int64_t> base, permission, holeWitness;
            Runtime::Array<uint8_t> foregroundActive, backgroundActive, supportActive;
            std::optional<Runtime::Array<uint32_t>> backgroundAge;
            std::optional<Runtime::Array<int64_t>> geometricWitness;
            std::vector<LeafDecision> decisions;
            std::vector<size_t> deferredForeground, repeatedDeferredForeground;
            std::vector<std::vector<BodyDistanceStack<dim>>> stack;
            std::shared_ptr<const GapNeighborhood> gap;
            std::shared_ptr<const typename SharedDistanceField<dim>::Layout> traceLayout;
            AssemblyCounters counters;
            State(SpatialOverlay<dim> source, AssemblyMargins settings)
                : overlay(std::move(source)), margins(std::move(settings)) {}
        };
        std::shared_ptr<const State> _state;
        explicit Assembly(std::shared_ptr<const State> state) : _state(std::move(state)) {}

        template <class T>
        static Runtime::Array<T> Filled(size_t count, T value)
        {
            return Runtime::BuildArrayRows<T>(count, [](size_t)
                                              { return size_t(1); }, [&](size_t, auto out)
                                              { out[0] = value; }, 1);
        }
        static std::pair<uint64_t, uint64_t> TransferBytes(const Runtime::RowTransferPlan &route, size_t width)
        {
            const MPIInfo mpi(route.Communicator());
            uint64_t sent = 0, received = 0;
            for (int peer = 0; peer < mpi.size; ++peer)
                if (peer != mpi.rank)
                {
                    sent += route.SendRows()[size_t(peer)].size() * width;
                    received += route.ReceiveRows()[size_t(peer)].size() * width;
                }
            return {sent, received};
        }

    public:
        /// BG_ONLY and multiply reserved both forbid FG; keeping their base
        /// labels distinct makes wall-reservation evidence directly inspectable.
        static constexpr int64_t BackgroundOnly = -1, MultiplyReserved = -2;

        /// Wall-first plurality of same-corner nominal-distance winners.
        /// Point ties use body ID. Vote ties prefer a finite common-corner mean,
        /// then body ID. Repaired B uses nodal nominations when all abstain.
        /// Unknown/exterior/solid samples never enter finite score arithmetic.
        static int64_t BaseLabelFromCornerVotes(const std::map<uint32_t, BodyDistanceStack<dim>> &stack, bool selfNomination = false)
        {
            return CornerOwner(stack, selfNomination);
        }

    private:
        /// Prepared once per assembly. These buffers never outlive the
        /// stationary transaction or become part of its search cache.
        struct SupportScratch
        {
            std::vector<DyadicTree::LatticeBox<dim>> gapBoxes;
            std::vector<ElementsGeometry::QueryBox> supportBounds, guardBounds;
            std::vector<ElementsGeometry::QueryBox> leafBounds;
            std::vector<real> coverageRadii;
            std::vector<std::optional<ElementsGeometry::PreparedSimplex>> supportGeometry;
            std::vector<std::optional<ElementsGeometry::PreparedP1Volume>> supportVolumes;
            std::vector<real> nominations;
        };

        static index SupportPartitions(index count)
        {
            if (dim == 2 || count < 4096)
                return 1;
            return std::min<index>(OMP::DistributedThreads(), count / 512);
        }

        static void PrepareSupport(State &result, SupportScratch &scratch)
        {
            const auto &overlay = result.overlay;
            const auto &margins = result.margins;
            std::vector<real> guardRadii;
            for (size_t body = 0; body < margins.displacement.size(); ++body)
            {
                scratch.coverageRadii.push_back(margins.CoverageRadius(body));
                guardRadii.push_back(margins.GuardRadius(body));
            }
            const auto &geometry = overlay.SupportGeometry();
            const index count = index(geometry.size());
            scratch.supportBounds.resize(geometry.size());
            scratch.guardBounds.resize(geometry.size());
            scratch.supportGeometry.resize(geometry.size());
            scratch.supportVolumes.resize(geometry.size());
            if (margins.foregroundPolicy == ForegroundPolicy::SharedQ1Boundary)
                scratch.nominations.resize(geometry.size());
            // Mixed patches cancel original faces across the Tet4 and mapped
            // representations. Prepare both forms before parallel leaf reads.
            const bool mixed = dim == 3 && std::any_of(geometry.begin(), geometry.end(), [](const auto &cell)
                                                       { return ElementsGeometry::Capabilities(cell.type).preparation == ElementsGeometry::P1Backend::Mapped; });
            const index parts = SupportPartitions(count);
            OMP::ForSetupRows(0, parts, [&](index part)
                              {
                ElementsGeometry::PreparedSimplex::VertexCache vertices;
                const index first = part * (count / parts) + std::min(part, count % parts);
                const index end = first + count / parts + (part < count % parts);
                for (index row = first; row < end; ++row)
                {
                    const auto &cell = geometry[size_t(row)];
                    auto &direct = scratch.supportGeometry[row];
                    auto &volume = scratch.supportVolumes[row];
                    auto prepared = ElementsGeometry::PrepareP1Cover(overlay.Geometry(cell), vertices, overlay.GeometrySettings());
                    if (auto *simplex = std::get_if<ElementsGeometry::PreparedSimplex>(&prepared))
                    {
                        direct = std::move(*simplex);
                        scratch.supportBounds[row] = direct->Bounds();
                        if (mixed)
                            volume = ElementsGeometry::PreparedP1Volume::Prepare(overlay.Geometry(cell), overlay.GeometrySettings());
                    }
                    else
                    {
                        volume = std::get<ElementsGeometry::PreparedP1Volume>(std::move(prepared));
                        DNDS_check_throw_info(volume->ValidateGeometry() == ElementsGeometry::QueryStatus::Inside,
                                              "mapped overset boundary preparation did not certify the declared geometry budget");
                        scratch.supportBounds[row] = volume->Bounds();
                    }
                    scratch.guardBounds[row] = RootGeometry<dim>::Expand(scratch.supportBounds[row], guardRadii[cell.body]);
                    if (!scratch.nominations.empty())
                        scratch.nominations[row] = *std::min_element(cell.distance.begin(), cell.distance.begin() + ElementsGeometry::Capabilities(cell.type).nodes);
                } });
            for (index row = 0; row < count; ++row)
            {
                result.counters.preparedSimplexes += bool(scratch.supportGeometry[row]);
                if (const auto &volume = scratch.supportVolumes[row])
                {
                    ++result.counters.preparedVolumes;
                    result.counters.boundaryVertices += volume->BoundaryVertexCount();
                    result.counters.boundaryTriangles += volume->BoundaryTriangleCount();
                }
            }
            result.counters.posedBounds = scratch.supportBounds.size();
        }

        static void SampleModerator(State &result, SupportScratch &scratch, bool buildGap, bool reuseGap)
        {
            const auto &overlay = result.overlay;
            const auto &tree = overlay.Tree();
            const auto &margins = result.margins;
            result.base = Filled<int64_t>(size_t(tree.OwnedCount()), BackgroundOnly);
            if (buildGap)
                result.permission = Filled<int64_t>(size_t(tree.OwnedCount()), BackgroundOnly);
            result.stack.resize(size_t(tree.OwnedCount()));
            if (buildGap && !reuseGap)
                scratch.gapBoxes.reserve(size_t(tree.OwnedCount()));
            const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
            using Corner = std::array<uint32_t, dim>;
            // Geometry rows include the material field and pose for this
            // publication. The same lattice corner has exactly one world image.
            std::vector<std::map<Corner, DistanceSample>> samples(overlay.SupportGeometry().size());
            scratch.leafBounds.reserve(size_t(tree.OwnedCount()));
            const auto membership = overlay.ReadLeafSupport();
            auto base = result.base.Write();
            for (index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
            {
                const auto key = tree.OwnedNode(leaf);
                const auto box = world.CellBounds(key);
                scratch.leafBounds.push_back(box);
                if (buildGap && !reuseGap)
                    scratch.gapBoxes.push_back(*world.LatticeEnclosure(world.Expand(box, margins.clearance)));
                std::map<uint32_t, BodyDistanceStack<dim>> stack;
                std::map<uint32_t, ElementsGeometry::QueryBox> reservationBoxes;
                std::array<tPoint, 1u << dim> points;
                std::array<Corner, 1u << dim> corners;
                std::vector<ElementsGeometry::GeometryPoint> exactPoints;
                std::array<ElementsGeometry::QueryBox, 1u << dim> sampleBounds;
                if (!world.IsUnitFrame())
                    exactPoints.reserve(points.size());
                for (unsigned sample = 0; sample < points.size(); ++sample)
                {
                    corners[sample] = key.anchor;
                    for (int axis = 0; axis < dim; ++axis)
                        if (sample & (1u << axis))
                            corners[sample][axis] += uint32_t(tree.Topology().Side(key));
                    if (world.IsUnitFrame())
                        points[sample] = world.Sample(key, sample);
                    else
                    {
                        exactPoints.push_back(world.ExactSample(key, sample));
                        sampleBounds[sample] = exactPoints.back().Bounds();
                    }
                }
                for (index record : membership.BorrowRow(size_t(leaf)))
                {
                    const auto &support = overlay.Support()[size_t(record)];
                    const auto &cell = support.material;
                    auto &body = stack[cell.body];
                    body.body = cell.body;
                    const auto &geometry = scratch.supportGeometry[size_t(support.geometryRow)];
                    const auto &volume = scratch.supportVolumes[size_t(support.geometryRow)];
                    if (cell.role == MaterialRole::Solid && !body.reserved)
                    {
                        auto bounds = reservationBoxes.find(cell.body);
                        if (bounds == reservationBoxes.end())
                            bounds = reservationBoxes.emplace(cell.body, world.Expand(box, margins.displacement[cell.body])).first;
                        const auto &reservedBox = bounds->second;
                        if (RootGeometry<dim>::Intersects(scratch.supportBounds[size_t(support.geometryRow)], reservedBox))
                        {
                            ++result.counters.reservationTests;
                            if (geometry)
                                body.reserved = geometry->HasBoxContact(reservedBox);
                            else
                            {
                                const auto excluded = volume->ExcludeBox(reservedBox);
                                result.counters.mappedExclusionBoxes += excluded.visitedBoxes;
                                result.counters.pointTests += excluded.pointTests;
                                body.reserved = excluded.status != ElementsGeometry::QueryStatus::Outside;
                                result.counters.conservativeReservations += excluded.status == ElementsGeometry::QueryStatus::Uncertain;
                            }
                        }
                        else
                            ++result.counters.reservationBoxRejects;
                    }
                    else if (cell.role == MaterialRole::Foreground)
                    {
                        ++result.counters.guardTests;
                        const bool available = RootGeometry<dim>::Intersects(scratch.guardBounds[size_t(support.geometryRow)], box);
                        body.available |= available;
                        if (available && margins.foregroundPolicy == ForegroundPolicy::SharedQ1Boundary)
                            body.selfNomination = std::min(body.selfNomination, scratch.nominations[size_t(support.geometryRow)]);
                    }
                    for (unsigned sample = 0; sample < points.size(); ++sample)
                    {
                        auto &value = body.samples[sample];
                        if (value.tag == DistanceTag::Solid || (cell.role == MaterialRole::Foreground &&
                                                                value.tag == DistanceTag::Finite && value.donorId <= cell.persistentId))
                            continue;
                        const auto &bounds = scratch.supportBounds[size_t(support.geometryRow)];
                        if (world.IsUnitFrame() ? ((points[sample].array() < bounds.lower.array()).any() || (points[sample].array() > bounds.upper.array()).any()) : !RootGeometry<dim>::Intersects(sampleBounds[sample], bounds))
                        {
                            ++result.counters.pointBoxRejects;
                            continue;
                        }
                        auto [entry, inserted] = samples[size_t(support.geometryRow)].try_emplace(corners[sample]);
                        auto &candidate = entry->second;
                        if (inserted)
                        {
                            ++result.counters.pointTests;
                            // Only FG interpolation consumes reference coordinates and weights.
                            ElementsGeometry::PointCellResult located;
                            if (geometry && cell.role == MaterialRole::Foreground)
                                located = world.IsUnitFrame() ? geometry->PointCell(points[sample]) : geometry->PointCell(exactPoints[sample]);
                            else
                            {
                                const auto &point = world.IsUnitFrame() ? ElementsGeometry::GeometryPoint::FromCoordinates(points[sample]) : exactPoints[sample];
                                if (geometry)
                                    located.status = geometry->ClassifyPoint(point);
                                else
                                    located = volume->PointCell(point);
                            }
                            result.counters.mappedExclusionBoxes += located.exclusionBoxes;
                            if (located.status == ElementsGeometry::QueryStatus::Uncertain)
                            {
                                ++result.counters.unresolvedPointTests;
                                candidate.tag = DistanceTag::Unresolved;
                            }
                            else if (located.Contained())
                            {
                                candidate.tag = cell.role == MaterialRole::Solid ? DistanceTag::Solid : DistanceTag::Finite;
                                if (candidate.tag == DistanceTag::Finite)
                                {
                                    candidate.donorId = cell.persistentId;
                                    candidate.value = ElementsGeometry::InterpolateScalar(located, cell.distance.data(),
                                                                                          cell.nodalError.data(), located.count, cell.interpolationError, &candidate.nominal);
                                }
                            }
                        }
                        else
                            ++result.counters.reusedCornerSamples;
                        if (candidate.tag == DistanceTag::Solid || candidate.tag == DistanceTag::Finite ||
                            (candidate.tag == DistanceTag::Unresolved && value.tag == DistanceTag::Exterior))
                            value = candidate;
                    }
                }
                base.View()(size_t(leaf), 0) = BaseLabelFromCornerVotes(stack, margins.foregroundPolicy == ForegroundPolicy::SharedQ1Boundary);
                for (const auto &[bodyId, body] : stack)
                    result.stack[size_t(leaf)].push_back(body);
                result.counters.stackEntries += stack.size();
            }
        }

        static Runtime::Array<uint8_t> ErodePermissions(State &result, const SupportScratch &scratch,
                                                        const Assembly *previous, bool reuseGap)
        {
            const auto &overlay = result.overlay;
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const auto &margins = result.margins;
            Runtime::Array<uint8_t> votes;
            // Read the same unmodified base publication for every gap test.
            // No rank-local erosion order can feed back into another decision.
            if (reuseGap)
                result.gap = previous->_state->gap;
            else
            {
                const auto neighbors = tree.IntersectBoxes(scratch.gapBoxes);
                std::vector<Runtime::RowRequest> requests;
                std::shared_ptr<GapNeighborhood> gap;
                context->LocalStage([&]
                                    {
                gap = std::make_shared<GapNeighborhood>();
                result.counters.gapQueries = neighbors.counters;
                const auto read = neighbors.leaves.Read();
                const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
                std::map<std::pair<int, index>, index> remote;
                gap->offsets.push_back(0);
                for (index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
                {
                    for (const auto &neighbor : read.BorrowRow(size_t(leaf)))
                    {
                        ++gap->candidates;
                        if (!world.WithinDistance(tree.OwnedNode(leaf), neighbor.key, margins.clearance))
                        {
                            ++gap->rejects;
                            continue;
                        }
                        if (neighbor.owner == tree.Rank()) gap->rows.push_back(neighbor.local);
                        else
                        {
                            const auto [it, inserted] = remote.try_emplace(std::make_pair(neighbor.owner, neighbor.local), index(requests.size()));
                            if (inserted) requests.push_back({neighbor.owner, neighbor.local, it->second});
                            gap->rows.push_back(-1 - it->second);
                        }
                    }
                    gap->offsets.push_back(gap->rows.size());
                } });
                gap->route.emplace(context, tree.OwnedCount(), index(requests.size()), requests);
                result.gap = std::move(gap);
            }
            const auto &gap = *result.gap;
            result.counters.gapLayoutReused = reuseGap;
            result.counters.gapPairs = gap.rows.size();
            result.counters.gapCandidatePairs = gap.candidates;
            result.counters.gapDistanceRejects = gap.rejects;
            const auto &gapRoute = *gap.route;
            const Runtime::PayloadPlan gapPayload(gapRoute, result.base.Layout(), Runtime::ElementSchema::Arithmetic<int64_t>());
            Runtime::Array<int64_t> gapValues;
            context->LocalStage([&]
                                { gapValues = Runtime::Array<int64_t>(gapPayload.DestinationLayout()); });
            auto gapBinding = gapPayload.Bind(result.base, gapValues);
            auto gapOperation = gapBinding.Begin();
            gapOperation.Wait();
            context->LocalStage([&]
                                {
            std::tie(result.counters.gapSentBytes, result.counters.gapReceivedBytes) = TransferBytes(gapRoute, sizeof(int64_t));
            const auto base = result.base.Read(), neighbor = gapValues.Read();
            auto permission = result.permission.Write();
            for (index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
            {
                const auto label = base.View()(size_t(leaf), 0);
                bool conflict = false;
                if (label >= 0)
                    for (size_t row = gap.offsets[size_t(leaf)]; row < gap.offsets[size_t(leaf) + 1]; ++row)
                    {
                        const auto ref = gap.rows[row];
                        const auto other = ref >= 0 ? base.View()(size_t(ref), 0) : neighbor.View()(size_t(-1 - ref), 0);
                        if (other >= 0 && other != label)
                        {
                            conflict = true;
                            break;
                        }
                    }
                permission.View()(size_t(leaf), 0) = conflict ? BackgroundOnly : label;
                result.counters.gapErasedLeaves += conflict;
            }
            if (margins.foregroundPolicy == ForegroundPolicy::Staircase)
            {
                votes = Filled<uint8_t>(overlay.SupportGeometry().size(), 1);
                auto write = votes.Write();
                for (const auto &support : overlay.Support())
                {
                    if (support.material.role != MaterialRole::Foreground) continue;
                    ++result.counters.guardTests;
                    if (permission.View()(size_t(support.leaf), 0) != int64_t(support.material.body) &&
                        RootGeometry<dim>::Intersects(scratch.guardBounds[size_t(support.geometryRow)], scratch.leafBounds[size_t(support.leaf)]))
                        write.View()(size_t(support.geometryRow), 0) = 0;
                }
                result.foregroundActive = Filled<uint8_t>(overlay.Owned().size(), 1);
            } });
            return votes;
        }

        static void SelectStaircase(State &result, const Runtime::Array<uint8_t> &votes)
        {
            const auto &overlay = result.overlay;
            const auto voteRoute = overlay.SourceToGeometry().Reverse();
            const Runtime::PayloadPlan votePayload(voteRoute, votes.Layout(), Runtime::ElementSchema::Arithmetic<uint8_t>());
            auto voteBinding = votePayload.Bind(votes, result.foregroundActive, Runtime::Reducer::Builtin<uint8_t>(Runtime::Reduction::Min));
            auto voteOperation = voteBinding.Begin();
            voteOperation.Wait();
            std::tie(result.counters.voteSentBytes, result.counters.voteReceivedBytes) = TransferBytes(voteRoute, 1);
        }

        static Runtime::Array<uint8_t> ScatterActivity(State &result)
        {
            const auto &overlay = result.overlay;
            const auto context = overlay.Tree().Context();
            context->LocalStage([&]
                                {
                auto write = result.foregroundActive.Write();
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                {
                    if (overlay.Owned()[row].role == MaterialRole::Solid)
                        write.View()(row, 0) = 0;
                    result.counters.activeForeground += write.View()(row, 0) != 0;
                } });
            const Runtime::PayloadPlan activePayload(overlay.SourceToGeometry(), result.foregroundActive.Layout(), Runtime::ElementSchema::Arithmetic<uint8_t>());
            Runtime::Array<uint8_t> geometryActive;
            context->LocalStage([&]
                                { geometryActive = Runtime::Array<uint8_t>(activePayload.DestinationLayout()); });
            auto activeBinding = activePayload.Bind(result.foregroundActive, geometryActive);
            auto activeOperation = activeBinding.Begin();
            activeOperation.Wait();
            return geometryActive;
        }

        struct CoverPatch
        {
            ElementsGeometry::QueryBox box;
            std::vector<size_t> rows;
        };

        static bool Covered(const CoverPatch &patch, const SpatialOverlay<dim> &overlay, const AssemblyMargins &margins,
                            const SupportScratch &scratch, std::optional<ElementsGeometry::PlanarCoverIndex> &contours,
                            AssemblyCounters &counters)
        {
            ++counters.coverQueries;
            ElementsGeometry::UnionCoverResult certificate;
            const bool mapped = std::any_of(patch.rows.begin(), patch.rows.end(),
                                            [&](size_t row)
                                            { return !scratch.supportGeometry[row]; });
            if (mapped && patch.rows.size() > margins.coverPieceLimit)
            {
                ++counters.patchCoverQueries;
                certificate.processedCells = patch.rows.size();
                // The complete incidence has been read, but no
                // capped partial patch may become a hole witness.
            }
            else if (mapped)
            {
                std::vector<ElementsGeometry::PreparedP1Volume> cells;
                cells.reserve(patch.rows.size());
                for (size_t row : patch.rows)
                {
                    DNDS_check_throw_info(scratch.supportVolumes[row].has_value(), "missing prepared P1 patch volume");
                    cells.push_back(*scratch.supportVolumes[row]);
                }
                const auto patchCertificate = ElementsGeometry::PreparedP1Volume::CertifyUnionBox(cells, patch.box, margins.coverPieceLimit);
                certificate.status = patchCertificate.status;
                certificate.processedCells = patchCertificate.inputCells;
                ++counters.patchCoverQueries;
                counters.patchResidualFaces += patchCertificate.residualFaces;
                counters.patchTriangleTests += patchCertificate.testedTriangles;
                counters.pointTests += patchCertificate.pointTests;
                counters.mappedExclusionBoxes += patchCertificate.exclusionBoxes;
            }
            else
            {
                if (contours)
                    certificate.status = contours->Classify(patch.rows, patch.box);
                if (certificate.status == ElementsGeometry::QueryStatus::Uncertain)
                {
                    std::vector<ElementsGeometry::PreparedSimplex> cells;
                    cells.reserve(patch.rows.size());
                    for (size_t row : patch.rows)
                        cells.push_back(*scratch.supportGeometry[row]);
                    certificate = ElementsGeometry::CertifySimplexUnionBox(cells, patch.box, dim, margins.coverPieceLimit);
                }
                else
                {
                    certificate.processedCells = patch.rows.size();
                    certificate.partitionCertificate = certificate.status == ElementsGeometry::QueryStatus::Covered;
                    counters.contourCovers += certificate.partitionCertificate;
                    counters.contourExclusions += !certificate.partitionCertificate;
                }
            }
            counters.coverProcessedCells += certificate.processedCells;
            counters.coverBoxPairs += certificate.boxPairTests;
            counters.coverOverlapTests += certificate.overlapTests;
            counters.coverSeparationTests += certificate.separationTests;
            counters.coverPlaneSeparatedPairs += certificate.planeSeparatedPairs;
            counters.coverMaterialFramePairs += certificate.materialFramePairs;
            counters.coverBoxPlaneClips += certificate.boxPlaneClips;
            counters.coverWholeContainedCells += certificate.wholeContainedCells;
            counters.partitionCovers += certificate.partitionCertificate;
            counters.peakCoverPieces = std::max(uint64_t(certificate.peakPieces), counters.peakCoverPieces);
            counters.uncertainCovers += certificate.status == ElementsGeometry::QueryStatus::Uncertain;
            return certificate.status == ElementsGeometry::QueryStatus::Covered;
        }

        struct HoleDecision
        {
            int64_t geometric = BackgroundOnly;
            int64_t published = BackgroundOnly;
            uint32_t nextAge = 0;
            CompetitionRisk risk = CompetitionRisk::None;
        };

        /// Loss of coverage activates immediately. A solid-only certificate
        /// takes precedence over both competition and minimum lifetime.
        template <class Certificate, class Assess>
        static HoleDecision DecideHole(std::map<uint32_t, CoverPatch> &cover, const SpatialOverlay<dim> &overlay,
                                       uint32_t age, uint32_t lifetime, Certificate covered, CompetitionMode mode, Assess assess)
        {
            HoleDecision decision;
            const bool young = age && age < lifetime;
            for (auto &[body, patch] : cover)
            {
                if (!covered(patch))
                    continue;
                if (decision.geometric == BackgroundOnly)
                    decision.geometric = int64_t(body);
                const auto risk = mode == CompetitionMode::Disabled ? CompetitionRisk::None : assess(body);
                decision.risk = CompetitionRisk::None;
                if (young || risk != CompetitionRisk::None)
                {
                    // A mixed certificate may also have a solid-only proof.
                    // Neither competition nor age may veto such a hole.
                    const auto end = std::remove_if(patch.rows.begin(), patch.rows.end(), [&](size_t row)
                                                    { return overlay.SupportGeometry()[row].role != MaterialRole::Solid; });
                    if (end != patch.rows.end())
                    {
                        patch.rows.erase(end, patch.rows.end());
                        if (patch.rows.empty() || !covered(patch))
                        {
                            decision.risk = risk;
                            if (young || mode == CompetitionMode::Suppress)
                                continue;
                        }
                    }
                }
                decision.published = int64_t(body);
                break;
            }
            if (decision.published == BackgroundOnly)
                decision.nextAge = age >= lifetime ? lifetime : age + 1;
            return decision;
        }

        static void AccumulateCover(AssemblyCounters &total, const AssemblyCounters &part)
        {
            total.pointTests += part.pointTests;
            total.mappedExclusionBoxes += part.mappedExclusionBoxes;
            total.patchCoverQueries += part.patchCoverQueries;
            total.patchResidualFaces += part.patchResidualFaces;
            total.patchTriangleTests += part.patchTriangleTests;
            total.contourCovers += part.contourCovers;
            total.contourExclusions += part.contourExclusions;
            total.coverQueries += part.coverQueries;
            total.coverProcessedCells += part.coverProcessedCells;
            total.coverBoxPairs += part.coverBoxPairs;
            total.coverOverlapTests += part.coverOverlapTests;
            total.coverSeparationTests += part.coverSeparationTests;
            total.coverPlaneSeparatedPairs += part.coverPlaneSeparatedPairs;
            total.coverMaterialFramePairs += part.coverMaterialFramePairs;
            total.coverBoxPlaneClips += part.coverBoxPlaneClips;
            total.coverWholeContainedCells += part.coverWholeContainedCells;
            total.partitionCovers += part.partitionCovers;
            total.uncertainCovers += part.uncertainCovers;
            total.coverBoxRejects += part.coverBoxRejects;
            total.handoff.atRiskBackground += part.handoff.atRiskBackground;
            total.handoff.missingBounds += part.handoff.missingBounds;
            total.handoff.suppressedBackground += part.handoff.suppressedBackground;
            total.heldActiveBackground += part.heldActiveBackground;
            total.activeBackground += part.activeBackground;
            total.peakCoverPieces = std::max(total.peakCoverPieces, part.peakCoverPieces);
        }

        static void CertifyBackground(State &result, SupportScratch &scratch,
                                      const Runtime::Array<uint8_t> &geometryActive,
                                      const std::optional<Runtime::Array<uint32_t>> &priorAges)
        {
            const auto &overlay = result.overlay;
            const auto &margins = result.margins;
            const auto &tree = overlay.Tree();
            const auto lifetime = margins.backgroundMinActiveIntervals;
            std::tie(result.counters.activeSentBytes, result.counters.activeReceivedBytes) = TransferBytes(overlay.SourceToGeometry(), 1);
            const auto flags = geometryActive.Read();
            result.supportActive = Runtime::BuildArrayRows<uint8_t>(overlay.Support().size(), [](size_t)
                                                                    { return size_t(1); }, [&](size_t row, auto out)
                                                                    { out[0] = flags.View()(size_t(overlay.Support()[row].geometryRow), 0); }, 1);
            result.backgroundActive = Filled<uint8_t>(size_t(tree.OwnedCount()), 1);
            const auto localStart = std::chrono::steady_clock::now();
            result.holeWitness = Filled<int64_t>(size_t(tree.OwnedCount()), BackgroundOnly);
            std::optional<Runtime::Array<uint32_t>::ReadLease> ages;
            std::optional<Runtime::Array<uint32_t>::WriteLease> nextAges;
            std::optional<Runtime::Array<int64_t>::WriteLease> geometric;
            if (priorAges)
                ages.emplace(priorAges->Read());
            if (lifetime)
            {
                result.backgroundAge.emplace(Runtime::RowLayout::Dense(size_t(tree.OwnedCount()), 1));
                nextAges.emplace(result.backgroundAge->Write());
            }
            if (lifetime || margins.handoff.mode == CompetitionMode::Suppress)
            {
                result.geometricWitness = Filled<int64_t>(size_t(tree.OwnedCount()), BackgroundOnly);
                geometric.emplace(result.geometricWitness->Write());
            }
            const auto membership = overlay.ReadLeafSupport();
            const auto active = result.supportActive.Read();
            auto bg = result.backgroundActive.Write();
            auto witness = result.holeWitness.Write();
            const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
            std::optional<ElementsGeometry::PlanarCoverIndex> contours;
            if constexpr (dim == 2)
                contours.emplace(scratch.supportGeometry);
            // Phase-local immutable geometry, disjoint output rows and counters.
            // Split contiguous SFC runs into several blocks per worker to
            // distribute concentrated wall patches without a per-leaf lock.
            const index count = tree.OwnedCount();
            const index parts = SupportPartitions(count);
            const auto solve = [&](index first, index end, AssemblyCounters &counters)
            {
                const auto covered = [&](const CoverPatch &patch)
                {
                    return Covered(patch, overlay, margins, scratch, contours, counters);
                };
                for (index leaf = first; leaf < end; ++leaf)
                {
                    const auto &box = scratch.leafBounds[size_t(leaf)];
                    std::map<uint32_t, CoverPatch> cover;
                    for (index row : membership.BorrowRow(size_t(leaf)))
                    {
                        const auto &support = overlay.Support()[size_t(row)];
                        const auto &cell = support.material;
                        if (cell.role == MaterialRole::Solid || active.View()(size_t(row), 0))
                        {
                            auto patch = cover.find(cell.body);
                            if (patch == cover.end())
                                patch = cover.emplace(cell.body, CoverPatch{world.Expand(box, scratch.coverageRadii[cell.body]), {}}).first;
                            // The complete routed support is padded for every
                            // phase. This coverage query uses its own smaller
                            // box. Cached outward bounds may reject only strict
                            // separation; exact clipping retains all contacts.
                            if (!RootGeometry<dim>::Intersects(scratch.supportBounds[size_t(support.geometryRow)], patch->second.box))
                            {
                                ++counters.coverBoxRejects;
                                continue;
                            }
                            patch->second.rows.push_back(size_t(support.geometryRow));
                        }
                    }
                    const uint32_t age = ages ? ages->View()(leaf, 0) : 0;
                    const auto decision = DecideHole(cover, overlay, age, lifetime, covered, margins.handoff.mode,
                                                     [&](uint32_t body)
                                                     { return AssessCompetition(result.stack[size_t(leaf)], box, body, margins.displacement, margins.handoff.nextGapError); });
                    const bool enabled = decision.published == BackgroundOnly;
                    bg.View()(leaf, 0) = enabled;
                    witness.View()(leaf, 0) = decision.published;
                    if (geometric)
                        geometric->View()(leaf, 0) = decision.geometric;
                    if (nextAges)
                        nextAges->View()(leaf, 0) = decision.nextAge;
                    const bool atRisk = decision.risk != CompetitionRisk::None;
                    const bool suppressed = enabled && atRisk && margins.handoff.mode == CompetitionMode::Suppress;
                    counters.handoff.atRiskBackground += atRisk;
                    counters.handoff.missingBounds += decision.risk == CompetitionRisk::Unknown;
                    counters.handoff.suppressedBackground += suppressed;
                    counters.heldActiveBackground += enabled && !suppressed && decision.geometric != BackgroundOnly;
                    counters.activeBackground += enabled;
                }
            };
            if (parts == 1)
                solve(0, count, result.counters);
            else
            {
                constexpr index block = 256;
                std::vector<AssemblyCounters> contributions(static_cast<size_t>(parts));
                OMP::ForSetupRows(0, parts, [&](index part)
                                  {
                    AssemblyCounters local;
                    for (index begin = part * block; begin < count; begin += parts * block)
                        solve(begin, std::min(count, begin + block), local);
                    contributions[part] = local; });
                for (const auto &local : contributions)
                    AccumulateCover(result.counters, local);
            }
            result.counters.localCoverSeconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - localStart).count();
        }

    public:
        /// Accepted history in this overlay's ownership. The reader must
        /// perform a distributed identity join, including any new SFC cuts.
        /// Solid entries in foreground are ignored. Replay can only suppress
        /// selected FG rows and must reproduce all BG certificates and ages.
        struct AcceptedMask
        {
            std::vector<uint8_t> foreground, background;
            std::vector<uint32_t> age;
        };
        using RestoreMask = std::function<AcceptedMask(const SpatialOverlay<dim> &)>;

        /// Optional read-only local phase observer. Every rank supplies the
        /// same presence/absence and drains it at each matching phase boundary.
        /// It may record timings or inject a coherent preparation rejection;
        /// it must not enter collectives or mutate source publications.
        static Assembly Prepare(SpatialOverlay<dim> overlay, AssemblyMargins margins,
                                const std::function<void(const char *)> &checkpoint = {}, const Assembly *previous = nullptr,
                                bool reuseSearchCache = true, const RestoreMask &restore = {},
                                const std::vector<Runtime::RowTransferPlan> &foregroundMigration = {})
        {
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            Setup::AgreeControl(context, std::array<uint64_t, 2>{bool(restore), foregroundMigration.size()});
            DNDS_check_throw_info(!restore || !previous, "cannot replay an assembly and advance it simultaneously");
            const bool sameTree = reuseSearchCache && previous && tree.PublicationIdentity() == previous->Overlay().Tree().PublicationIdentity();
            const bool buildGap = margins.foregroundPolicy == ForegroundPolicy::Staircase || margins.buildErodedPermission;
            const bool reuseGap = buildGap && sameTree && previous->_state->gap &&
                                  overlay.Root().origin == previous->Overlay().Root().origin && overlay.Root().axes == previous->Overlay().Root().axes &&
                                  overlay.Root().side == previous->Overlay().Root().side && margins.clearance == previous->Margins().clearance;
            Setup::AgreeControl(context, std::array<uint64_t, 7>{reuseGap, buildGap, margins.eagerTraceExchange,
                                                                 uint64_t(margins.handoff.mode), margins.handoff.nextGapError.has_value(),
                                                                 RealBits(margins.handoff.nextGapError.value_or(0)), bool(margins.handoff.additionalSites)});
            Setup::AgreeControl(context, std::array<uint64_t, 8>{overlay.Revision(), margins.displacement.size(), margins.coverPieceLimit, dim, bool(checkpoint), uint64_t(margins.foregroundPolicy), margins.backgroundMinActiveIntervals, bool(previous)});
            auto check = [&](const char *phase)
            {
                if (checkpoint)
                    context->LocalStage([&]
                                        { checkpoint(phase); });
            };
            Setup::ControlRecord controls;
            context->LocalStage([&]
                                {
                margins.Validate();
                DNDS_check_throw_info(margins.displacement.size() == overlay.Padding().size(), "body margin/support count mismatch");
                controls.Append(RealBits(margins.overlap));
                controls.Append(RealBits(margins.clearance));
                for (size_t body = 0; body < margins.displacement.size(); ++body)
                {
                    DNDS_check_throw_info(overlay.Padding()[body] >= margins.SupportRadius(body), "overlay padding is smaller than motion/overlap/guard contract");
                    controls.Append(RealBits(margins.displacement[body]));
                } });
            controls.Agree(context);
            const auto lifetime = margins.backgroundMinActiveIntervals;
            std::optional<Runtime::Array<uint32_t>> priorAges;
            if (lifetime && previous)
            {
                const auto &old = previous->Overlay();
                context->Preflight(old.Tree().Context()->SharesResource(*context) &&
                                       old.Tree().Topology().Height() == tree.Topology().Height() && old.Tree().Codec().Ordering() == tree.Codec().Ordering() &&
                                       old.Root().origin == overlay.Root().origin && old.Root().axes == overlay.Root().axes && old.Root().side == overlay.Root().side,
                                   "BG lifetime history requires the same tree frame, lattice, curve and communicator");
                Runtime::Array<uint32_t> prior;
                context->LocalStage([&]
                                    {
                    if (previous->_state->backgroundAge)
                        prior = *previous->_state->backgroundAge;
                    else
                    {
                        const auto active = previous->ReadBackgroundActive();
                        prior = Runtime::BuildArrayRows<uint32_t>(size_t(old.Tree().OwnedCount()), [](size_t) { return 1; },
                            [&](size_t i, auto out) { out[0] = active.View()(i, 0); }, 1);
                    } });
                priorAges = MatchBackgroundAges(old.Tree(), prior, tree);
            }
            std::shared_ptr<State> result;
            SupportScratch scratch;
            context->LocalStage([&]
                                {
                result = std::make_shared<State>(overlay, margins);
                const auto start = std::chrono::steady_clock::now();
                PrepareSupport(*result, scratch);
                SampleModerator(*result, scratch, buildGap, reuseGap);
                result->counters.localModeratorSeconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count(); });
            check("moderator");
            std::optional<SharedDistanceField<dim>> sharedField;
            if (margins.foregroundPolicy != ForegroundPolicy::Staircase)
            {
                sharedField = SharedDistanceField<dim>::BuildImpl(tree, overlay.Root(), result->stack, 1, overlay.Revision(),
                                                                  sameTree ? previous->_state->traceLayout : nullptr, margins.eagerTraceExchange, std::cref(result->base));
                result->traceLayout = sharedField->SearchLayout();
                result->counters.nodes.field = sharedField->Counters();
                if (margins.foregroundPolicy == ForegroundPolicy::SharedQ1Boundary)
                    context->LocalStage([&]
                                        {
                        result->decisions.reserve(sharedField->Owned().size());
                        for (const auto &row : sharedField->Owned())
                            result->decisions.push_back(sharedField->Categorical(row) ? LeafDecision::Categorical : LeafDecision::FiniteGap); });
                check("shared-trace");
            }
            Runtime::Array<uint8_t> votes;
            if (buildGap)
                votes = ErodePermissions(*result, scratch, previous, reuseGap);
            check("permission-gap");
            if (sharedField)
                result->foregroundActive = SelectSharedNodes(overlay, *sharedField, margins.displacement, margins.clearance,
                                                             result->counters.nodes, margins.foregroundPolicy);
            else
                SelectStaircase(*result, votes);

            if (margins.handoff.Enabled() && previous)
                result->deferredForeground = FilterForegroundGains(previous->Overlay(), previous->_state->foregroundActive,
                                                                   previous->_state->backgroundActive, result->overlay,
                                                                   result->foregroundActive, margins.handoff, result->counters.handoff,
                                                                   ForegroundDeferralHistory{previous->DeferredForegroundRows(), result->repeatedDeferredForeground},
                                                                   foregroundMigration);
            std::optional<AcceptedMask> saved;
            if (restore)
            {
                saved.emplace(restore(overlay));
                context->LocalStage([&]
                                    {
                    DNDS_check_throw_info(saved->foreground.size()==overlay.Owned().size() &&
                                          saved->background.size()==size_t(tree.OwnedCount()) &&
                                          saved->age.size()==(lifetime?saved->background.size():0),
                                          "invalid overset replay shape");
                    auto flags=result->foregroundActive.Write();
                    for (size_t row=0;row<saved->foreground.size();++row)
                    {
                        if (overlay.Owned()[row].role==MaterialRole::Solid) continue;
                        const auto active=saved->foreground[row];
                        auto &selected=flags.View()(row,0);
                        DNDS_check_throw_info(active==selected || (margins.handoff.Enabled() && selected && !active),
                                              "restored foreground violates its selection");
                        if (selected && !active)
                        {
                            result->deferredForeground.push_back(row);
                            ++result->counters.handoff.deferredForeground;
                        }
                        selected=active;
                    }
                    if (lifetime)
                    {
                        // Reconstruct one admissible predecessor of the saturated age.
                        // Age one requires a fresh certificate loss. Age K may have
                        // been held at K-1. Check the recomputed decision below.
                        priorAges.emplace(Runtime::RowLayout::Dense(saved->age.size(),1));
                        auto prior=priorAges->Write();
                        for (size_t i=0;i<saved->age.size();++i)
                        {
                            const auto age=saved->age[i];
                            DNDS_check_throw_info(age<=lifetime && bool(age)==bool(saved->background[i]),
                                                  "invalid committed background age");
                            prior.View()(i,0)=age ? age-1 : 0;
                        }
                    } });
            }
            const auto geometryActive = ScatterActivity(*result);
            check("fg-selection");
            context->LocalStage([&]
                                { CertifyBackground(*result, scratch, geometryActive, priorAges); });
            if (saved)
                context->LocalStage([&]
                                    {
                    const auto flags=result->backgroundActive.Read();
                    for (size_t i=0;i<saved->background.size();++i)
                        DNDS_check_throw_info(saved->background[i]==flags.View()(i,0),
                                              "restored background disagrees with coverage");
                    if (lifetime)
                    {
                        const auto ages=result->backgroundAge->Read();
                        for (size_t i=0;i<saved->age.size();++i)
                            DNDS_check_throw_info(saved->age[i]==ages.View()(i,0), "background age changed during replay");
                    } });
            check("bg-holes");
            return Assembly(std::move(result));
        }

        const SpatialOverlay<dim> &Overlay() const { return _state->overlay; }
        const AssemblyMargins &Margins() const { return _state->margins; }
        LeafDecision DecisionMode(index leaf) const
        {
            DNDS_check_throw_info(leaf >= 0 && leaf < Overlay().Tree().OwnedCount(), "BG decision outside owned rows");
            if (Margins().foregroundPolicy == ForegroundPolicy::Staircase)
                return LeafDecision::Staircase;
            if (Margins().foregroundPolicy == ForegroundPolicy::SharedQ1Nodes)
                return LeafDecision::AllNodes;
            return _state->decisions.at(size_t(leaf));
        }
        ElementsGeometry::QueryBox ForegroundGuard(size_t row) const
        {
            const auto &cell = Overlay().Owned().at(row);
            DNDS_check_throw_info(cell.role == MaterialRole::Foreground, "expected a foreground guard row");
            return RootGeometry<dim>::Expand(Overlay().OwnedBounds().at(row), Margins().GuardRadius(cell.body));
        }
        auto ReadBasePermission() const { return _state->base.Read(); }
        bool HasPermission() const { return bool(_state->gap); }
        auto ReadPermission() const
        {
            DNDS_check_throw_info(HasPermission(), "eroded permission diagnostics were disabled");
            return _state->permission.Read();
        }
        /// First certified body before competition suppression and the lifetime hold.
        auto ReadGeometricWitness() const
        {
            return _state->geometricWitness ? _state->geometricWitness->Read() : ReadHoleWitness();
        }
        /// Saturated committed age. With the delay disabled the mesh carries no age history.
        const auto &BackgroundAge() const { return _state->backgroundAge; }
        auto ReadBackgroundAge() const
        {
            DNDS_check_throw_info(_state->backgroundAge, "BG lifetime history is disabled");
            return _state->backgroundAge->Read();
        }
        auto ReadForegroundActive() const { return _state->foregroundActive.Read(); }
        /// Sparse local rows in Overlay().Owned(). Use (body, persistentId)
        /// from that publication to track repeated deferrals across migration.
        const auto &DeferredForegroundRows() const { return _state->deferredForeground; }
        /// Subset also deferred at the previous committed epoch, in ascending
        /// local row order. An initial or replayed epoch has no predecessor.
        const auto &RepeatedDeferralRows() const { return _state->repeatedDeferredForeground; }
        auto ReadBackgroundActive() const { return _state->backgroundActive.Read(); }
        auto ReadSupportActive() const { return _state->supportActive.Read(); }
        auto ReadHoleWitness() const { return _state->holeWitness.Read(); }
        const auto &DistanceStack() const { return _state->stack; }
        const AssemblyCounters &Counters() const { return _state->counters; }
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
