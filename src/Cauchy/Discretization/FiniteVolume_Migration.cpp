#include "Cauchy/Discretization/FiniteVolumeReconstructionStateInternal.hpp"
#include "Cauchy/Core/FieldMigration.hpp"
#include "Cauchy/Discretization/BoundaryMigration.hpp"
#include "DNDS/Core/CheckedSize.hpp"
#include "Geom/Setup/MeshGroup.hpp"

namespace DNDS::Cauchy
{
    BoundaryInputs FiniteVolume::TransferBoundaryInputs(const FiniteVolume &source, const BoundaryInputs &input,
                                                        CFV::DerivedDataTransfer &transfer, BoundaryMigrationCache &cache,
                                                        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers) const
    {
        // This compatibility API is collective. A local alias is insufficient
        // to skip the payload when another rank holds a different history.
        index match = -1;
        for (size_t i = 0; i < cache.size(); ++i)
            if (input.SamePublication(cache[i].first))
            {
                match = index(i);
                break;
            }
        const MPIInfo group(transfer.Cells().Context()->Communicator());
        const auto published = index(input.IsPublished());
        std::array<index, 4> bounds{published, -published, match, -match};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(bounds, group.comm);
        DNDS_check_throw_info(bounds[0] == -bounds[1], "boundary packet publication differs between migration ranks");
        const bool hit = bounds[2] >= 0 && bounds[2] == -bounds[3];
        std::optional<BoundaryInputs> result;
        std::vector<BoundaryInputs> packets;
        std::vector<MPI::GroupDescription> descriptions;
        MPI::LocalStage(group, [&]
                        {
            if (!published)
            {
                result.emplace(BuildBoundaryInputs(std::move(workers)));
                return;
            }
            packets.push_back(input);
            if (hit)
            {
                descriptions.push_back(Detail::DescribeBoundaryPackets(group, packets));
                // SamePublication compares identity only. Either array may
                // have been edited after insertion in this transaction.
                source.ValidateBoundaryInputs(input, input.Time());
                result.emplace(cache[size_t(match)].second);
                ValidateBoundaryInputs(*result, input.Time());
                DNDS_check_throw_info(Detail::DescribeBoundaryPackets(group, {*result}).bytes == descriptions.front().bytes,
                                      "cached boundary packet identity changed");
            } }, "boundary packet cache validation failed on another rank");
        if (result)
        {
            MPI::AgreeGroupDescriptions(group, descriptions);
            return std::move(*result);
        }
        auto moved = TransferBoundaryPackets(source, packets, transfer, std::move(workers));
        MPI::LocalStage(group, [&]
                        { cache.emplace_back(input, moved.front()); }, "boundary packet cache allocation failed on another rank");
        return std::move(moved.front());
    }

    std::vector<BoundaryInputs> FiniteVolume::TransferBoundaryPackets(
        const FiniteVolume &source, const std::vector<BoundaryInputs> &inputs, CFV::DerivedDataTransfer &transfer,
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers) const
    {
        const auto context = transfer.Cells().Context();
        std::vector<std::optional<Detail::BoundaryPacketGroup>> groups;
        MPI::LocalStage(MPIInfo(context->Communicator()), [&]
                        { groups.emplace_back(Detail::BoundaryPacketGroup{*this, source, inputs, transfer, std::move(workers), nullptr, {}}); });
        Detail::BoundaryPacketGroup::Transfer(context, groups);
        return std::move(groups.front()->moved);
    }

    struct Detail::BoundaryPacketBatch
    {
        struct Row
        {
            index packet;
            bool center;
            BoundaryPoint geometry;
            index parent, offset;
        };
        struct Rows
        {
            std::vector<index> prefix{0};
            std::vector<Row> rows;
        };
        static Rows Layout(const FiniteVolume &fv, Geom::UnstructuredMesh &mesh)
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
                        auto &parent = parents[size_t(boundaries[0])];
                        parent.push_back({row, center, points[row], boundaries[0], CheckedSize::Cast<index>(parent.size())});
                    }
            };
            append(fv.BoundaryPoints(), false);
            append(fv.BoundaryFaces(), true);
            for (const auto &parent : parents)
            {
                result.rows.insert(result.rows.end(), parent.begin(), parent.end());
                result.prefix.push_back(CheckedSize::Cast<index>(result.rows.size()));
            }
            return result;
        }
        // One child order, one set of geometry keys and one payload for
        // every retained publication in this domain. Shields are independent
        // scalar fields outside the equation schema.
        struct Columns
        {
            const R::Array<real> &oldQuad, &oldCenter;
            R::Array<real> &newQuad, &newCenter;
            index column, width;
        };

        struct Member : Geom::Setup::MeshMember
        {
            BoundaryPacketGroup &group;
            std::vector<BoundaryInputs> results;
            std::vector<Columns> columns;
            std::vector<uint64_t> records;
            Rows old, next;
            index width = 7;
            index firstSource = 0, firstDestination = 0;

            explicit Member(BoundaryPacketGroup &input)
                : MeshMember(MPIInfo(input.transfer.Cells().Communicator())), group(input) {}

            std::string Describe() const
            {
                auto description = DescribeBoundaryPackets(mpi, group.inputs, group.roles);
                description.bytes.push_back(char(group.transfer.IsCartesian()));
                return std::move(description.bytes);
            }

            // Host columns travel as one ragged row per boundary parent.
            // Child offsets are local indices. No identifier or epoch is
            // encoded into the real-valued payload.
            void Append(R::RowTransferPlan::KnownRows &joint, std::vector<size_t> &sourceLengths,
                        std::vector<size_t> &destinationLengths)
            {
                const auto &mesh = group.transfer.Mesh();
                DNDS_check_throw_info(&group.source.Mesh() == mesh.SourceMesh().get() &&
                                          &group.destination.Mesh() == mesh.DestinationMesh().get(),
                                      "boundary migration references a different mesh transition");
                old = Layout(group.source, *mesh.SourceMesh());
                next = Layout(group.destination, *mesh.DestinationMesh());
                // DescribeParentRows is local even for a standalone transition
                // without a prepared subgroup route. Retain its exact epochs.
                const auto rows = mesh.DescribeParentRows(Geom::EntityKind::Bnd);
                joint.dependencies.insert(joint.dependencies.end(), rows.dependencies.begin(), rows.dependencies.end());
                const auto append = [&](const Rows &layout, index count, const auto &order, auto &peers,
                                        auto &lengths, index &total)
                {
                    DNDS_check_throw_info(size_t(count) + 1 == layout.prefix.size() && order.size() == controlRanks.size(),
                                          "boundary migration parent extent changed");
                    const auto first = total;
                    // Runtime exchanges ragged lengths with int displacements.
                    DNDS_check_throw_info(count >= 0 && count <= std::numeric_limits<int>::max() - first,
                                          "joint boundary parent count exceeds MPI int displacement");
                    total += count;
                    for (index i = 0; i < count; ++i)
                        lengths.push_back(CheckedSize::Multiply(layout.prefix[i + 1] - layout.prefix[i], width));
                    for (size_t peer = 0; peer < order.size(); ++peer)
                        for (auto row : order[peer])
                        {
                            DNDS_check_throw_info(row >= 0 && row < count, "invalid boundary parent row");
                            peers.at(controlRanks[peer]).push_back(first + row);
                        }
                    return first;
                };
                firstSource = append(old, rows.sourceRows, rows.send, joint.send, sourceLengths, joint.sourceRows);
                firstDestination = append(next, rows.destinationRows, rows.receive, joint.receive, destinationLengths, joint.destinationRows);
            }

            template <class View>
            void Pack(View out) const
            {
                const auto values = [&](index i, index j) -> real &
                {
                    const auto &row = old.rows[i];
                    return out(firstSource + row.parent, row.offset * width + j);
                };
                for (index i = 0; i < index(old.rows.size()); ++i)
                {
                    for (int d = 0; d < 3; ++d)
                    {
                        values(i, d) = old.rows[i].geometry.point[d];
                        values(i, d + 3) = old.rows[i].geometry.normal[d];
                    }
                    values(i, 6) = old.rows[i].center;
                }
                for (const auto &field : columns)
                {
                    const auto quad = field.oldQuad.To(R::Device::Host());
                    const auto center = field.oldCenter.To(R::Device::Host());
                    const auto qr = quad.Read(), cr = center.Read();
                    const auto q = qr.View(), c = cr.View();
                    for (index i = 0; i < index(old.rows.size()); ++i)
                        for (index j = 0; j < field.width; ++j)
                            values(i, field.column + j) = old.rows[i].center ? c(old.rows[i].packet, j) : q(old.rows[i].packet, j);
                }
            }

            template <class View>
            void Unpack(View in)
            {
                const auto values = [&](index i, index j)
                {
                    const auto &row = next.rows[i];
                    return in(firstDestination + row.parent, row.offset * width + j);
                };
                std::vector<index> permutation(next.rows.size());
                for (size_t b = 0; b + 1 < next.prefix.size(); ++b)
                {
                    const auto begin = next.prefix[b], end = next.prefix[b + 1];
                    std::vector<bool> used(size_t(end - begin), false);
                    real span = 0;
                    for (index i = begin + 1; i < end; ++i)
                        for (int d = 0; d < 3; ++d)
                            span = std::max(span, std::abs(next.rows[i].geometry.point[d] - next.rows[begin].geometry.point[d]));
                    // A center-only parent has no distinct child to measure.
                    for (index i = begin; i < end; ++i)
                    {
                        const auto match = Detail::MatchBoundaryPoint(next.rows[i].geometry, span > 0 ? span : 1,
                                                                      values, begin, end, used);
                        used[size_t(match - begin)] = true;
                        permutation[i] = match;
                    }
                }
                for (auto &field : columns)
                {
                    auto quad = field.newQuad.To(R::Device::Host());
                    auto center = field.newCenter.To(R::Device::Host());
                    {
                        auto qw = quad.Write(), cw = center.Write();
                        const auto q = qw.View(), c = cw.View();
                        for (index i = 0; i < index(next.rows.size()); ++i)
                            for (index j = 0; j < field.width; ++j)
                                (next.rows[i].center ? c(next.rows[i].packet, j) : q(next.rows[i].packet, j)) =
                                    values(permutation[i], field.column + j);
                    }
                    field.newQuad.CopyFrom(quad, {group.destination.Device(), nullptr}).Wait();
                    field.newCenter.CopyFrom(center, {group.destination.Device(), nullptr}).Wait();
                    const auto bytes = IndexBounds::Multiply<uint64_t>(field.width, sizeof(real), "interface field bytes");
                    records.push_back(IndexBounds::Multiply<uint64_t>(next.rows.size(), bytes, "interface bytes"));
                }
            }

            void Publish()
            {
                const auto &inputs = group.inputs;
                for (size_t i = 0; i < inputs.size(); ++i)
                {
                    auto origins = inputs[i].InterfaceSources();
                    for (auto &origin : origins)
                    {
                        // Preserve identity without pinning old donor storage.
                        origin.routeOwner = std::make_shared<const uint64_t>(origin.routeGeneration);
                        origin.localDonor.reset();
                    }
                    group.destination.PublishBoundaryInputs(results[i], inputs[i].Time(), inputs[i].Epoch(), std::move(origins));
                }
            }
        };

        MPIInfo mpi;
        Geom::Setup::MeshGroup<Member> lanes;
        explicit BoundaryPacketBatch(const std::shared_ptr<R::CommunicationContext> &context,
                                     std::vector<std::optional<BoundaryPacketGroup>> &groups)
            : mpi(context->Communicator()), lanes(mpi, context, groups) {}
    };

    void Detail::BoundaryPacketGroup::Transfer(const std::shared_ptr<R::CommunicationContext> &control,
                                               std::vector<std::optional<BoundaryPacketGroup>> &groups)
    {
        BoundaryPacketBatch batch(control, groups);
        FiniteVolume::TransferAdmittedBoundaryPackets(batch);
    }

    void FiniteVolume::TransferAdmittedBoundaryPackets(Detail::BoundaryPacketBatch &batch)
    {
        auto &lanes = batch.lanes;
        R::RowTransferPlan::KnownRows joint;
        R::Array<real> packed, received;
        int needed = 0;
        MPI::LocalStage(batch.mpi, [&]
                        {
            std::vector<size_t> sourceLengths, destinationLengths;
            joint.send.resize(batch.mpi.size);
            joint.receive.resize(batch.mpi.size);
            for (Detail::BoundaryPacketBatch::Member &lane : lanes.members)
            {
                auto &results = lane.results;
                const auto &destination = lane.group.destination;
                const auto &source = lane.group.source;
                const auto &inputs = lane.group.inputs;
                const auto &workers = lane.group.workers;
                if (lane.group.transfer.IsCartesian())
                {
                    const auto noInterfaces = [](const FiniteVolume &owner)
                    {
                        for (const auto &point : owner.BoundaryFaces()) if (point.interface) return false;
                        for (const auto &point : owner.BoundaryPoints()) if (point.interface) return false;
                        return true;
                    };
                    DNDS_check_throw_info(destination.PreparedGeometry().IsCartesian() && source.PreparedGeometry().IsCartesian() &&
                                          noInterfaces(source) && noInterfaces(destination),
                                          "Cartesian redistribution does not support coupled interface receivers");
                    // Physical-only packets have no transported interface rows.
                    for (const auto &input : inputs)
                    {
                        source.ValidateBoundaryInputs(input, input.Time());
                        DNDS_check_throw_info(input.InterfaceSources().empty(), "Cartesian redistribution does not support coupled interface payloads");
                        results.emplace_back(destination.BuildBoundaryInputs(workers));
                    }
                    continue;
                }
                needed = 1;
                const auto add = [&](const auto &q, const auto &c, auto &nextQ, auto &nextC)
                {
                    const index n = q.Layout().Width();
                    DNDS_check_throw_info(c.Layout().Width() == n && nextQ.Layout().Width() == n && nextC.Layout().Width() == n,
                                          "interface migration changed packet width");
                    lane.columns.push_back({q, c, nextQ, nextC, lane.width, n});
                    lane.width = CheckedSize::Add(lane.width, n);
                };
                results.reserve(inputs.size());
                for (const auto &input : inputs)
                {
                    source.ValidateBoundaryInputs(input, input.Time());
                    auto &result = results.emplace_back(destination.BuildBoundaryInputs(workers));
                    DNDS_check_throw_info(bool(result._shields) == bool(input._shields) &&
                                          result._quadrature.PhysicalFieldNumber() == input._quadrature.PhysicalFieldNumber(),
                                          "interface migration changed packet layout");
                    for (index field = 0; field < input._quadrature.PhysicalFieldNumber(); ++field)
                        add(input._quadrature.PhysicalField(field).Owned(), input._faceCenters.PhysicalField(field).Owned(),
                            result._quadrature.PhysicalField(field).Owned(), result._faceCenters.PhysicalField(field).Owned());
                    if (input._shields)
                        add(input._shields->quadrature, input._shields->centers, result._shields->quadrature, result._shields->centers);
                }
                lane.Append(joint, sourceLengths, destinationLengths);
            }
            packed = R::Array<real>(R::RowLayout::Ragged(sourceLengths));
            received = R::Array<real>(R::RowLayout::Ragged(destinationLengths));
            auto write = packed.Write();
            for (const Detail::BoundaryPacketBatch::Member &lane : lanes.members)
                lane.Pack(write.View()); }, "boundary packet preparation failed on another rank");

        if (MPI::AllreduceValue<MPI::Reduction::Max>(needed, batch.mpi.comm))
        {
            // A destination may have the wrong child rule on just one rank.
            // Setup must reject this collectively even with hot-loop checks off.
            const auto checked = lanes.context->ChecksCollectivePreflight() ? lanes.context : lanes.context->WithPreflight(true);
            const auto route = R::RowTransferPlan::Known(checked, joint.sourceRows, joint.destinationRows,
                                                         std::move(joint.send), std::move(joint.receive), std::move(joint.dependencies));
            MPI::LocalStage(batch.mpi, [&]
                            { CFV::ParentRangeTransfer::ValidateParents(route); });
            // PayloadPlan checks every destination row length before posting.
            // The agreed positive packet width makes that an exact child-count
            // check and removes a second length exchange per parent.
            R::PayloadPlan(route, packed.Layout(), received.Layout(), R::ElementSchema::For<real>())
                .Bind(packed, received)
                .Begin()
                .Wait();
        }
        MPI::LocalStage(batch.mpi, [&]
                        {
            auto read = received.Read();
            for (Detail::BoundaryPacketBatch::Member &lane : lanes.members)
                lane.Unpack(read.View());
            for (Detail::BoundaryPacketBatch::Member &lane : lanes.members)
                lane.Publish(); }, "boundary packet correspondence or publication failed on another rank");
        MPI::LocalStage(batch.mpi, [&]
                        {
            for (Detail::BoundaryPacketBatch::Member &lane : lanes.members)
                for (auto bytes : lane.records)
                    lane.group.transfer.Record("Cauchy/interface/frozen", bytes, true); }, "boundary packet migration records failed on another rank");
        for (Detail::BoundaryPacketBatch::Member &lane : lanes.members)
            lane.group.moved = std::move(lane.results);
    }

    void FiniteVolume::CollectReconstructionTransfer(FieldMigrationBatch &fields, size_t slot, ReconstructionState &destination,
                                                     const ReconstructionState &source, CFV::DerivedDataTransfer &transfer) const
    {
        DNDS_check_throw_info(destination.owner == _data && bool(destination.coefficients) == bool(source.coefficients) &&
                                  destination.distinctFinalized == source.distinctFinalized &&
                                  bool(destination.limitedVRHistory) == bool(source.limitedVRHistory),
                              "reconstruction migration changed representation");
        if (source.coefficients)
            fields.Add(slot, *this, transfer, *destination.coefficients, *source.coefficients);
        if (source.distinctFinalized && source.FinalizedCurrent())
            fields.Add(slot, *this, transfer, *destination.fluxCoefficients, *source.fluxCoefficients);
        if (source.limitedVRHistory)
            fields.Add(slot, *this, transfer, *destination.limitedVRHistory, *source.limitedVRHistory, "Cauchy/LVR/history");
    }

    void FiniteVolume::PublishReconstructionTransfer(ReconstructionState &destination, const ReconstructionState &source) const
    {
        DNDS_check_throw_info(destination.owner == _data, "foreign reconstruction migration destination");
        if (source.FinalizedCurrent())
            destination.PublishFinalized();
        else
        {
            destination.finalizedFrom.reset();
            destination.finalizedPublication.reset();
        }
        destination.newLimitedVRStage = source.newLimitedVRStage;
        destination.meanEpoch = source.meanEpoch;
    }
}
