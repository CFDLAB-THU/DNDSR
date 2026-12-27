#include "Geom/IO/NativeMeshOutput.hpp"
#include "Geom/Refinement/NativeMeshExtraction.hpp"
#include "Geom/Setup/MeshCounts.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/OMP.hpp"
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>

namespace DNDS::Geom
{
    /// One detached layout. Only remote point occurrences require a reply.
    /// Nonperiodic volume connectivity already uses the source numbering.
    struct NativeMeshOutput::Member : Setup::MeshMember
    {
        const UnstructuredMeshState &source;
        bool boundary;
        MeshReadAccess read;
        EntitySpace nodes;
        NativeMeshOutput result;
        std::vector<Setup::MeshRecord> outgoing, received;
        // Each used point has its reference occurrence followed (after the
        // reference block) by transformed occurrences in ascending image order.
        std::vector<uint8_t> masks, images;
        std::vector<index> reference, extra;
        std::map<std::pair<index, uint8_t>, index> remote;

        explicit Member(const Input &input)
            : MeshMember(input.mpi), source(input.source), boundary(input.boundary),
              read(source.Snapshot(Runtime::Device::Host()).AcquireRead()), nodes(source.Entities(EntityKind::Node))
        {
            source.Validate();
        }

        std::string Describe() const
        {
            const auto view = read.HostView();
            std::ostringstream inventory;
            inventory << source.MeshNamespace() << ':' << view.Dimension() << ':' << view.IsPeriodic() << ':' << boundary;
            for (auto kind : {EntityKind::Node, EntityKind::Cell, EntityKind::Bnd})
            {
                const auto space = source.Entities(kind);
                EntitySpace::CheckCommunicator(space._mpi.comm, mpi.comm);
                for (auto count : space._global->RLengths())
                    inventory << ':' << count;
                inventory << '/';
            }
            if (view.IsPeriodic())
            {
                inventory << std::setprecision(std::numeric_limits<real>::max_digits10);
                const auto &periodic = view.Periodic();
                for (int frame = 0; frame < 4; ++frame)
                {
                    for (int j = 0; j < 9; ++j)
                        inventory << ':' << periodic.rotation[frame].map().data()[j];
                    for (int j = 0; j < 3; ++j)
                        inventory << ':' << periodic.translation[frame].map()[j] << ':' << periodic.rotationCenter[frame].map()[j];
                }
            }
            return inventory.str();
        }

        DNDS_LOCAL_OPERATOR void Select()
        {
            const auto view = read.HostView();
            const bool periodic = view.IsPeriodic();
            const bool compact = boundary || periodic;
            const auto numbering = nodes.ReadNumbering();
            NativeMeshExtraction::BoundaryCones surface;
            if (boundary)
                surface = NativeMeshExtraction::PhysicalBoundary(source, view);
            const auto count = boundary ? surface.boundaries.size() : size_t(source.NumOwned(EntityKind::Cell));
            result.types.resize(count);
            result.offsets.resize(count + 1);
            const auto element = [&](size_t row)
            { return boundary ? view.GetBndElement(index(surface.boundaries[row])) : view.GetCellElement(index(row)); };
            for (size_t row = 0; row < count; ++row)
                Elem::DispatchElementType(element(row).type, [&](auto traits)
                                          {
                    using T = decltype(traits);
                    result.types[row] = T::vtkCellType;
                    result.offsets[row + 1] = CheckedSize::Add(result.offsets[row], index(T::vtkNodeOrder.size())); });
            result.connectivity.resize(result.offsets.back());
            if (compact)
                images.resize(result.connectivity.size());
            OMP::ForSetupRows(0, index(count), [&](index i)
                              {
                const auto row = size_t(i);
                Elem::DispatchElementType(element(row).type, [&](auto traits)
                {
                    using T = decltype(traits);
                    for (size_t j = 0; j < T::vtkNodeOrder.size(); ++j)
                    {
                        const auto a = T::vtkNodeOrder[j];
                        const auto k = size_t(result.offsets[row]) + j;
                        result.connectivity[k] = boundary ? surface.nodes[row].at(a) : numbering.LocalToGlobal(view.CellNodes(i)[a]);
                        if (periodic)
                            images[k] = uint8_t(boundary ? surface.images[row].at(a) : view.CellNodePeriodicBits(i)[a]);
                    }
                }); });
            if (!compact)
                return;
            masks.assign(size_t(nodes.NumOwned()), boundary ? 0 : 1);
            for (size_t k = 0; k < images.size(); ++k)
            {
                const auto global = result.connectivity[k];
                const auto image = images[k];
                DNDS_check_throw_info(image < 8, "invalid periodic image in output");
                const auto [peer, row] = numbering.OwnerRow(global);
                if (peer == mpi.rank)
                    masks.at(row) |= uint8_t(1u | (1u << image));
                else if (remote.emplace(std::make_pair(global, image), UnInitIndex).second)
                    outgoing.push_back({peer, global, image});
            }
        }

        DNDS_LOCAL_OPERATOR void Count()
        {
            if (!boundary && !read.HostView().IsPeriodic())
            {
                result.pointSourceRows.resize(nodes.NumOwned());
                std::iota(result.pointSourceRows.begin(), result.pointSourceRows.end(), index(0));
                return;
            }
            const auto numbering = nodes.ReadNumbering();
            for (const auto &request : received)
            {
                const auto [owner, row] = numbering.OwnerRow(request.key);
                DNDS_check_throw_info(owner == mpi.rank && request.value >= 0 && request.value < 8, "invalid point request");
                masks.at(row) |= uint8_t(1u | (1u << request.value));
            }
            reference.assign(masks.size(), UnInitIndex);
            extra.resize(masks.size());
            for (size_t node = 0; node < masks.size(); ++node)
                if (masks[node])
                {
                    reference[node] = index(result.pointSourceRows.size());
                    result.pointSourceRows.push_back(index(node));
                }
            for (size_t node = 0; node < masks.size(); ++node)
            {
                extra[node] = index(result.pointSourceRows.size());
                for (unsigned image = 1; image < 8; ++image)
                    if (masks[node] & (1u << image))
                        result.pointSourceRows.push_back(index(node));
            }
        }

        index Label(index global, uint8_t image) const
        {
            const auto row = nodes.OwnerLocalRow(global);
            DNDS_check_throw_info(masks.at(row) & (1u << image), "unrequested output point");
            index label = image ? extra[row] : reference[row];
            for (unsigned bit = 1; bit < image; ++bit)
                label += (masks[row] >> bit) & 1;
            return result.nodeOffset + label;
        }

        DNDS_LOCAL_OPERATOR void Publish(const Setup::MeshCounts<3> &counts)
        {
            const auto [base, total] = counts.Prefix(*this);
            result.nodeOffset = base[0];
            result.cellOffset = base[1];
            result.globalNodes = total[0];
            result.globalCells = total[1];
            result.globalConnectivity = total[2];
            for (auto &offset : result.offsets)
                offset += base[2];
            const auto view = read.HostView();
            result.coordinates = Runtime::Array<real>(Runtime::RowLayout::Dense(index(result.pointSourceRows.size()), 3));
            auto write = result.coordinates.Write();
            const auto values = write.View<Runtime::FixedRows<3>>();
            OMP::ForSetupRows(0, nodes.NumOwned(), [&](index node)
                              {
                if (!masks.empty() && !masks[node]) return;
                const auto row = masks.empty() ? node : reference[node];
                const auto &coord = view.Coord(node);
                for (int j = 0; j < 3; ++j)
                    values(row,j) = coord[j];
                if (!view.IsPeriodic()) return;
                auto destination = extra[node];
                for (uint8_t image = 1; image < 8; ++image)
                    if (masks[node] & (1u << image))
                    {
                        const auto p = view.Periodic().GetCoordByBits(coord, NodePeriodicBits{image});
                        for (int j = 0; j < 3; ++j) values(destination,j) = p[j];
                        ++destination;
                    } });
            for (const auto &request : received)
                outgoing.push_back({request.peer, request.key, Label(request.key, uint8_t(request.value))});
            // Replies are returned in request order within each peer.
            received.clear();
        }

        DNDS_LOCAL_OPERATOR void Finish(const Setup::MeshCounts<3> &)
        {
            if (!boundary && !read.HostView().IsPeriodic())
                return;
            // A global node can have several remote images. Reconstruct
            // the unique request order from first occurrences.
            std::vector<size_t> next(mpi.size);
            std::vector<std::vector<Setup::MeshRecord>> replies(mpi.size);
            for (const auto &row : received)
                replies.at(row.peer).push_back(row);
            const auto numbering = nodes.ReadNumbering();
            for (size_t k = 0; k < images.size(); ++k)
            {
                auto &global = result.connectivity[k];
                const auto [owner, row] = numbering.OwnerRow(global);
                const auto image = images[k];
                if (owner == mpi.rank)
                    global = Label(global, image);
                else
                {
                    auto &label = remote.at({global, image});
                    if (label == UnInitIndex)
                    {
                        const auto &reply = replies[owner].at(next[owner]++);
                        DNDS_check_throw_info(reply.key == global && reply.value >= 0 && reply.value < result.globalNodes, "invalid output label");
                        label = reply.value;
                    }
                    global = label;
                }
            }
            for (int peer = 0; peer < mpi.size; ++peer)
                DNDS_check_throw_info(next[peer] == replies[peer].size(), "unused output label");
        }
    };

    std::vector<std::optional<NativeMeshOutput>> NativeMeshOutput::BuildBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<Input>> &inputs)
    {
        Setup::MeshGroup<Member> batch(control, context, inputs);
        using Records = Setup::MeshRecords<Member>;
        using Requests = Setup::MeshPhase<&Member::Select, Records, &Member::Count>;
        Setup::RunMeshPhases<Requests>(batch);
        Setup::MeshCounts<3> counts(batch, [](const Member &m)
                                    { return std::array<index, 3>{index(m.result.pointSourceRows.size()), index(m.result.types.size()), index(m.result.connectivity.size())}; });
        using Replies = Setup::MeshPhase<&Member::Publish, Records, &Member::Finish>;
        Setup::RunMeshPhases<Replies>(batch, counts);
        std::vector<std::optional<NativeMeshOutput>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for (Member &member : batch.members)
                results[member.slot].emplace(std::move(member.result)); });
        return results;
    }

    NativeMeshOutput NativeMeshOutput::Build(const UnstructuredMeshState &source, const MPIInfo &mpi)
    {
        auto context = Runtime::CommunicationContext::Duplicate(mpi.comm, !source.PreparationCommunication() ||
                                                                              source.PreparationCommunication()->ChecksCollectivePreflight());
        return std::move(*BuildBatch(mpi, context, {Input{source, mpi}}).front());
    }
}
