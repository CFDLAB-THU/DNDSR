#include "CartesianTreeMesh.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include <nlohmann/json.hpp>
#include "Geom/IO/HyperTreeGridOutput.hpp"
#include <numeric>
#include <set>

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        struct OutputNode
        {
            uint64_t key;
            index leaf; // -1 for an implicit ancestor
        };

        index BytesForBits(index bits) { return bits / 8 + (bits % 8 != 0); }

        // Split on byte boundaries so no two ranks modify the same packed byte.
        index CutRow(index total, int rank, int ranks)
        {
            const index bytes = BytesForBits(total);
            const index cut = (bytes / ranks) * rank + std::min<index>(rank, bytes % ranks);
            return cut == bytes ? total : cut * 8;
        }

        // Select exact quantiles of the occupied breadth-first keys. Only one
        // counter per cut is reduced. No rank replicates another rank's tree.
        std::vector<uint64_t> FileCuts(const std::vector<OutputNode> &sorted, index total, const MPIInfo &mpi)
        {
            std::vector<uint64_t> lo(size_t(mpi.size - 1));
            if (lo.empty())
                return lo;
            uint64_t last = sorted.empty() ? 0 : sorted.back().key;
            MPI_Allreduce(MPI_IN_PLACE, &last, 1, MPI_UINT64_T, MPI_MAX, mpi.comm);
            std::vector<uint64_t> hi(lo.size(), last + 1), mid(lo.size());
            std::vector<index> counts(lo.size()), targets(lo.size());
            for (size_t i = 0; i < lo.size(); ++i)
                targets[i] = CutRow(total, int(i) + 1, mpi.size);
            while (lo != hi)
            {
                for (size_t i = 0; i < lo.size(); ++i)
                {
                    mid[i] = lo[i] + (hi[i] - lo[i]) / 2;
                    counts[i] = std::upper_bound(sorted.begin(), sorted.end(), mid[i],
                                                 [](uint64_t key, const OutputNode &node)
                                                 { return key < node.key; }) -
                                sorted.begin();
                }
                MPI_Allreduce(MPI_IN_PLACE, counts.data(), mpi.size - 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
                for (size_t i = 0; i < lo.size(); ++i)
                    if (lo[i] != hi[i])
                    {
                        if (counts[i] > targets[i])
                            hi[i] = mid[i];
                        else
                            lo[i] = mid[i] + 1;
                    }
            }
            return lo;
        }
    }

    template <int dim>
    void CartesianTreeMesh<dim>::WriteHyperTreeGridVTKHDF(std::string filename, std::string series, double time,
                                                          const VTKHDFArrayList &cellArrays, const Runtime::Array<uint8_t> &holes,
                                                          bool includeHoles, const VTKHDFSettings &settings) const
    {
        const auto &tree = Topology();
        const auto context = tree.Context();
        const MPIInfo mpi(context->Communicator());
        const auto height = tree.Topology().Height();
        constexpr unsigned children = 1u << dim;
        HyperTreeGridSlab slab;
        slab.levelCounts.resize(height + 1);
        slab.dimensions[2] = dim == 3 ? 2 : 1;
        std::array<unsigned, children> worldChild{};
        std::vector<OutputNode> nodes;
        std::string schema;
        context->LocalStage([&]
                            {
            std::set<std::string> names{"Hole", "OwnerRank"};
            nlohmann::json fields = nlohmann::json::array();
            for (const auto &[name, field] : cellArrays)
            {
                DNDS_check_throw_info(!name.empty() && name != "." && name != ".." && name.find('/') == name.npos &&
                    name.find('\0') == name.npos && names.insert(name).second, "invalid or duplicate HyperTreeGrid field");
                const auto layout = field.Layout();
                DNDS_check_throw_info(field.GetDevice() == Runtime::Device::Host() && !layout.IsVariable() &&
                    layout.Width() > 0 && layout.Width() <= INT_MAX && field.RowCount() == tree.OwnedCount(),
                    "HyperTreeGrid expects fixed-width owned CPU cell arrays");
                fields.push_back({name, layout.Width()});
            }
            DNDS_check_throw_info(holes.GetDevice() == Runtime::Device::Host() && !holes.Layout().IsVariable() &&
                holes.Layout().Width() == 1 && holes.RowCount() == tree.OwnedCount(), "invalid HyperTreeGrid hole array");
            const auto flags = holes.Read();
            for (index row = 0; row < tree.OwnedCount(); ++row)
                DNDS_check_throw_info(flags.View()(row, 0) <= 1, "HyperTreeGrid holes must be binary");
            DNDS_check_throw_info(!filename.empty() && std::isfinite(time), "invalid HyperTreeGrid output path or time");
            schema = nlohmann::json::array({filename, series, time, includeHoles, fields, settings.chunkSize,
                settings.deflateLevel, settings.bitshuffleLZ4, settings.compression, settings.compressionLevel,
                settings.coll_on_data, settings.coll_on_meta, settings.sharedMesh}).dump();

            for (int world = 0; world < dim; ++world)
            {
                int axis = 0;
                for (; axis < dim && std::abs(Root().axes[world][axis]) != 1; ++axis) {}
                DNDS_check_throw_info(axis < dim, "HyperTreeGrid requires a world-axis-aligned root; use Quad/Hex output for a rotated frame");
                for (int other = 0; other < dim; ++other)
                    DNDS_check_throw_info(other == axis || Root().axes[world][other] == 0,
                                          "HyperTreeGrid requires an exact signed axis permutation");
                const bool flipped = Root().axes[world][axis] < 0;
                const double origin = Root().origin[world];
                slab.coordinates[world] = flipped ? std::array<double, 2>{origin - Root().side, origin}
                                                  : std::array<double, 2>{origin, origin + Root().side};
                for (unsigned child = 0; child < children; ++child)
                    worldChild[child] |= (((child >> axis) & 1u) ^ unsigned(flipped)) << world;
            }
            for (index row = 0; row < tree.OwnedCount(); ++row)
            {
                auto node = tree.OwnedNode(row);
                // Heap numbering orders levels first, then x-fast child families.
                uint64_t key = 0;
                for (unsigned depth = 1; depth <= node.level; ++depth)
                {
                    unsigned child = 0;
                    for (int axis = 0; axis < dim; ++axis)
                        child |= ((node.anchor[axis] >> (height - depth)) & 1u) << axis;
                    key = key * children + 1 + worldChild[child];
                }
                nodes.push_back({key, row});
                ++slab.levelCounts[node.level];
                // Each ancestor is emitted exactly once, by the unique leaf
                // sharing its native lower corner, even across rank boundaries.
                while (node.level && tree.Topology().Parent(node)->anchor == node.anchor)
                {
                    --node.level;
                    key = (key - 1) / children;
                    nodes.push_back({key, -1});
                    ++slab.levelCounts[node.level];
                }
            }
            std::sort(nodes.begin(), nodes.end(), [](auto a, auto b) { return a.key < b.key; }); });
        Runtime::Detail::IOAgree(schema, mpi, false);
        MPI_Allreduce(MPI_IN_PLACE, slab.levelCounts.data(), int(height + 1), DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        while (slab.levelCounts.back() == 0)
            slab.levelCounts.pop_back();
        slab.total = std::accumulate(slab.levelCounts.begin(), slab.levelCounts.end(), index(0));
        slab.offset = CutRow(slab.total, mpi.rank, mpi.size);
        const index local = CutRow(slab.total, mpi.rank + 1, mpi.size) - slab.offset;
        const auto cuts = FileCuts(nodes, slab.total, mpi);
        std::vector<std::vector<index>> destinations(mpi.size);
        Runtime::Array<uint64_t> headers;
        context->LocalStage([&]
                            {
            const auto flags = holes.Read();
            headers = Runtime::BuildArrayRows<uint64_t>(nodes.size(), [](size_t) { return 2; }, [&](size_t i, auto out)
            {
                const auto &node = nodes[i];
                const auto owner = std::upper_bound(cuts.begin(), cuts.end(), node.key) - cuts.begin();
                destinations[owner].push_back(index(i));
                out[0] = node.key;
                // 2 = refined. The source rank identifies the compute owner of each leaf.
                out[1] = node.leaf < 0 ? 2 : flags.View()(node.leaf, 0);
            }, 2); });
        const auto route = Runtime::SparseBatchExchange::Build(context, index(nodes.size()), std::move(destinations));
        const auto received = route.Exchange(headers);
        std::vector<index> order;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(local == received.RowCount(), "HyperTreeGrid output slab extent mismatch");
            const auto data = received.Read();
            order.resize(size_t(local));
            std::iota(order.begin(), order.end(), index(0));
            std::sort(order.begin(), order.end(), [&](index a, index b) { return data.View()(a, 0) < data.View()(b, 0); });
            const index descriptorBits = std::clamp(slab.total - slab.levelCounts.back() - slab.offset, index(0), local);
            slab.descriptors.resize(size_t(BytesForBits(descriptorBits)));
            if (!includeHoles) slab.mask.resize(size_t(BytesForBits(local)));
            slab.holes.resize(size_t(local));
            slab.owners.resize(size_t(local), -1);
            for (index row = 0; row < local; ++row)
            {
                const index src = order[size_t(row)];
                const auto flag = data.View()(src, 1);
                const auto bit = uint8_t(0x80u >> (row % 8));
                if (flag == 2)
                {
                    DNDS_check_throw_info(row < descriptorBits, "unexpected refined node on final HyperTreeGrid level");
                    slab.descriptors[size_t(row / 8)] |= bit;
                }
                else
                {
                    slab.holes[size_t(row)] = uint8_t(flag);
                    if (!includeHoles && flag) slab.mask[size_t(row / 8)] |= bit;
                    const auto &offsets = route.ReceiveOffsets();
                    slab.owners[size_t(row)] = int32_t(std::upper_bound(offsets.begin(), offsets.end(), src) - offsets.begin() - 1);
                }
            } });
        for (const auto &[name, field] : cellArrays)
        {
            Runtime::Array<real> send;
            const auto width = field.Layout().Width();
            context->LocalStage([&]
                                {
                const auto read = field.Read();
                send = Runtime::BuildArrayRows<real>(nodes.size(), [&](size_t) { return width; }, [&](size_t i, auto out)
                {
                    const auto leaf = nodes[i].leaf;
                    if (leaf < 0) std::fill(out.begin(), out.end(), std::numeric_limits<real>::quiet_NaN());
                    else std::copy_n(read.View()[leaf].begin(), width, out.begin());
                }, width); });
            const auto values = route.Exchange(send);
            context->LocalStage([&]
                                {
                const auto read = values.Read();
                slab.fields.emplace_back(name, Runtime::BuildArrayRows<real>(order.size(), [&](size_t) { return width; },
                    [&](size_t row, auto out) { std::copy_n(read.View()[order[row]].begin(), width, out.begin()); }, width)); });
        }
        WriteHyperTreeGridSlab(slab, mpi, std::move(filename), series, time, includeHoles, settings);
    }

    template void CartesianTreeMesh<2>::WriteHyperTreeGridVTKHDF(std::string, std::string, double,
                                                                 const VTKHDFArrayList &, const Runtime::Array<uint8_t> &, bool, const VTKHDFSettings &) const;
    template void CartesianTreeMesh<3>::WriteHyperTreeGridVTKHDF(std::string, std::string, double,
                                                                 const VTKHDFArrayList &, const Runtime::Array<uint8_t> &, bool, const VTKHDFSettings &) const;
}
