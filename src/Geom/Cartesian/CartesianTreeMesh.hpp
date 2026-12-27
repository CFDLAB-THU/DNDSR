#pragma once

#include "RootAgreement.hpp"
#include "CartesianMeshView.hpp"
#include "PeriodicAxes.hpp"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include "Geom/Access/MeshView.hpp"
#include "DNDS/Serializer/SerializerBase.hpp"
#include "Geom/IO/VTKHDFTypes.hpp"
#include <numeric>
#include <optional>
#include <tuple>

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    class CartesianActiveSpace;

    template <int dim>
    class CartesianTreeMesh
    {
        friend class CartesianActiveSpace<dim>;
        friend class CartesianSpaceBatch;
        using Tree = DyadicTree::DistributedDyadicTree<dim>;
        using Key = DyadicTree::DyadicNodeKey<dim>;
        struct ProjectedCellRows
        {
            Runtime::Array<uint32_t> keys;
            Runtime::Array<index> owners, faces, faceCells;
            Runtime::Array<uint8_t> offsets;
            Runtime::Array<NodePeriodicBits> bits;
        };
        struct State
        {
            // Logical geometry identity is unchanged by immutable placement.
            std::shared_ptr<const void> identity = std::make_shared<const uint8_t>(0);
            Tree tree;
            CartesianRoot<dim> root;
            PeriodicAxes<dim> periodic;
            std::array<int32_t, 2 * dim> boundaryZones{};
            index ownedFaces = 0;
            Runtime::Array<uint32_t> cells, faces;
            Runtime::Array<index> cellFaces, faceCells, cellOwners;
            Runtime::Array<uint8_t> sideOffsets, parentMaps;
            Runtime::Array<int32_t> faceOwners;
            Runtime::Array<int8_t> normalSigns;
            Runtime::Array<ElemInfo> faceInfo;
            Runtime::Array<NodePeriodicBits> cellFaceBits;
            bool projectedCells = false;
            explicit State(Tree input, CartesianRoot<dim> placement) : tree(std::move(input)), root(placement) {}
        };
        std::shared_ptr<const State> _state;
        explicit CartesianTreeMesh(std::shared_ptr<const State> state) : _state(std::move(state)) {}

        // An active publication uses the same face order and metrics, with
        // cell references in its own numbering. Replace the shadowed arrays
        // before placement so only the selected topology reaches the device.
        CartesianTreeMesh WithProjectedCells(ProjectedCellRows rows, std::shared_ptr<const void> identity) const
        {
            auto state = std::make_shared<State>(*_state);
            state->identity = std::move(identity);
            state->cells = std::move(rows.keys);
            state->cellOwners = std::move(rows.owners);
            state->cellFaces = std::move(rows.faces);
            state->faceCells = std::move(rows.faceCells);
            state->sideOffsets = std::move(rows.offsets);
            state->cellFaceBits = std::move(rows.bits);
            state->projectedCells = true;
            return CartesianTreeMesh(std::move(state));
        }

    public:
        class Read
        {
            friend class CartesianTreeMesh;
            std::shared_ptr<const State> _state;
            Runtime::Array<uint32_t>::ReadLease _cells, _faces;
            Runtime::Array<index>::ReadLease _cellFaces, _faceCells, _cellOwners;
            Runtime::Array<uint8_t>::ReadLease _sideOffsets, _parentMaps;
            Runtime::Array<int32_t>::ReadLease _faceOwners;
            Runtime::Array<int8_t>::ReadLease _normalSigns;
            Runtime::Array<ElemInfo>::ReadLease _faceInfo;
            std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> _cellFaceBits;
            Runtime::ExecutionContext _context;
            Runtime::Completion _completion;
            bool _completed = false;
            explicit Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context)
                : _state(std::move(state)), _cells(_state->cells.Read(context)), _faces(_state->faces.Read(context)),
                  _cellFaces(_state->cellFaces.Read(context)), _faceCells(_state->faceCells.Read(context)), _cellOwners(_state->cellOwners.Read(context)),
                  _sideOffsets(_state->sideOffsets.Read(context)), _parentMaps(_state->parentMaps.Read(context)),
                  _faceOwners(_state->faceOwners.Read(context)), _normalSigns(_state->normalSigns.Read(context)), _faceInfo(_state->faceInfo.Read(context)),
                  _context(context)
            {
                if (_state->periodic.Mask())
                    _cellFaceBits.emplace(_state->cellFaceBits.Read(context));
                View().ValidateDevice(context.device);
            }

        public:
            Read(const Read &) = delete;
            Read &operator=(const Read &) = delete;
            Read(Read &&) noexcept = default;
            Read &operator=(Read &&) = delete;
            ~Read()
            {
                // Keep topology and CSR metadata until the acquisition stream,
                // or an explicitly attached joined completion, has finished.
                try
                {
                    Wait();
                }
                catch (...)
                {
                }
            }
            CartesianMeshKernelView<dim> View() const DNDS_LIFETIME_BOUND
            {
                DNDS_check_throw_info(_state && !_completed, "Cartesian read was moved or sealed");
                return {ReadGeometryRows<dim + 1>(_cells), ReadGeometryRows<dim + 2>(_faces), ReadIncidenceRows(_cellFaces),
                        ReadGeometryRows<2>(_faceCells), ReadGeometryRows<2>(_cellOwners), ReadGeometryRows<2 * dim + 1>(_sideOffsets),
                        ReadGeometryRows<4>(_parentMaps), ReadGeometryRows<1>(_faceOwners), ReadGeometryRows<1>(_normalSigns), ReadGeometryRows<1>(_faceInfo),
                        _state->root, _state->tree.Topology().Height(), _state->cellFaces.RowCount(),
                        _state->cellOwners.RowCount(), _state->ownedFaces, _state->faces.RowCount(), _state->tree.Generation(), _state->identity.get(),
                        _cellFaceBits ? ReadIncidenceRows(*_cellFaceBits) : IncidenceRows<NodePeriodicBits>{}, _state->periodic, _state->projectedCells};
            }
            CartesianMeshView<dim> HostView() const DNDS_LIFETIME_BOUND
            {
                DNDS_check_throw_info(_context.device == Runtime::Device::Host(), "HostView requires a host Cartesian read");
                return CartesianMeshView<dim>(View());
            }
            CartesianMeshKernelView<dim> DeviceView() const DNDS_LIFETIME_BOUND
            {
                DNDS_check_throw_info(_context.device.IsValid() && _context.device != Runtime::Device::Host(),
                                      "DeviceView requires a placed Cartesian read");
                return View();
            }
            /// Seal after the last submission. The completion must cover the
            /// acquisition stream and every other stream using the view.
            void Complete(Runtime::Completion completion)
            {
                DNDS_check_throw_info(_state && !_completed && completion.Matches(_context),
                                      "Cartesian completion context mismatch or already attached");
                _completion = std::move(completion);
                _completed = true;
                std::apply([&](auto &...lease)
                           { (lease.Complete(_completion), ...); },
                           std::tie(_cells, _faces, _cellFaces, _faceCells, _cellOwners,
                                    _sideOffsets, _parentMaps, _faceOwners, _normalSigns, _faceInfo));
                if (_cellFaceBits)
                    _cellFaceBits->Complete(_completion);
            }
            void Wait()
            {
                if (!_state)
                    return;
                if (!_completed)
                    Complete(Runtime::Completion::Record(_context));
                _completion.Wait();
            }
        };

        static CartesianTreeMesh Build(Tree tree, CartesianRoot<dim> root,
                                       DyadicTree::TreeQueryCounters *queries = nullptr,
                                       std::array<int32_t, 2 * dim> boundaryZones = {},
                                       PeriodicAxes<dim> periodic = {},
                                       const DyadicTree::LeafFaceContacts<dim> *prepared = nullptr)
        {
            const auto context = tree.Context();
            root = AgreeRoot(context, root);
            Setup::AgreeControl(context, std::array<uint64_t, 1>{periodic.Mask()});
            context->LocalStage([&]
                                {
                for (auto zone : boundaryZones)
                    DNDS_check_throw_info(zone >= 0, "Cartesian root boundary zones must be nonnegative"); });
            auto zoneLower = boundaryZones, zoneUpper = boundaryZones;
            MPI::AllreduceInPlace<MPI::Reduction::Min>(zoneLower, context->Communicator());
            MPI::AllreduceInPlace<MPI::Reduction::Max>(zoneUpper, context->Communicator());
            context->Preflight(zoneLower == zoneUpper, "Cartesian boundary zones differ between ranks");
            // A rank-local hit is insufficient. Every rank must either reuse
            // the final balance pass or participate in the fresh collective.
            const bool match = prepared && prepared->Matches(tree, periodic.Mask());
            DyadicTree::LeafFaceContacts<dim> discovered;
            DyadicTree::BalanceCounters measured;
            if (!MPI::AllreduceValue<MPI::Reduction::Min>(int(match), context->Communicator()))
            {
                tree.Balance(DyadicTree::BalanceMode::Face, 0, &measured, false, periodic.Mask(), &discovered);
                prepared = &discovered;
            }
            std::shared_ptr<State> state;
            context->LocalStage([&]
                                { state = AssembleLocal(tree, root, boundaryZones, periodic, *prepared); });
            if (queries)
                *queries = measured.queries;
            return CartesianTreeMesh(std::move(state));
        }

    private:
        /// Construct the local publication after the builder has certified
        /// every oriented side. Repartition may follow existing contacts
        /// through a leaf permutation without another balance query.
        static std::shared_ptr<State> AssembleLocal(const Tree &tree, CartesianRoot<dim> root,
                                                    std::array<int32_t, 2 * dim> boundaryZones,
                                                    PeriodicAxes<dim> periodic,
                                                    const DyadicTree::LeafFaceContacts<dim> &adjacent)
        {
            auto state = std::make_shared<State>(tree, root);
            state->boundaryZones = boundaryZones;
            state->periodic = periodic;
            std::map<Key, index> cellIndex;
            std::vector<DyadicTree::LeafLocation<dim>> cells(size_t(tree.OwnedCount()));
            OMP::ForSetupRows(0, tree.OwnedCount(), [&](index row)
                              {
                const auto key = tree.OwnedNode(row);
                cells[size_t(row)] = {key, tree.Rank(), row}; });
            const auto insertNeighbor = [&](const auto &neighbor)
            {
                const auto inserted = cellIndex.emplace(neighbor.key, index(cells.size()));
                if (inserted.second)
                    cells.push_back(neighbor);
                else
                    DNDS_check_throw_info(cells[size_t(inserted.first->second)].owner == neighbor.owner &&
                                              cells[size_t(inserted.first->second)].local == neighbor.local,
                                          "inconsistent Cartesian ghost identity");
            };
            for (size_t side = 0; side < adjacent.SideCount(); ++side)
            {
                const auto &row = adjacent[side];
                for (unsigned slot = 0; slot < row.count; ++slot)
                    if (row.neighbors[slot].owner != tree.Rank())
                        insertNeighbor(row.neighbors[slot]);
            }
            // Canonical ghost order agrees with EntitySpace's ascending
            // rank-offset IDs. Owned rows remain the tree's curve order.
            std::sort(cells.begin() + tree.OwnedCount(), cells.end(), [](const auto &a, const auto &b)
                      { return std::tie(a.owner, a.local) < std::tie(b.owner, b.local); });
            for (size_t row = size_t(tree.OwnedCount()); row < cells.size(); ++row)
                cellIndex[cells[row].key] = index(row);
            struct DraftFace
            {
                FaceKey<dim> key;
                std::array<index, 2> cells{UnInitIndex, UnInitIndex};
                std::array<uint8_t, 4> maps{};
                int32_t owner = -1;
                int8_t sign = 1;
            };
            std::map<FaceKey<dim>, index> faceIndex;
            std::vector<DraftFace> patches;
            std::vector<std::vector<index>> incidence(size_t(tree.OwnedCount()));
            std::vector<std::vector<NodePeriodicBits>> incidenceBits(periodic.Mask() ? size_t(tree.OwnedCount()) : 0);
            std::vector<std::array<uint8_t, 2 * dim + 1>> offsets(size_t(tree.OwnedCount()));
            auto parentMap = [&](const Key &cell, unsigned side, const FaceKey<dim> &patch)
            {
                DNDS_check_throw_info(patch.level == cell.level || patch.level == cell.level + 1, "Cartesian face requires face 2:1 balance");
                uint8_t code = 0;
                if (patch.level > cell.level)
                {
                    code = 1;
                    unsigned bit = 0;
                    for (unsigned axis = 0; axis < unsigned(dim); ++axis)
                        if (axis != patch.axis)
                        {
                            if (patch.anchor[axis] != cell.anchor[axis])
                                code += uint8_t(1u << bit);
                            ++bit;
                        }
                }
                return std::array<uint8_t, 2>{uint8_t(side), code};
            };
            for (size_t query = 0; query < adjacent.SideCount(); ++query)
            {
                const index cell = index(query / (2 * dim));
                const unsigned side = unsigned(query % (2 * dim));
                const DyadicTree::FaceNeighborQuery<dim> request{cells[size_t(cell)].key, side / 2, bool(side % 2)};
                const auto box = tree.Bounds(request.node);
                const bool rootSide = request.upper ? box.upper[request.axis] == tree.Topology().LatticeSize() : box.lower[request.axis] == 0;
                const bool paired = rootSide && periodic.enabled[request.axis];
                const bool boundary = rootSide && !paired;
                const auto &row = adjacent[query];
                const size_t neighborCount = row.count;
                DNDS_check_throw_info(boundary ? neighborCount == 0 : (neighborCount == 1 || neighborCount == (1u << (dim - 1))),
                                      "Cartesian face has missing or unbalanced neighbors");
                offsets[size_t(cell)][side] = uint8_t(incidence[size_t(cell)].size());
                const size_t count = boundary ? 1 : neighborCount;
                for (size_t slot = 0; slot < count; ++slot)
                {
                    DraftFace patch;
                    patch.key.anchor = request.node.anchor;
                    patch.key.axis = uint8_t(request.axis);
                    patch.key.level = request.node.level;
                    patch.key.anchor[request.axis] = paired ? 0 : uint32_t(request.upper ? box.upper[request.axis] : box.lower[request.axis]);
                    if (boundary)
                    {
                        patch.cells[0] = cell;
                        patch.sign = request.upper ? 1 : -1;
                        patch.owner = tree.Rank();
                        const auto mapping = parentMap(request.node, side, patch.key);
                        patch.maps[0] = mapping[0];
                        patch.maps[1] = mapping[1];
                    }
                    else
                    {
                        const auto &other = row.neighbors[slot];
                        DNDS_check_throw_info(std::abs(int(other.key.level) - int(request.node.level)) <= 1, "unbalanced Cartesian face");
                        patch.key.level = std::max(request.node.level, other.key.level);
                        for (unsigned axis = 0; axis < unsigned(dim); ++axis)
                            if (axis != request.axis)
                                patch.key.anchor[axis] = std::max(request.node.anchor[axis], other.key.anchor[axis]);
                        patch.cells[request.upper ? 0 : 1] = cell;
                        patch.cells[request.upper ? 1 : 0] = other.owner == tree.Rank() ? other.local : cellIndex.at(other.key);
                        // Rank intervals are ordered, so the earlier leaf's owner is the smaller rank.
                        patch.owner = std::min(tree.Rank(), other.owner);
                        for (unsigned parent = 0; parent < 2; ++parent)
                        {
                            const auto mapping = parentMap(cells[size_t(patch.cells[parent])].key, 2 * request.axis + (parent == 0), patch.key);
                            patch.maps[2 * parent] = mapping[0];
                            patch.maps[2 * parent + 1] = mapping[1];
                        }
                    }
                    const auto inserted = faceIndex.emplace(patch.key, index(patches.size()));
                    if (inserted.second)
                        patches.push_back(patch);
                    else
                    {
                        const auto &previous = patches[size_t(inserted.first->second)];
                        DNDS_check_throw_info(previous.cells == patch.cells && previous.maps == patch.maps && previous.owner == patch.owner && previous.sign == patch.sign,
                                              "nonreciprocal Cartesian face publication");
                    }
                    incidence[size_t(cell)].push_back(inserted.first->second);
                    if (periodic.Mask())
                        incidenceBits[size_t(cell)].push_back(NodePeriodicBits{uint8_t(paired && !request.upper ? (1u << request.axis) : 0)});
                }
                DNDS_check_throw_info(incidence[size_t(cell)].size() <= 2 * dim * (1u << (dim - 1)), "Cartesian face incidence exceeds 2:1 bound");
                offsets[size_t(cell)][side + 1] = uint8_t(incidence[size_t(cell)].size());
            }
            std::vector<index> permutation(patches.size()), inverse(patches.size());
            std::iota(permutation.begin(), permutation.end(), index(0));
            std::sort(permutation.begin(), permutation.end(), [&](index a, index b)
                      {
                    const bool ownA = patches[size_t(a)].owner == tree.Rank(), ownB = patches[size_t(b)].owner == tree.Rank();
                    return ownA != ownB ? ownA : patches[size_t(a)].key < patches[size_t(b)].key; });
            state->ownedFaces = index(std::partition_point(permutation.begin(), permutation.end(), [&](index row)
                                                           { return patches[size_t(row)].owner == tree.Rank(); }) -
                                      permutation.begin());
            OMP::ForRows(0, index(permutation.size()), [&](index row)
                         { inverse[size_t(permutation[size_t(row)])] = row; });
            state->cells = Runtime::BuildArrayRows<uint32_t>(cells.size(), [](size_t)
                                                             { return dim + 1; }, [&](size_t row, auto out)
                                                             { std::copy(cells[row].key.anchor.begin(), cells[row].key.anchor.end(), out.begin()); out[dim] = cells[row].key.level; }, dim + 1);
            state->cellOwners = Runtime::BuildArrayRows<index>(cells.size(), [](size_t)
                                                               { return 2; }, [&](size_t row, auto out)
                                                               { out[0] = cells[row].owner; out[1] = cells[row].local; }, 2);
            state->cellFaces = Runtime::BuildArrayRows<index>(incidence.size(), [&](size_t row)
                                                              { return incidence[row].size(); }, [&](size_t row, auto out)
                                                              { for (size_t slot = 0; slot < incidence[row].size(); ++slot) out[index(slot)] = inverse[size_t(incidence[row][slot])]; });
            if (periodic.Mask())
                state->cellFaceBits = Runtime::BuildArrayRows<NodePeriodicBits>(incidenceBits.size(), [&](size_t row)
                                                                                { return incidenceBits[row].size(); }, [&](size_t row, auto out)
                                                                                { std::copy(incidenceBits[row].begin(), incidenceBits[row].end(), out.begin()); });
            state->sideOffsets = Runtime::BuildArrayRows<uint8_t>(offsets.size(), [](size_t)
                                                                  { return 2 * dim + 1; }, [&](size_t row, auto out)
                                                                  { std::copy(offsets[row].begin(), offsets[row].end(), out.begin()); }, 2 * dim + 1);
            state->faces = Runtime::BuildArrayRows<uint32_t>(patches.size(), [](size_t)
                                                             { return dim + 2; }, [&](size_t row, auto out)
                                                             {
                    const auto &key = patches[size_t(permutation[row])].key;
                    std::copy(key.anchor.begin(), key.anchor.end(), out.begin()); out[dim] = key.level; out[dim + 1] = key.axis; }, dim + 2);
            state->faceCells = Runtime::BuildArrayRows<index>(patches.size(), [](size_t)
                                                              { return 2; }, [&](size_t row, auto out)
                                                              { const auto &pair = patches[size_t(permutation[row])].cells; std::copy(pair.begin(), pair.end(), out.begin()); }, 2);
            state->parentMaps = Runtime::BuildArrayRows<uint8_t>(patches.size(), [](size_t)
                                                                 { return 4; }, [&](size_t row, auto out)
                                                                 { const auto &maps = patches[size_t(permutation[row])].maps; std::copy(maps.begin(), maps.end(), out.begin()); }, 4);
            state->faceOwners = Runtime::BuildArrayRows<int32_t>(patches.size(), [](size_t)
                                                                 { return 1; }, [&](size_t row, auto out)
                                                                 { out[0] = patches[size_t(permutation[row])].owner; }, 1);
            state->normalSigns = Runtime::BuildArrayRows<int8_t>(patches.size(), [](size_t)
                                                                 { return 1; }, [&](size_t row, auto out)
                                                                 { out[0] = patches[size_t(permutation[row])].sign; }, 1);
            state->faceInfo = Runtime::BuildArrayRows<ElemInfo>(patches.size(), [](size_t)
                                                                { return 1; }, [&](size_t row, auto out)
                                                                {
                    const auto &patch = patches[size_t(permutation[row])];
                    ElemInfo info;
                    info.setElemType(dim == 2 ? Elem::Line2 : Elem::Quad4);
                    info.zone = patch.cells[1] == UnInitIndex ? boundaryZones[patch.maps[0]] : INTERNAL_ZONE;
                    out[0] = info; }, 1);
            state->cells.SetName("Geom/Cartesian/TreeMesh/cellKeys", DNDS_ALLOCATION_SITE());
            state->faces.SetName("Geom/Cartesian/TreeMesh/faceKeys", DNDS_ALLOCATION_SITE());
            state->cellFaces.SetName("Geom/Cartesian/TreeMesh/cellFaces", DNDS_ALLOCATION_SITE());
            state->faceCells.SetName("Geom/Cartesian/TreeMesh/faceCells", DNDS_ALLOCATION_SITE());
            state->cellOwners.SetName("Geom/Cartesian/TreeMesh/cellOwners", DNDS_ALLOCATION_SITE());
            state->sideOffsets.SetName("Geom/Cartesian/TreeMesh/sideOffsets", DNDS_ALLOCATION_SITE());
            state->parentMaps.SetName("Geom/Cartesian/TreeMesh/parentMaps", DNDS_ALLOCATION_SITE());
            state->faceOwners.SetName("Geom/Cartesian/TreeMesh/faceOwners", DNDS_ALLOCATION_SITE());
            state->normalSigns.SetName("Geom/Cartesian/TreeMesh/faceNormalSigns", DNDS_ALLOCATION_SITE());
            state->faceInfo.SetName("Geom/Cartesian/TreeMesh/faceInfo", DNDS_ALLOCATION_SITE());
            if (periodic.Mask())
                state->cellFaceBits.SetName("Geom/Cartesian/TreeMesh/cellFacePeriodicBits", DNDS_ALLOCATION_SITE());
            return state;
        }

    public:
        /// Explicit immutable setup placement. Only compact topology is copied;
        /// no expanded per-cell metric or quadrature storage is introduced.
        /// Repeating the same placement shares the existing buffers. Reads never
        /// place data, allocate mirrors or synchronize a numerical producer.
        CartesianTreeMesh Placed(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            DNDS_check_throw_info(device.IsValid() &&
                                      context.device == (device == Runtime::Device::Host() ? GetDevice() : device),
                                  "Cartesian placement requires the transfer device context");
            if (device == GetDevice())
                return *this;
            auto state = std::make_shared<State>(*_state);
            const auto place = [&](auto member)
            { state.get()->*member = (_state.get()->*member).To(device, context); };
            place(&State::cells);
            place(&State::faces);
            place(&State::cellFaces);
            place(&State::faceCells);
            place(&State::cellOwners);
            place(&State::sideOffsets);
            place(&State::parentMaps);
            place(&State::faceOwners);
            place(&State::normalSigns);
            place(&State::faceInfo);
            if (_state->periodic.Mask())
                place(&State::cellFaceBits);
            return CartesianTreeMesh(std::move(state));
        }
        Runtime::Device GetDevice() const { return _state->cells.GetDevice(); }
        Read AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            DNDS_check_throw_info(context.device == GetDevice(), "Cartesian read requires an existing matching placement");
            return Read(_state, context);
        }
        const Tree &Topology() const { return _state->tree; }
        const CartesianRoot<dim> &Root() const { return _state->root; }
        const auto &BoundaryZones() const { return _state->boundaryZones; }
        const PeriodicAxes<dim> &Periodic() const { return _state->periodic; }
        /// Rebuild after adaptation/repartition without dropping root policy.
        /// Cell masks and fields still require their explicit transition route.
        CartesianTreeMesh Rebuilt(Tree replacement, DyadicTree::TreeQueryCounters *queries = nullptr) const
        {
            const auto context = Topology().Context();
            context->LocalStage([&]
                                { DNDS_check_throw_info(replacement.Context() == context &&
                                                            replacement.Topology().Height() == Topology().Topology().Height() &&
                                                            replacement.Codec().Ordering() == Topology().Codec().Ordering(),
                                                        "Cartesian topology replacement changes context, lattice or curve ordering"); });
            return Build(std::move(replacement), Root(), queries, BoundaryZones(), Periodic());
        }
        /// Collective compact owned-leaf checkpoint; holes are 0 active / 1 hole.
        /// Ghosts and conforming faces are reconstructed on read. No geometry is expanded.
        void WriteArchive(Serializer::SerializerBaseSSP serializer, const std::string &name,
                          const Runtime::Array<uint8_t> &holes,
                          DyadicTree::BalanceMode balance = DyadicTree::BalanceMode::Face) const;
        static CartesianTreeMesh ReadArchive(std::shared_ptr<Runtime::CommunicationContext> context,
                                             Serializer::SerializerBaseSSP serializer, const std::string &name, Runtime::Array<uint8_t> &holes,
                                             Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown,
                                             DyadicTree::BalanceMode *balance = nullptr);
        /// Output-only Quad4/Hex8 cells; cell arrays follow owned leaf order.
        /// Hole=1 is retained as data; includeHoles=false additionally sets the
        /// standard VTK hidden-cell ghost flag without changing array ordering.
        void WriteVTKHDF(std::string filename, std::string series, double time,
                         const VTKHDFArrayList &cellArrays, const Runtime::Array<uint8_t> &holes,
                         bool includeHoles = true, const VTKHDFSettings &settings = {},
                         std::shared_ptr<Runtime::CommunicationContext> outputContext = {}) const;
        /// Axis-aligned roots (including signed axis permutations). Writes one
        /// VTKHDF 2.4 tree with leaf Hole and OwnerRank arrays in VTK node order.
        void WriteHyperTreeGridVTKHDF(std::string filename, std::string series, double time,
                                      const VTKHDFArrayList &cellArrays, const Runtime::Array<uint8_t> &holes,
                                      bool includeHoles = true, const VTKHDFSettings &settings = {}) const;
        std::shared_ptr<const void> Publication() const { return _state->identity; }
    };
}
