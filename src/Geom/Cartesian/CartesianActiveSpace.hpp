#pragma once

#include "CartesianCellSpace.hpp"
#include "CartesianCellNumbering.hpp"

namespace DNDS::Geom::Cartesian
{
    /// A local numerical projection of one retained leaf publication. Face IDs
    /// and integration geometry remain in the original mesh order.
    template <int dim>
    class CartesianActiveSpace
    {
        using Mesh = CartesianTreeMesh<dim>;
        struct State
        {
            CartesianCellSpace<dim> leaves;
            CartesianCellNumbering numbering;
            Mesh numerical;
            State(CartesianCellSpace<dim> l, CartesianCellNumbering n)
                : leaves(std::move(l)), numbering(std::move(n)), numerical(leaves.Mesh()) {}
        };
        std::shared_ptr<const State> _state;
        explicit CartesianActiveSpace(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        class Read
        {
            std::shared_ptr<const State> _state;
            std::unique_ptr<EntitySpace::NumberingRead> _leafNumbering, _cellNumbering;
            typename Mesh::Read _mesh;
            friend class CartesianActiveSpace;
            Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context)
                : _state(std::move(state)),
                  _leafNumbering(std::make_unique<EntitySpace::NumberingRead>(_state->numbering.Leaves().ReadNumbering())),
                  _cellNumbering(std::make_unique<EntitySpace::NumberingRead>(_state->numbering.Cells().ReadNumbering())),
                  _mesh(_state->numerical.AcquireRead(context))
            {
            }

        public:
            Read(const Read &) = delete;
            Read(Read &&) noexcept = default;
            CartesianMeshKernelView<dim> View() const DNDS_LIFETIME_BOUND { return _mesh.View(); }
            void Complete(Runtime::Completion completion) { _mesh.Complete(std::move(completion)); }
            void Wait() { _mesh.Wait(); }
        };

        static CartesianActiveSpace Build(const CartesianCellSpace<dim> &leaves, const CartesianCellNumbering &numbering)
        {
            leaves.ValidateFor(leaves.Mesh());
            DNDS_check_throw_info(leaves.Mesh().GetDevice() == Runtime::Device::Host() &&
                                      leaves.Cells().SameOrder(numbering.Leaves()),
                                  "compact Cartesian numbering has a different leaf publication");
            numbering.Cells().Validate();
            auto state = std::make_shared<State>(leaves, numbering);
            if (numbering.IsIdentity())
                return CartesianActiveSpace(std::move(state));
            const auto read = leaves.Mesh().AcquireRead();
            const auto view = read.View();
            const auto &cells = numbering.Cells();
            std::vector<index> geometry(size_t(view.localCells), UnInitIndex);
            std::vector<index> inverse;
            inverse.reserve(size_t(view.localCells));
            for (index cell = 0; cell < cells.NumLocal(); ++cell)
            {
                const auto leaf = numbering.CellToLeaf(cell);
                DNDS_check_throw_info(leaf >= 0 && leaf < view.localCells && geometry[size_t(leaf)] == UnInitIndex &&
                                          numbering.LeafToCell(leaf) == cell &&
                                          ((cell < cells.NumOwned()) == (leaf < view.ownedCells)),
                                      "invalid compact Cartesian mapping");
                geometry[size_t(leaf)] = cell;
                inverse.push_back(leaf);
            }
            for (index leaf = 0; leaf < view.localCells; ++leaf)
                if (geometry[size_t(leaf)] == UnInitIndex)
                {
                    DNDS_check_throw_info(numbering.LeafToCell(leaf) == UnInitIndex, "inconsistent excluded Cartesian leaf");
                    geometry[size_t(leaf)] = index(inverse.size());
                    inverse.push_back(leaf);
                }
            typename Mesh::ProjectedCellRows rows;
            rows.keys = Runtime::BuildArrayRows<uint32_t>(inverse.size(), [](size_t)
                                                          { return dim + 1; }, [&](size_t row, auto out)
                                                          { for (int j = 0; j <= dim; ++j) out[j] = view.cellKeys(inverse[row], j); }, dim + 1);
            const auto cellNumbering = cells.ReadNumbering();
            rows.owners = Runtime::BuildArrayRows<index>(size_t(cells.NumLocal()), [](size_t)
                                                         { return 2; }, [&](size_t row, auto out)
                                                         { const auto owner = cellNumbering.OwnerRow(cellNumbering.LocalToGlobal(index(row))); out[0] = owner.first; out[1] = owner.second; }, 2);
            rows.faces = Runtime::BuildArrayRows<index>(size_t(cells.NumOwned()), [&](size_t row)
                                                        { return view.cellFaces[numbering.CellToLeaf(index(row))].size(); }, [&](size_t row, auto out)
                                                        { const auto in = view.cellFaces[numbering.CellToLeaf(index(row))]; std::copy(in.begin(), in.end(), out.begin()); });
            rows.offsets = Runtime::BuildArrayRows<uint8_t>(size_t(cells.NumOwned()), [](size_t)
                                                            { return 2 * dim + 1; }, [&](size_t row, auto out)
                                                            { for (int j = 0; j <= 2 * dim; ++j) out[j] = view.sideOffsets(numbering.CellToLeaf(index(row)), j); }, 2 * dim + 1);
            if (view.periodic.Mask())
                rows.bits = Runtime::BuildArrayRows<NodePeriodicBits>(size_t(cells.NumOwned()), [&](size_t row)
                                                                      { return view.cellFaceBits[numbering.CellToLeaf(index(row))].size(); }, [&](size_t row, auto out)
                                                                      { const auto in = view.cellFaceBits[numbering.CellToLeaf(index(row))]; std::copy(in.begin(), in.end(), out.begin()); });
            rows.faceCells = Runtime::BuildArrayRows<index>(size_t(view.localFaces), [](size_t)
                                                            { return 2; }, [&](size_t row, auto out)
                                                            { for (int j = 0; j < 2; ++j) { const auto leaf = view.faceCells(index(row), j); out[j] = leaf == UnInitIndex ? leaf : geometry.at(size_t(leaf)); } }, 2);
            rows.keys.SetName("Geom/Cartesian/ActiveSpace/cellKeys", DNDS_ALLOCATION_SITE());
            rows.owners.SetName("Geom/Cartesian/ActiveSpace/cellOwners", DNDS_ALLOCATION_SITE());
            rows.faces.SetName("Geom/Cartesian/ActiveSpace/cellFaces", DNDS_ALLOCATION_SITE());
            rows.faceCells.SetName("Geom/Cartesian/ActiveSpace/faceCells", DNDS_ALLOCATION_SITE());
            rows.offsets.SetName("Geom/Cartesian/ActiveSpace/sideOffsets", DNDS_ALLOCATION_SITE());
            if (leaves.Mesh().Periodic().Mask())
                rows.bits.SetName("Geom/Cartesian/ActiveSpace/cellFacePeriodicBits", DNDS_ALLOCATION_SITE());
            state->numerical = leaves.Mesh().WithProjectedCells(std::move(rows), numbering.Publication());
            return CartesianActiveSpace(std::move(state));
        }
        const CartesianCellNumbering &Numbering() const { return _state->numbering; }
        /// The canonical material source stays on the host for mesh queries
        /// and archives. AcquireRead uses the separate numerical publication.
        const CartesianCellSpace<dim> &LeafSpace() const { return _state->leaves; }
        Runtime::Device GetDevice() const { return _state->numerical.GetDevice(); }
        CartesianActiveSpace Placed(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            const auto current = GetDevice();
            DNDS_check_throw_info(device.IsValid() && context.device == (device == Runtime::Device::Host() ? current : device), "active Cartesian placement context mismatch");
            if (device == current)
                return *this;
            auto state = std::make_shared<State>(*_state);
            state->numerical = _state->numerical.Placed(device, context);
            return CartesianActiveSpace(std::move(state));
        }
        Read AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            DNDS_check_throw_info(_state && context.device == GetDevice(), "active Cartesian read placement mismatch");
            _state->numbering.Cells().Validate();
            _state->numbering.Leaves().Validate();
            return Read(_state, context);
        }
    };
}
