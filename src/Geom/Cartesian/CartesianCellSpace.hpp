#pragma once

#include "CartesianTreeMesh.hpp"
#include "Geom/Access/EntityField.hpp"

namespace DNDS::Geom::Cartesian
{
    struct CellActivityView
    {
        GeometryRows<uint8_t, 1> flags;
        const void *publicationIdentity = nullptr;
        DNDS_DEVICE_CALLABLE bool IsActive(index ownedCell) const { return flags(ownedCell, 0) != 0; }
        void ValidateDevice(Runtime::Device device) const
        {
            flags.ValidateDevice(device);
            DNDS_check_throw_info(publicationIdentity && flags.Width() == 1, "invalid activity read view");
        }
    };

    /// Immutable owned flags in one retained cell order. Copies share the
    /// same publication. Constructing a new mask always creates a new identity.
    class CellActivity
    {
        struct State
        {
            std::shared_ptr<const uint8_t> identity = std::make_shared<const uint8_t>(0);
            EntitySpace cells;
            std::shared_ptr<const std::vector<uint8_t>> flags;
            Runtime::Array<uint8_t> values;

            State(EntitySpace order, const std::vector<uint8_t> &values)
                : cells(std::move(order)), flags(std::make_shared<const std::vector<uint8_t>>(values)),
                  values(Runtime::BuildArrayRows<uint8_t>(values.size(), [](size_t)
                                                          { return size_t(1); }, [&](size_t row, auto out)
                                                          { out[0] = values[row]; }, 1)) {}
            State(const State &source, Runtime::Device device, Runtime::ExecutionContext context)
                : identity(source.identity), cells(source.cells), flags(source.flags), values(source.values.To(device, context)) {}
        };
        std::shared_ptr<const State> _state;
        explicit CellActivity(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        class Read
        {
            friend class CellActivity;
            std::shared_ptr<const State> _state;
            std::unique_ptr<EntitySpace::NumberingRead> _numbering;
            Runtime::Array<uint8_t>::ReadLease _values;
            Runtime::ExecutionContext _context;
            Runtime::Completion _completion;
            bool _completed = false;
            Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context)
                : _state(std::move(state)), _numbering(std::make_unique<EntitySpace::NumberingRead>(_state->cells.ReadNumbering())),
                  _values(_state->values.Read(context)), _context(context)
            {
                View().ValidateDevice(context.device);
            }

        public:
            Read(const Read &) = delete;
            Read(Read &&) noexcept = default;
            ~Read()
            {
                try
                {
                    Wait();
                }
                catch (...)
                {
                }
            }
            CellActivityView View() const DNDS_LIFETIME_BOUND
            {
                DNDS_check_throw_info(_state && !_completed, "activity read was moved or sealed");
                return {ReadGeometryRows<1>(_values), _state->identity.get()};
            }
            CellActivityView HostView() const DNDS_LIFETIME_BOUND
            {
                DNDS_check_throw_info(_context.device == Runtime::Device::Host(), "activity HostView requires CPU placement");
                return View();
            }
            void Complete(Runtime::Completion completion)
            {
                DNDS_check_throw_info(_state && !_completed && completion.Matches(_context), "activity completion context mismatch or already attached");
                _completion = std::move(completion);
                _completed = true;
                _values.Complete(_completion);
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

        CellActivity(EntitySpace cells, const std::vector<uint8_t> &flags)
        {
            cells.Validate();
            DNDS_check_throw_info(cells.Kind() == EntityKind::Cell && flags.size() == size_t(cells.NumOwned()),
                                  "activity requires one flag per owned cell");
            for (auto flag : flags)
                DNDS_check_throw_info(flag <= 1, "invalid Cartesian activity flag");
            _state = std::make_shared<State>(std::move(cells), flags);
        }
        const EntitySpace &Cells() const { return _state->cells; }
        const std::vector<uint8_t> &Flags() const
        {
            DNDS_check_throw_info(GetDevice() == Runtime::Device::Host(), "activity Flags requires CPU placement; acquire a placed read");
            return *_state->flags;
        }
        std::shared_ptr<const void> Publication() const { return _state->identity; }
        Runtime::Device GetDevice() const { return _state->values.GetDevice(); }
        CellActivity Placed(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            ValidateFor(Cells());
            DNDS_check_throw_info(device.IsValid() && context.device == (device == Runtime::Device::Host() ? GetDevice() : device),
                                  "activity placement requires the transfer device context");
            return device == GetDevice() ? *this : CellActivity(std::make_shared<State>(*_state, device, context));
        }
        Read AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            ValidateFor(Cells());
            DNDS_check_throw_info(context.device == GetDevice(), "activity read requires a matching placement");
            return Read(_state, context);
        }
        void ValidateFor(const EntitySpace &space) const
        {
            DNDS_check_throw_info(_state && Cells().SameOrder(space), "activity belongs to a different cell space");
        }
    };

    /// Native cell/field association for one immutable Cartesian publication.
    /// Owned rows are curve ordered; ghost rows use ascending owner/local order,
    /// exactly matching the mesh view and ordinary EntitySpace halo routes.
    /// No dummy UnstructuredMesh or global entity list is constructed.
    template <int dim>
    class CartesianCellSpace
    {
        friend class CartesianSpaceBatch;
        struct State
        {
            std::shared_ptr<const uint8_t> identity = std::make_shared<const uint8_t>(0);
            CartesianTreeMesh<dim> mesh;
            EntitySpace cells;
            State(CartesianTreeMesh<dim> source, EntitySpace space) : mesh(std::move(source)), cells(std::move(space)) {}
        };
        std::shared_ptr<const State> _state;
        explicit CartesianCellSpace(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        static CartesianCellSpace Build(CartesianTreeMesh<dim> mesh)
        {
            const auto &tree = mesh.Topology();
            const auto context = tree.Context();
            const auto counts = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{uint64_t(tree.OwnedCount())});
            std::vector<index> offsets;
            std::vector<index> ghosts;
            context->LocalStage([&]
                                {
                offsets.push_back(0);
                for (const auto &count : counts)
                {
                    DNDS_check_throw_info(count[0] <= uint64_t(INT64_MAX - offsets.back()), "Cartesian cell numbering overflow");
                    offsets.push_back(offsets.back() + index(count[0]));
                }
                const auto read = mesh.AcquireRead();
                const auto view = read.HostView();
                ghosts.reserve(size_t(view.localCells-view.ownedCells));
                for (index row = 0; row < view.localCells; ++row)
                {
                    const auto owner = view.cellOwners(row,0), local = view.cellOwners(row,1);
                    DNDS_check_throw_info(owner >= 0 && owner < tree.Size() && local >= 0 &&
                        local < offsets[size_t(owner)+1]-offsets[size_t(owner)], "invalid Cartesian cell owner row");
                    if (row < view.ownedCells)
                        DNDS_check_throw_info(owner == tree.Rank() && local == row, "Cartesian owned order differs from tree");
                    else
                    {
                        DNDS_check_throw_info(owner != tree.Rank(), "Cartesian ghost is locally owned");
                        const auto global = offsets[size_t(owner)] + local;
                        DNDS_check_throw_info(ghosts.empty() || ghosts.back() < global, "Cartesian ghost order is not canonical");
                        ghosts.push_back(global);
                    }
                } });
            auto cells = EntitySpace::CreateOwned(EntityKind::Cell, MPIInfo(context->Communicator()), tree.OwnedCount())
                             .WithCommunication(context)
                             .WithGhosts(ghosts);
            std::shared_ptr<const State> result;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(cells.NumGhost() == index(ghosts.size()), "Cartesian field ghost extent changed");
                for (size_t row=0; row<ghosts.size(); ++row)
                    DNDS_check_throw_info(cells.LocalToGlobal(cells.NumOwned()+index(row)) == ghosts[row], "Cartesian field ghost order changed");
                result = std::make_shared<State>(std::move(mesh),std::move(cells)); });
            return CartesianCellSpace(std::move(result));
        }
        const EntitySpace &Cells() const { return _state->cells; }
        const CartesianTreeMesh<dim> &Mesh() const { return _state->mesh; }
        std::shared_ptr<const void> Publication() const { return _state->identity; }
        /// Place compact mesh input without rebuilding numbering or halo routes.
        /// Field payload placement remains the EntityField/Runtime caller's task.
        CartesianCellSpace Placed(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            auto mesh = Mesh().Placed(device, context);
            if (device == Mesh().GetDevice())
                return *this;
            auto state = std::make_shared<State>(std::move(mesh), Cells());
            state->identity = _state->identity;
            return CartesianCellSpace(std::move(state));
        }
        void ValidateFor(const CartesianTreeMesh<dim> &mesh) const
        {
            Cells().Validate();
            // Retained tree identity includes topology and ownership. Root
            // geometry comes from the retained mesh, never another caller copy.
            DNDS_check_throw_info(mesh.Publication() == _state->mesh.Publication(), "Cartesian cell space belongs to another mesh publication");
        }
        /// Unique within this leaf publication and stable for an unchanged leaf
        /// across repartition. Use the FULL (level,anchor) key for AMR history:
        /// a parent and its first descendant can have the same interval begin.
        index OwnedRouteCellId(index row) const
        {
            const auto &tree = Mesh().Topology();
            const auto code = tree.Codec().Interval(tree.OwnedNode(row)).begin;
            DNDS_check_throw_info(code <= uint64_t(INT64_MAX), "Cartesian route cell identity overflow");
            return index(code);
        }
        template <class T>
        EntityField<T> BuildField(index width, index stride = -1) const
        {
            Cells().Validate();
            DNDS_check_throw_info(width > 0 && (stride == -1 || stride >= width), "invalid Cartesian field layout");
            return EntityField<T>(Cells(), Runtime::Array<T>(Runtime::RowLayout::Dense(size_t(Cells().NumOwned()), width,
                                                                                       stride == -1 ? width : stride)));
        }
    };
}
