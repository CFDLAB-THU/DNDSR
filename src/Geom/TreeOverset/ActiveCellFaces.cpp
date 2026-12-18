#include "ActiveCellFaces.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <algorithm>

namespace DNDS::Geom::TreeOverset
{
    struct ActiveCellFaces::State
    {
        std::shared_ptr<const uint8_t> identity = std::make_shared<const uint8_t>(0);
        EntitySpace cells;
        std::shared_ptr<const void> geometry, masks;
        std::function<void()> validate;
        Runtime::Array<uint8_t> active;
        Runtime::Array<index> owned;
        Runtime::Array<ActiveFaceIncidence> faces;
        Runtime::Array<ActiveFaceReceiver> receivers;
        State(EntitySpace space, std::shared_ptr<const void> source, std::shared_ptr<const void> mask,
              std::function<void()> guard)
            : cells(std::move(space)), geometry(std::move(source)), masks(std::move(mask)), validate(std::move(guard)) {}
    };

    ActiveCellFaces ActiveCellFaces::Prepare(
        std::shared_ptr<Runtime::CommunicationContext> context, EntitySpace cells,
        CellFaceIncidenceView incidence, std::vector<uint8_t> ownedActive,
        std::vector<int32_t> farZones, std::shared_ptr<const void> sourceGeometry,
        std::shared_ptr<const void> masks, std::function<void()> validateSource,
        InactiveBoundaryPolicy inactiveBoundary)
    {
        DNDS_check_throw_info(context, "active cell faces require a domain communication context");
        context->LocalStage([&]
                            {
            cells.Validate();
            DNDS_check_throw_info(cells.Kind() == EntityKind::Cell && ownedActive.size() == size_t(cells.NumOwned()),
                                  "active masks do not match owned cell order");
            DNDS_check_throw_info(sourceGeometry && masks && validateSource, "active mesh publications and guard are required");
            validateSource();
            incidence.ValidateDevice(Runtime::Device::Host());
            DNDS_check_throw_info(incidence.cellFaces.owned.RowCount() == size_t(cells.NumOwned()), "active incidence owned extent mismatch");
            for (auto bit : ownedActive) DNDS_check_throw_info(bit <= 1, "active mask is not Boolean");
            DNDS_check_throw_info(inactiveBoundary.kind == InactiveBoundaryPolicy::Kind::Overset ||
                                      inactiveBoundary.kind == InactiveBoundaryPolicy::Kind::PhysicalSolid ||
                                      inactiveBoundary.kind == InactiveBoundaryPolicy::Kind::Classified,
                                  "invalid inactive-boundary policy");
            DNDS_check_throw_info(bool(inactiveBoundary.physicalZone) ==
                                      (inactiveBoundary.kind != InactiveBoundaryPolicy::Kind::Overset),
                                  "physical-solid policy needs an explicit local zone callback");
            std::sort(farZones.begin(), farZones.end());
            farZones.erase(std::unique(farZones.begin(), farZones.end()), farZones.end()); });
        Setup::AgreeControl(context, std::array<uint64_t, 1>{farZones.size()});
        for (const auto zone : farZones)
            Setup::AgreeControl(context, std::array<uint64_t, 1>{uint64_t(int64_t(zone))});
        Setup::AgreeControl(context, std::array<uint64_t, 3>{uint64_t(inactiveBoundary.kind), inactiveBoundary.identity, uint64_t(inactiveBoundary.oversetZone)});
        // WithCommunication checks congruence before any domain transfer and
        // preserves the exact cell order/maps, including empty-rank metadata.
        cells = cells.WithCommunication(context);
        Runtime::Array<uint8_t> values;
        context->LocalStage([&]
                            { values = Runtime::BuildArrayRows<uint8_t>(ownedActive.size(), [](size_t)
                                                                        { return size_t(1); }, [&](size_t row, auto out)
                                                                        { out[0] = ownedActive[row]; }, 1); });
        EntityField<uint8_t> field(cells, values);
        auto route = field.BuildHaloRoute(cells);
        auto binding = route.Bind(field, cells);
        auto operation = binding.Begin();
        operation.Wait();
        std::shared_ptr<State> result;
        context->LocalStage([&]
                            {
            validateSource();
            result = std::make_shared<State>(cells, std::move(sourceGeometry), std::move(masks), std::move(validateSource));
            const auto ghosts = binding.GhostValues().Read();
            std::vector<uint8_t> active(size_t(cells.NumLocal()));
            std::copy(ownedActive.begin(), ownedActive.end(), active.begin());
            for (index row = 0; row < cells.NumGhost(); ++row)
                active[size_t(cells.NumOwned()+row)] = ghosts.View()(row,0);
            std::vector<index> owned;
            std::vector<size_t> offsets{0};
            std::vector<ActiveFaceIncidence> faces;
            std::vector<ActiveFaceReceiver> receivers;
            for (index cell = 0; cell < cells.NumOwned(); ++cell)
            {
                if (active[size_t(cell)])
                {
                    owned.push_back(cell);
                    const auto cone = incidence.CellFaces(cell);
                    DNDS_check_throw_info(cone.size() <= size_t(INT32_MAX), "active face slot count overflow");
                    for (size_t slot = 0; slot < cone.size(); ++slot)
                    {
                        const auto face = cone[slot];
                        DNDS_check_throw_info(face >= 0 && face < index(incidence.faceCells.owned.RowCount()+incidence.faceCells.ghost.RowCount()),
                                              "active cell has an unavailable face");
                        const auto other = incidence.CellFaceOther(cell, face, rowsize(slot));
                        ActiveFaceIncidence item;
                        item.face = face; item.slot = rowsize(slot); item.zone = incidence.GetFaceZone(face);
                        item.back = incidence.CellIsFaceBack(cell, face, rowsize(slot));
                        const bool far = std::binary_search(farZones.begin(), farZones.end(), item.zone);
                        if (other == UnInitIndex)
                            item.kind = far ? ActiveFaceKind::OversetFar : ActiveFaceKind::PhysicalBoundary;
                        else
                        {
                            DNDS_check_throw_info(other >= 0 && other < cells.NumLocal(), "active cell neighbor closure is incomplete");
                            DNDS_check_throw_info(!far, "an overset far zone has two physical parents");
                            item.kind = active[size_t(other)] ? ActiveFaceKind::Neighbor : ActiveFaceKind::OversetHole;
                            if (item.kind == ActiveFaceKind::Neighbor) item.neighbor = other;
                            else if (inactiveBoundary.physicalZone)
                            {
                                const auto zone = inactiveBoundary.physicalZone(cell, face, other);
                                if (zone == 0 && inactiveBoundary.kind == InactiveBoundaryPolicy::Kind::Classified)
                                    item.zone = inactiveBoundary.oversetZone;
                                else
                                {
                                    DNDS_check_throw_info(zone > 0, "physical-solid face needs a positive BC zone");
                                    item.kind = ActiveFaceKind::PhysicalSolid;
                                    item.zone = zone;
                                }
                            }
                        }
                        faces.push_back(item);
                        if (item.IsOverset()) receivers.push_back({cell,item});
                    }
                }
                offsets.push_back(faces.size());
            }
            result->active = Runtime::BuildArrayRows<uint8_t>(active.size(), [](size_t) { return size_t(1); },
                [&](size_t row, auto out) { out[0] = active[row]; }, 1);
            result->owned = Runtime::BuildArrayRows<index>(owned.size(), [](size_t) { return size_t(1); },
                [&](size_t row, auto out) { out[0] = owned[row]; }, 1);
            result->faces = Runtime::BuildArrayRows<ActiveFaceIncidence>(size_t(cells.NumOwned()),
                [&](size_t row) { return offsets[row+1]-offsets[row]; },
                [&](size_t row, auto out) { std::copy(faces.begin()+offsets[row], faces.begin()+offsets[row+1], out.begin()); });
            result->receivers = Runtime::BuildArrayRows<ActiveFaceReceiver>(receivers.size(), [](size_t) { return size_t(1); },
                [&](size_t row, auto out) { out[0] = receivers[row]; }, 1); });
        return ActiveCellFaces(std::move(result));
    }

    void ActiveCellFaces::Validate() const
    {
        DNDS_check_throw_info(_state, "active cell faces were moved");
        _state->cells.Validate();
        _state->validate();
    }
    void ActiveCellFaces::ValidateFor(const EntitySpace &cells, const std::shared_ptr<const void> &geometry,
                                      const std::shared_ptr<const void> &masks) const
    {
        Validate();
        DNDS_check_throw_info(_state->cells.SameOrder(cells) && _state->geometry == geometry && _state->masks == masks,
                              "active cell faces belong to another geometry, order or mask publication");
    }
    const EntitySpace &ActiveCellFaces::Cells() const { return _state->cells; }
    index ActiveCellFaces::NumActiveOwned() const { return index(_state->owned.RowCount()); }
    index ActiveCellFaces::NumReceivers() const { return index(_state->receivers.RowCount()); }
    Runtime::Device ActiveCellFaces::GetDevice() const { return _state->active.GetDevice(); }
    std::shared_ptr<const void> ActiveCellFaces::Publication() const { return _state->identity; }
    ActiveCellFaces ActiveCellFaces::Placed(Runtime::Device device, Runtime::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(device.IsValid() && context.device == (device == Runtime::Device::Host() ? GetDevice() : device),
                              "active-face placement requires the transfer device context");
        if (device == GetDevice())
            return *this;
        auto target = std::make_shared<State>(*_state);
        target->active = _state->active.To(device, context);
        target->owned = _state->owned.To(device, context);
        target->faces = _state->faces.To(device, context);
        target->receivers = _state->receivers.To(device, context);
        return ActiveCellFaces(std::move(target));
    }
    ActiveCellFaces::Read ActiveCellFaces::AcquireRead(Runtime::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(context.device == GetDevice(), "active-face read requires a matching placement");
        return Read(_state, context);
    }
    ActiveCellFaces::Read::Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context)
        : _state(std::move(state)), _numbering(std::make_unique<EntitySpace::NumberingRead>(_state->cells.ReadNumbering())), _active(_state->active.Read(context)),
          _owned(_state->owned.Read(context)), _faces(_state->faces.Read(context)), _receivers(_state->receivers.Read(context)), _context(context)
    {
        View().ValidateDevice(context.device);
    }
    ActiveCellFaces::Read::~Read()
    {
        try
        {
            Wait();
        }
        catch (...)
        {
        }
    }
    ActiveCellFacesView ActiveCellFaces::Read::View() const
    {
        DNDS_check_throw_info(_state && !_completed, "active-face read was moved or sealed");
        return {_active.View(), _owned.View(), _faces.View(), _receivers.View(),
                _state->cells.NumOwned(), _state->cells.NumLocal(), _state->identity.get()};
    }
    ActiveCellFacesView ActiveCellFaces::Read::HostView() const
    {
        DNDS_check_throw_info(_context.device == Runtime::Device::Host(), "active-face HostView requires CPU placement");
        return View();
    }
    void ActiveCellFaces::Read::Complete(Runtime::Completion completion)
    {
        DNDS_check_throw_info(_state && !_completed && completion.Matches(_context), "active-face completion context mismatch or already attached");
        _completion = std::move(completion);
        _completed = true;
        _active.Complete(_completion);
        _owned.Complete(_completion);
        _faces.Complete(_completion);
        _receivers.Complete(_completion);
    }
    void ActiveCellFaces::Read::Wait()
    {
        if (!_state)
            return;
        if (!_completed)
            Complete(Runtime::Completion::Record(_context));
        _completion.Wait();
    }
}
