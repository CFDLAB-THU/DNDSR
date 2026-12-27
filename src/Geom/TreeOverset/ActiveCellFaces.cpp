#include "ActiveCellFaces.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "DNDS/Runtime/Communication/PreparedContextBatch.hpp"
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
        bool allLocalActive = false;
        State(EntitySpace space, std::shared_ptr<const void> source, std::shared_ptr<const void> mask,
              std::function<void()> guard)
            : cells(std::move(space)), geometry(std::move(source)), masks(std::move(mask)), validate(std::move(guard)) {}

        void NameAllocations(const std::string &path) const
        {
            active.SetName(path + "/activeFlags", DNDS_ALLOCATION_SITE());
            owned.SetName(path + "/activeOwnedRows", DNDS_ALLOCATION_SITE());
            faces.SetName(path + "/incidences", DNDS_ALLOCATION_SITE());
            receivers.SetName(path + "/oversetReceivers", DNDS_ALLOCATION_SITE());
        }
    };

    ActiveCellFaces ActiveCellFaces::Prepare(
        std::shared_ptr<Runtime::CommunicationContext> context, EntitySpace cells,
        CellFaceIncidenceView incidence, std::vector<uint8_t> ownedActive,
        std::vector<int32_t> farZones, std::shared_ptr<const void> sourceGeometry,
        std::shared_ptr<const void> masks, std::function<void()> validateSource,
        InactiveBoundaryPolicy inactiveBoundary)
    {
        DNDS_check_throw_info(context, "active cell faces require a domain communication context");
        std::vector<std::optional<Input>> inputs;
        std::vector<std::vector<int32_t>> zones;
        context->LocalStage([&]
                            {
            inputs.emplace_back(Input{context->Communicator(), cells.WithCommunication(context), incidence, std::move(ownedActive),
                                      std::move(sourceGeometry), std::move(masks), std::move(validateSource)});
            zones.push_back(std::move(farZones)); });
        auto result = PrepareBatch(context, std::move(inputs), std::move(zones), std::move(inactiveBoundary));
        return std::move(*result.front());
    }

    std::vector<std::optional<ActiveCellFaces>> ActiveCellFaces::PrepareBatch(
        const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<Input>> inputs, std::vector<std::vector<int32_t>> farZones,
        InactiveBoundaryPolicy inactiveBoundary)
    {
        using Rows = Setup::EntityHaloRows<uint8_t, 1>;
        DNDS_check_throw_info(context, "missing coupling context");
        std::vector<std::optional<Rows>> fields;
        std::vector<std::optional<ActiveCellFaces>> results;
        Runtime::PreparedContextBatch retained(context->Communicator());
        std::vector<std::shared_ptr<Runtime::CommunicationContext>> owners;
        std::string signature;
        context->LocalStage([&]
                            {
            retained.Prepare(inputs.size());
            fields.resize(inputs.size());
            results.resize(inputs.size());
            owners.resize(inputs.size());
            DNDS_check_throw_info(inputs.size() == farZones.size() && !inputs.empty(), "invalid active-face slot list");
            DNDS_check_throw_info(inactiveBoundary.kind == InactiveBoundaryPolicy::Kind::Overset ||
                                      inactiveBoundary.kind == InactiveBoundaryPolicy::Kind::PhysicalSolid ||
                                      inactiveBoundary.kind == InactiveBoundaryPolicy::Kind::Classified,
                                  "invalid inactive-boundary policy");
            DNDS_check_throw_info(bool(inactiveBoundary.physicalZone) ==
                                      (inactiveBoundary.kind != InactiveBoundaryPolicy::Kind::Overset),
                                  "physical-solid policy needs an explicit local zone callback");
            signature = std::to_string(int(inactiveBoundary.kind)) + "/" +
                        std::to_string(inactiveBoundary.identity) + "/" + std::to_string(inactiveBoundary.oversetZone);
            for(size_t i=0;i<inputs.size();++i)
            {
                auto &zones = farZones[i];
                std::sort(zones.begin(),zones.end());
                zones.erase(std::unique(zones.begin(),zones.end()),zones.end());
                signature += "|";
                for(const auto zone : zones)
                    signature += std::to_string(zone)+"/";
                if (!inputs[i]) continue;
                auto &input = *inputs[i];
                const auto &cells = input.cells;
                cells.Validate();
                DNDS_check_throw_info(cells.Kind() == EntityKind::Cell && input.ownedActive.size() == size_t(cells.NumOwned()),
                                      "active masks do not match owned cell order");
                DNDS_check_throw_info(input.sourceGeometry && input.masks && input.validateSource, "active mesh publications and guard are required");
                input.validateSource();
                input.incidence.ValidateDevice(Runtime::Device::Host());
                DNDS_check_throw_info(input.incidence.cellFaces.owned.RowCount() == size_t(cells.NumOwned()), "active incidence owned extent mismatch");
                auto &rows = fields[i].emplace(Rows{cells, input.domain, 1, {}});
                rows.values.reserve(size_t(cells.NumLocal()));
                for (auto bit : input.ownedActive)
                {
                    DNDS_check_throw_info(bit <= 1, "active mask is not Boolean");
                    rows.values.push_back({bit});
                }
            } });
        Setup::AgreeControl(context, signature);
        Setup::EntityHaloBatch::Exchange(context, fields);
        // Native meshes imported without a preparation context still need
        // a retained domain namespace for later boundary output. The shared
        // mask route cannot substitute for that namespace on disjoint ranks.
        // Membership and the missing-context flag were agreed by Exchange.
        for (size_t i = 0; i < inputs.size(); ++i)
            if (fields[i] && fields[i]->needsContext)
                retained.Post(i, inputs[i]->domain);
        retained.Wait();
        context->LocalStage([&]
                            {
            // Adopt the full round before fallible local classification.
            for (size_t i = 0; i < inputs.size(); ++i)
                if (fields[i] && fields[i]->needsContext)
                    owners[i] = retained.Take(i);
            for(size_t i=0;i<inputs.size();++i)
                if(auto &input=inputs[i])
                {
                    if (owners[i])
                        input->cells = input->cells.WithCommunication(owners[i]);
                    DNDS_check_throw_info(input->cells.Communication(), "missing active-face domain context");
                    auto &active = input->ownedActive;
                    active.reserve(fields[i]->values.size());
                    for(size_t j=active.size();j<fields[i]->values.size();++j)
                        active.push_back(fields[i]->values[j][0]);
                    results[i] = Classify(*input, farZones[i], active, inactiveBoundary);
                } });
        return results;
    }

    ActiveCellFaces ActiveCellFaces::Classify(Input &input, const std::vector<int32_t> &farZones,
                                              const std::vector<uint8_t> &active, const InactiveBoundaryPolicy &inactiveBoundary)
    {
        input.validateSource();
        const auto &cells = input.cells;
        const auto &incidence = input.incidence;
        auto result = std::make_shared<State>(cells, std::move(input.sourceGeometry), std::move(input.masks), std::move(input.validateSource));
        std::vector<index> owned;
        result->allLocalActive = std::all_of(active.begin(), active.end(), [](uint8_t flag)
                                             { return flag == 1; });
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
                    DNDS_check_throw_info(face >= 0 && face < index(incidence.faceCells.owned.RowCount() + incidence.faceCells.ghost.RowCount()),
                                          "active cell has an unavailable face");
                    const auto other = incidence.CellFaceOther(cell, face, rowsize(slot));
                    ActiveFaceIncidence item;
                    item.face = face;
                    item.slot = rowsize(slot);
                    item.zone = incidence.GetFaceZone(face);
                    item.back = incidence.CellIsFaceBack(cell, face, rowsize(slot));
                    const bool far = std::binary_search(farZones.begin(), farZones.end(), item.zone);
                    if (other == UnInitIndex)
                        item.kind = far ? ActiveFaceKind::OversetFar : ActiveFaceKind::PhysicalBoundary;
                    else
                    {
                        DNDS_check_throw_info(other >= 0 && other < cells.NumLocal(), "active cell neighbor closure is incomplete");
                        DNDS_check_throw_info(!far, "an overset far zone has two physical parents");
                        item.kind = active[size_t(other)] ? ActiveFaceKind::Neighbor : ActiveFaceKind::OversetHole;
                        if (item.kind == ActiveFaceKind::Neighbor)
                            item.neighbor = other;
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
                    if (item.IsOverset())
                        receivers.push_back({cell, item});
                }
            }
            offsets.push_back(faces.size());
        }
        result->active = Runtime::BuildArrayRows<uint8_t>(active.size(), [](size_t)
                                                          { return size_t(1); }, [&](size_t row, auto out)
                                                          { out[0] = active[row]; }, 1);
        result->owned = Runtime::BuildArrayRows<index>(owned.size(), [](size_t)
                                                       { return size_t(1); }, [&](size_t row, auto out)
                                                       { out[0] = owned[row]; }, 1);
        result->faces = Runtime::BuildArrayRows<ActiveFaceIncidence>(size_t(cells.NumOwned()), [&](size_t row)
                                                                     { return offsets[row + 1] - offsets[row]; }, [&](size_t row, auto out)
                                                                     { std::copy(faces.begin() + offsets[row], faces.begin() + offsets[row + 1], out.begin()); });
        result->receivers = Runtime::BuildArrayRows<ActiveFaceReceiver>(receivers.size(), [](size_t)
                                                                        { return size_t(1); }, [&](size_t row, auto out)
                                                                        { out[0] = receivers[row]; }, 1);
        result->NameAllocations("Geom/ActiveCellFaces");
        return ActiveCellFaces(std::move(result));
    }

    ActiveCellFaces ActiveCellFaces::Project(const Cartesian::CartesianCellNumbering &numbering) const
    {
        Validate();
        DNDS_check_throw_info(GetDevice() == Runtime::Device::Host(), "active-face projection requires host placement");
        DNDS_check_throw_info(Cells().SameOrder(numbering.Leaves()), "active faces and numbering have different leaf order");
        if (Cells().SameOrder(numbering.Cells()))
            return *this;
        const auto source = AcquireRead();
        const auto view = source.HostView();
        const auto &cells = numbering.Cells();
        for (index leaf = 0; leaf < view.localCells; ++leaf)
            DNDS_check_throw_info(!view.IsActive(leaf) || numbering.LeafToCell(leaf) != UnInitIndex,
                                  "active cell is excluded from compact numbering");
        auto result = std::make_shared<State>(cells, _state->geometry, _state->masks,
                                              [sourceState = _state, numbering]()
                                              {
                                                  sourceState->cells.Validate();
                                                  sourceState->validate();
                                                  numbering.Leaves().Validate();
                                                  numbering.Cells().Validate();
                                              });
        // Activity is unchanged by a projection. Numerical order has its
        // own identity (cells), checked independently by consumers such as pMG.
        result->identity = _state->identity;
        std::vector<index> owned;
        std::vector<ActiveFaceReceiver> receivers;
        std::vector<std::vector<ActiveFaceIncidence>> rows(size_t(cells.NumOwned()));
        std::vector<uint8_t> flags(size_t(cells.NumLocal()));
        for (index cell = 0; cell < cells.NumLocal(); ++cell)
        {
            const auto leaf = numbering.CellToLeaf(cell);
            flags[size_t(cell)] = view.IsActive(leaf);
            if (cell >= cells.NumOwned() || !flags[size_t(cell)])
                continue;
            DNDS_check_throw_info(leaf < view.ownedCells, "compact owned row maps to a ghost leaf");
            owned.push_back(cell);
            for (auto item : view.CellFaces(leaf))
            {
                if (item.kind == ActiveFaceKind::Neighbor)
                {
                    item.neighbor = numbering.LeafToCell(item.neighbor);
                    DNDS_check_throw_info(item.neighbor != UnInitIndex, "active neighbor is excluded from compact numbering");
                }
                rows[size_t(cell)].push_back(item);
                if (item.IsOverset())
                    receivers.push_back({cell, item});
            }
        }
        result->allLocalActive = std::all_of(flags.begin(), flags.end(), [](uint8_t flag)
                                             { return flag == 1; });
        result->active = Runtime::BuildArrayRows<uint8_t>(flags.size(), [](size_t)
                                                          { return size_t(1); }, [&](size_t row, auto out)
                                                          { out[0] = flags[row]; }, 1);
        result->owned = Runtime::BuildArrayRows<index>(owned.size(), [](size_t)
                                                       { return size_t(1); }, [&](size_t row, auto out)
                                                       { out[0] = owned[row]; }, 1);
        result->faces = Runtime::BuildArrayRows<ActiveFaceIncidence>(rows.size(), [&](size_t row)
                                                                     { return rows[row].size(); }, [&](size_t row, auto out)
                                                                     { std::copy(rows[row].begin(), rows[row].end(), out.begin()); });
        result->receivers = Runtime::BuildArrayRows<ActiveFaceReceiver>(receivers.size(), [](size_t)
                                                                        { return size_t(1); }, [&](size_t row, auto out)
                                                                        { out[0] = receivers[row]; }, 1);
        result->NameAllocations("Geom/Cartesian/ActiveSpace/ActiveCellFaces");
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
        return {ReadGeometryRows<1>(_active), ReadGeometryRows<1>(_owned), ReadIncidenceRows(_faces), ReadGeometryRows<1>(_receivers),
                _state->cells.NumOwned(), _state->cells.NumLocal(), _state->identity.get(), _state->allLocalActive};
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
