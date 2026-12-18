#include "Geom/Access/CellFaceIncidence.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/Unstructured/UnstructuredMeshSnapshot.hpp"
#include "Geom/TreeOverset/ActiveCellFaces.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include <mutex>

namespace DNDS::Geom
{
    namespace
    {
        template <class T>
        struct FrozenPair
        {
            Runtime::ArrayPair<T> values;
            typename Runtime::ArrayPair<T>::ReadLease read;
            FrozenPair(Runtime::ArrayPair<T> source, Runtime::Device device)
                : values(std::move(source)), read(values.ReadCombined({device, nullptr})) {}
            Runtime::PairReadView<T> View() const { return read.View(); }
            Runtime::ArrayPair<T> Placed(Runtime::Device device, Runtime::ExecutionContext context, const char *name) const
            {
                Runtime::ArrayPair<T> result{values.owned.To(device, context), values.ghost.To(device, context)};
                result.owned.SetName(std::string("Geom/cellFaceIncidences/") + name + "/owned", DNDS_ALLOCATION_SITE());
                result.ghost.SetName(std::string("Geom/cellFaceIncidences/") + name + "/ghost", DNDS_ALLOCATION_SITE());
                return result;
            }
            void Visit(const std::function<void(uint64_t, size_t, Runtime::Device)> &visitor) const
            {
                values.owned.SharedStorage()->VisitAllocations(visitor);
                values.ghost.SharedStorage()->VisitAllocations(visitor);
            }
        };
    }

    struct CellFaceIncidenceRead::Data
    {
        std::shared_ptr<UnstructuredMesh> source;
        Runtime::VersionStamp stamp;
        Runtime::Device device;
        FrozenPair<index> cellFaces, faceCells;
        FrozenPair<ElemInfo> faceInfo;
        std::optional<FrozenPair<NodePeriodicBits>> bits;
        std::optional<FrozenPair<index>> neighbors;
        std::shared_ptr<const Data> hostForPacking;
        mutable std::mutex packedMutex;
        mutable std::optional<Runtime::Array<index>> packedNeighbors;
        CellFaceIncidenceView view;

        Data(std::shared_ptr<UnstructuredMesh> mesh, Runtime::VersionStamp generation, Runtime::Device where,
             Runtime::ArrayPair<index> cells, Runtime::ArrayPair<index> faces, Runtime::ArrayPair<ElemInfo> info,
             std::optional<Runtime::ArrayPair<NodePeriodicBits>> images,
             std::optional<Runtime::ArrayPair<index>> neighborRows)
            : source(std::move(mesh)), stamp(std::move(generation)), device(where),
              cellFaces(std::move(cells), where), faceCells(std::move(faces), where), faceInfo(std::move(info), where)
        {
            if (images)
                bits.emplace(std::move(*images), where);
            if (neighborRows)
                neighbors.emplace(std::move(*neighborRows), where);
            view = {cellFaces.View(), faceCells.View(), bits ? bits->View() : Runtime::PairReadView<NodePeriodicBits>{},
                    faceInfo.View(), bool(bits), neighbors ? neighbors->View() : Runtime::PairReadView<index>{}};
            view.ValidateDevice(device);
        }
    };

    CellFaceIncidenceStorage CellFaceIncidenceStorage::Capture(std::shared_ptr<UnstructuredMesh> source)
    {
        DNDS_check_throw_info(source, "cell-face incidence capture requires a live mesh");
        // Normal semantic validation establishes ordered local incidences and
        // periodic side bits. This setup guard also excludes publication while
        // selecting shared handles from the authoritative host snapshot.
        const auto guard = source->AcquireRead(MeshReadRequirements::CellFlux());
        const auto native = source->CurrentNativeState();
        const auto &snapshot = native->Snapshot(Runtime::Device::Host());
        const auto &state = snapshot.Live();
        const auto &cells = state.relations[size_t(MeshRelation::CellFaces)];
        const auto &faces = state.relations[size_t(MeshRelation::FaceCells)];
        DNDS_check_throw_info(cells && faces && state.faceInfo &&
                                  (!state.semantics.isPeriodic || state.cellFacesPbi),
                              "canonical cell-face incidence publication is incomplete");
        auto data = std::make_shared<CellFaceIncidenceRead::Data>(source,
                                                                  source->versions.Stamp(Runtime::Change::Topology | Runtime::Change::Distribution | Runtime::Change::Layout | Runtime::Change::Interface),
                                                                  Runtime::Device::Host(), *cells, *faces, *state.faceInfo,
                                                                  state.semantics.isPeriodic ? state.cellFacesPbi : std::nullopt,
                                                                  state.relations[size_t(MeshRelation::CellFaceCells)]);
        return CellFaceIncidenceStorage(std::move(data));
    }

    CellFaceIncidenceStorage CellFaceIncidenceStorage::ActiveProjection(
        const TreeOverset::ActiveCellFaces &activity, int interfaceZone) const
    {
        DNDS_check_throw_info(_data && _data->device == Runtime::Device::Host() && interfaceZone > 0,
                              "active incidence needs host topology and a positive interface zone");
        const auto material = AcquireRead();
        const auto read = activity.AcquireRead();
        const auto active = read.HostView();
        const auto view = material.View();
        DNDS_check_throw_info(activity.Cells().SameOrder(_data->source->Entities(EntityKind::Cell)),
                              "active incidence cell order differs from the mesh");

        // Keep both material slot numbers, even for a cut with active parent 1.
        // The active owner publishes one numerical boundary. Both inactive
        // parents leave an unused face, with no work in either cell row.
        auto cells = _data->cellFaces.values;
        auto faces = _data->faceCells.values;
        auto info = _data->faceInfo.values;
        const auto cellWidth = [&](size_t cell)
        { return active.CellFaces(cell).size(); };
        cells.owned = Runtime::BuildArrayRows<index>(active.ownedCells, cellWidth, [&](size_t cell, auto out)
                                                     {
            for (const auto &item : active.CellFaces(cell))
            {
                DNDS_check_throw_info(item.face == view.CellFaces(cell)[item.slot] &&
                                          item.back == view.CellIsFaceBack(cell, item.face, item.slot),
                                      "active face differs from its material slot");
                out[item.slot] = item.face;
            } });
        Runtime::ArrayPair<index> neighbors{
            Runtime::BuildArrayRows<index>(active.ownedCells, cellWidth, [&](size_t cell, auto out)
                                           {
                for (const auto &item : active.CellFaces(cell))
                    out[item.slot] = item.neighbor; }),
            Runtime::Array<index>(Runtime::RowLayout::Dense(0, 1))};
        const auto replace = [&](Runtime::Array<index> &parents, Runtime::Array<ElemInfo> &zones, index begin)
        {
            const auto count = parents.RowCount();
            const auto masked = [&](index cell)
            {
                DNDS_check_throw_info(cell == UnInitIndex || (cell >= 0 && cell < active.localCells),
                                      "active topology needs full parent closure");
                return cell == UnInitIndex || !active.IsActive(cell) ? UnInitIndex : cell;
            };
            parents = Runtime::BuildArrayRows<index>(count, [](size_t)
                                                     { return size_t(2); }, [&](size_t i, auto out)
                                                     {
                const auto raw = view.FaceCells(begin + i);
                out[0] = masked(raw[0]);
                out[1] = masked(raw[1]); }, 2);
            zones = Runtime::BuildArrayRows<ElemInfo>(count, [](size_t)
                                                      { return size_t(1); }, [&](size_t i, auto out)
                                                      {
                const auto face = begin + i;
                const auto raw = view.FaceCells(face);
                out[0] = view.faceInfo(face, 0);
                if (raw[1] != UnInitIndex && (masked(raw[0]) == UnInitIndex) != (masked(raw[1]) == UnInitIndex))
                    out[0].zone = interfaceZone; }, 1);
        };
        replace(faces.owned, info.owned, 0);
        replace(faces.ghost, info.ghost, faces.owned.RowCount());
        std::optional<Runtime::ArrayPair<NodePeriodicBits>> images;
        if (_data->bits)
            images = _data->bits->values;
        return CellFaceIncidenceStorage(std::make_shared<CellFaceIncidenceRead::Data>(
            _data->source, _data->stamp, _data->device, std::move(cells), std::move(faces), std::move(info),
            std::move(images), std::move(neighbors)));
    }

    CellFaceIncidenceStorage CellFaceIncidenceStorage::Placed(Runtime::Device device, Runtime::ExecutionContext context) const
    {
        DNDS_check_throw_info(_data && context.device == (device == Runtime::Device::Host() ? _data->device : device),
                              "cell-face incidence placement context differs");
        const auto guard = _data->source->versions.Read();
        _data->stamp.Validate();
        if (device == _data->device)
            return *this;
        std::optional<Runtime::ArrayPair<NodePeriodicBits>> images;
        if (_data->bits)
            images = _data->bits->Placed(device, context, "cellFaceBits");
        std::optional<Runtime::ArrayPair<index>> neighbors;
        if (_data->neighbors)
            neighbors = _data->neighbors->Placed(device, context, "cellFaceNeighbors");
        auto data = std::make_shared<CellFaceIncidenceRead::Data>(_data->source, _data->stamp, device,
                                                                  _data->cellFaces.Placed(device, context, "cellFaces"), _data->faceCells.Placed(device, context, "faceCells"),
                                                                  _data->faceInfo.Placed(device, context, "faceInfo"), std::move(images), std::move(neighbors));
        if (device != Runtime::Device::Host() && !SharedOwnedNeighbors())
            data->hostForPacking = _data->device == Runtime::Device::Host() ? _data : _data->hostForPacking;
        return CellFaceIncidenceStorage(std::move(data));
    }

    struct CellFaceIncidenceRead::Scope
    {
        Runtime::ArrayPair<index>::ReadLease cellFaces, faceCells;
        Runtime::ArrayPair<ElemInfo>::ReadLease faceInfo;
        std::optional<Runtime::ArrayPair<NodePeriodicBits>::ReadLease> bits;
        std::optional<Runtime::ArrayPair<index>::ReadLease> neighbors;
        Scope(const CellFaceIncidenceRead::Data &data, Runtime::ExecutionContext context)
            : cellFaces(data.cellFaces.values.ReadCombined(context)),
              faceCells(data.faceCells.values.ReadCombined(context)),
              faceInfo(data.faceInfo.values.ReadCombined(context))
        {
            if (data.bits)
                bits.emplace(data.bits->values.ReadCombined(context));
            if (data.neighbors)
                neighbors.emplace(data.neighbors->values.ReadCombined(context));
        }
    };

    CellFaceIncidenceRead::CellFaceIncidenceRead(std::shared_ptr<const Data> data, Runtime::ExecutionContext context)
        : _data(std::move(data)), _generation(_data->source->versions.Read())
    {
        DNDS_check_throw_info(context.device == _data->device, "cell-face incidence read context device differs");
        _data->stamp.Validate();
        if (context.stream)
            _scope = std::make_unique<Scope>(*_data, context);
    }
    CellFaceIncidenceRead::CellFaceIncidenceRead(CellFaceIncidenceRead &&) noexcept = default;
    CellFaceIncidenceRead::~CellFaceIncidenceRead() = default;
    CellFaceIncidenceView CellFaceIncidenceRead::View() const DNDS_LIFETIME_BOUND { return _data->view; }
    CellFaceIncidenceRead CellFaceIncidenceStorage::AcquireRead() const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        return CellFaceIncidenceRead(_data, {_data->device, nullptr});
    }
    CellFaceIncidenceRead CellFaceIncidenceStorage::AcquireRead(Runtime::ExecutionContext context) const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        return CellFaceIncidenceRead(_data, context);
    }
    Runtime::Device CellFaceIncidenceStorage::GetDevice() const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        return _data->device;
    }
    std::optional<Runtime::Array<index>> CellFaceIncidenceStorage::SharedOwnedNeighbors() const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        _data->stamp.Validate();
        if (!_data->neighbors)
            return std::nullopt;
        const auto &array = _data->neighbors->values.owned;
        const auto &layout = array.Layout();
        if (!layout.IsRagged() && !(layout.Kind() == Runtime::RowLayoutKind::Table && layout.Stride() == layout.Width()))
            return std::nullopt;
        return Runtime::Array<index>::FromStorage(Runtime::RowLayout::Dense(layout.Elements(), 1),
                                                  array.SharedStorage()->Values());
    }
    Runtime::Array<index> CellFaceIncidenceStorage::PackedOwnedNeighbors(index incidences) const
    {
        if (auto flat = SharedOwnedNeighbors())
        {
            DNDS_check_throw_info(flat->RowCount() == incidences, "flat Geom neighbor incidence count differs");
            return *flat;
        }
        std::lock_guard<std::mutex> lock(_data->packedMutex);
        if (!_data->packedNeighbors)
        {
            if (_data->device == Runtime::Device::Host())
            {
                Runtime::Array<index> packed(Runtime::RowLayout::Dense(incidences, 1));
                auto write = packed.Write();
                const auto result = write.View<Runtime::FixedRows<1>>();
                index position = 0;
                for (index cell = 0; cell < _data->cellFaces.values.owned.RowCount(); ++cell)
                {
                    const auto faces = _data->view.CellFaces(cell);
                    DNDS_check_throw_info(index(faces.size()) <= incidences - position, "undersized Geom neighbor incidence table");
                    for (rowsize slot = 0; slot < faces.size(); ++slot)
                        result(position++, 0) = _data->view.CellFaceOther(cell, faces[slot], slot);
                }
                DNDS_check_throw_info(position == incidences, "oversized Geom neighbor incidence table");
                _data->packedNeighbors.emplace(std::move(packed));
            }
            else
            {
                DNDS_check_throw_info(_data->hostForPacking, "missing host geometry for flat neighbor projection");
                const auto host = CellFaceIncidenceStorage(_data->hostForPacking).PackedOwnedNeighbors(incidences);
                _data->packedNeighbors = host.To(_data->device, {_data->device, nullptr});
            }
            _data->packedNeighbors->SetName("Geom/cellFaceIncidences/flatNeighbors", DNDS_ALLOCATION_SITE());
        }
        DNDS_check_throw_info(_data->packedNeighbors->RowCount() == incidences, "shared Geom neighbor incidence count differs");
        return *_data->packedNeighbors;
    }
    void CellFaceIncidenceStorage::VisitAllocations(const std::function<void(uint64_t, size_t, Runtime::Device)> &visitor) const
    {
        DNDS_check_throw_info(_data, "cell-face incidence publication is empty");
        _data->cellFaces.Visit(visitor);
        _data->faceCells.Visit(visitor);
        _data->faceInfo.Visit(visitor);
        if (_data->bits)
            _data->bits->Visit(visitor);
        if (_data->neighbors)
            _data->neighbors->Visit(visitor);
        std::optional<Runtime::Array<index>> packed;
        {
            std::lock_guard<std::mutex> lock(_data->packedMutex);
            packed = _data->packedNeighbors;
        }
        if (packed)
            packed->SharedStorage()->VisitAllocations(visitor);
    }
}
