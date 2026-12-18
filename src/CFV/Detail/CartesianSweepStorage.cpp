#include "CartesianSweepStorage.hpp"
#include <map>
#include <set>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    void CartesianSweepView::ValidateDevice(R::Device device) const
    {
        R::ValidateViewDevices(device, groups, matrices, sources, inverse, matrices32, sources32, inverse32);
        DNDS_check_throw_info(modes > 0 && modes <= 19 && quadratures > 0 && groups.Width() % 2 == 0 &&
                                  (!triangle || raw) && (!quantized || !raw),
                              "invalid Cartesian sweep storage descriptor");
        const auto matrixRows = matrices32.data ? matrices32.RowCount() : matrices.RowCount();
        const auto sourceRows = sources32.data ? sources32.RowCount() : sources.RowCount();
        DNDS_check_throw_info(matrixRows == sourceRows &&
                                  (matrices32.data ? matrices32.Width() : matrices.Width()) == modes * modes &&
                                  (sources32.data ? sources32.Width() : sources.Width()) == modes * (1 + quadratures),
                              "Cartesian sweep table extents differ");
    }

    struct CartesianSweepStorage::Data
    {
        ReconstructionStorageSettings settings;
        R::Array<index> groups;
        R::Array<real> matrices, sources, inverse;
        R::Array<float> matrices32, sources32, inverse32;
        int modes = 0;
        index quadratures = 0;
        bool quantized = false;
        CartesianRegularSweep regular;
    };

    namespace
    {
        R::Array<float> Quantize(const R::Array<real> &source, const ReconstructionStorageSettings &settings)
        {
            DNDS_check_throw_info(source.GetDevice() == R::Device::Host(), "quantize Cartesian shared tables from host preparation");
            R::Array<float> result(settings.Layout(source.RowCount(), source.Layout().Width()), R::Device::Host(), settings.Allocation());
            const auto read = source.Read();
            auto write = result.Write();
            for (index row = 0; row < source.RowCount(); ++row)
                for (index col = 0; col < index(source.Layout().Width()); ++col)
                {
                    const auto value = float(read.View()(row, col));
                    DNDS_check_throw_info(std::isfinite(value), "Cartesian sweep table overflows FP32 storage");
                    write.View()(row, col) = value;
                }
            return result;
        }
        template <class T>
        R::Array<T> Empty(index width, const ReconstructionStorageSettings &settings, R::Device device = R::Device::Host())
        {
            return R::Array<T>(settings.Layout(0, width), device, settings.Allocation());
        }
        template <class T>
        R::Array<T> Place(const R::Array<T> &source, R::ExecutionContext context, const ReconstructionStorageSettings &settings)
        {
            R::Array<T> result(source.Layout(), context.device, settings.Allocation());
            result.CopyFrom(source, context).Wait();
            return result;
        }
    }

    template <int dim>
    CartesianSweepStorage CartesianSweepStorage::Build(const CartesianReconstructionBankView<dim> &bank,
                                                       const CartesianNumericalTopologyView<dim> &topology,
                                                       const ReconstructionStorageSettings &storage, bool packRaw)
    {
        storage.Validate();
        bank.ValidateDevice(R::Device::Host());
        topology.ValidateDevice(R::Device::Host());
        DNDS_check_throw_info(bank.hasInverse && bank.hasCoupling, "sweep preparation requires shared inverse and couplings");
        auto data = std::make_shared<Data>();
        data->settings = storage;
        data->modes = bank.modes;
        data->quadratures = bank.rule.RowCount();
        const int n = bank.modes;
        const index sourceWidth = n * (1 + data->quadratures);
        const index inverseWidth = storage.inverseTriangle ? n * (n + 1) / 2 : n * n;
        // A representative is temporary setup scratch. The publication stores
        // only class/level routes, never one numerical ID or matrix per cell.
        std::map<std::pair<index, unsigned>, index> representatives;
        auto &regular = data->regular;
        regular.enabled = !topology.implicitAllActive && topology.mesh.ownedCells > 0 &&
                          topology.activeFaces.owned.RowCount() == topology.mesh.ownedCells;
        for (index cell = 0; cell < topology.mesh.ownedCells; ++cell)
        {
            if (!topology.IsActive(cell))
            {
                regular.enabled = false;
                continue;
            }
            uint8_t ordinals[CartesianReconstructionBankView<dim>::Capacity];
            const auto selected = bank.Select(topology, cell, regular.enabled ? ordinals : nullptr);
            representatives.emplace(std::make_pair(selected.raw, selected.level), cell);
            regular.enabled = regular.enabled && representatives.size() == 1 && topology.FaceCount(cell) == 2 * dim;
            // Check every incidence, including seams. Equal keys alone do
            // not certify the mesh's accumulation order or exclude self images.
            for (int slot = 0; regular.enabled && slot < 2 * dim; ++slot)
            {
                const auto other = topology.FaceInfo(cell, slot).neighbor;
                if (cell == 0)
                    regular.row[slot] = ordinals[slot];
                regular.enabled = other != UnInitIndex && other != cell && topology.mesh.CellKey(other).level == selected.level &&
                                  regular.row[slot] == ordinals[slot];
            }
        }
        index faceRows = 0;
        for (const auto &[key, cell] : representatives)
            faceRows = IndexBounds::Add<index>(faceRows, topology.Faces(cell).size(), "shared Cartesian sweep faces");
        data->groups = R::Array<index>(R::RowLayout::Dense(bank.lookup.RowCount(), 2 * (bank.height + 1)));
        data->matrices = R::Array<real>(storage.Layout(faceRows, n * n), R::Device::Host(), storage.Allocation());
        data->sources = R::Array<real>(storage.Layout(faceRows, sourceWidth), R::Device::Host(), storage.Allocation());
        data->inverse = R::Array<real>(storage.Layout(storage.Raw() ? representatives.size() : 0, inverseWidth), R::Device::Host(), storage.Allocation());
        data->matrices32 = Empty<float>(n * n, storage);
        data->sources32 = Empty<float>(sourceWidth, storage);
        data->inverse32 = Empty<float>(inverseWidth, storage);
        {
            auto groups = data->groups.Write();
            auto matrices = data->matrices.Write(), sources = data->sources.Write(), inverses = data->inverse.Write();
            for (index row = 0; row < data->groups.RowCount(); ++row)
                for (index col = 0; col < index(data->groups.Layout().Width()); ++col)
                    groups.View()(row, col) = 0;
            index first = 0, group = 0;
            for (const auto &[key, cell] : representatives)
            {
                const auto entry = bank.Select(topology, cell);
                groups.View()(entry.raw, 2 * entry.level) = first + 1;
                groups.View()(entry.raw, 2 * entry.level + 1) = group + 1;
                const auto faces = topology.Faces(cell);
                if (storage.Raw())
                    for (int j = 0; j < n; ++j)
                        for (int i = storage.inverseTriangle ? j : 0; i < n; ++i)
                        {
                            const real a = bank.Inverse(entry, i, j), b = bank.Inverse(entry, j, i);
                            if (storage.inverseTriangle)
                                DNDS_check_throw_info(std::abs(a - b) <= 1e-10 * std::max({real(1), std::abs(a), std::abs(b)}),
                                                      "Cartesian triangular inverse is not symmetric");
                            inverses.View()(group, storage.inverseTriangle ? i * (i + 1) / 2 + j : i + n * j) = storage.inverseTriangle ? .5 * (a + b) : a;
                        }
                for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
                {
                    const index face = faces[slot], other = topology.Other(cell, face, slot);
                    const index ordinal = bank.RawFaceOrdinal(entry, topology, cell, face, slot), output = first + ordinal;
                    const real measure = bank.FaceMeasure(entry, ordinal);
                    for (int i = 0; i < n; ++i)
                    {
                        for (int j = 0; j < n; ++j)
                        {
                            real value = 0;
                            if (other != UnInitIndex && other != cell)
                            {
                                if (storage.Raw())
                                    value = bank.Coupling(entry, ordinal, i, j, measure);
                                else
                                    for (int k = 0; k < n; ++k)
                                        value += bank.Inverse(entry, i, k) * bank.Coupling(entry, ordinal, k, j, measure);
                            }
                            DNDS_check_throw_info(std::isfinite(value), "nonfinite Cartesian shared sweep map");
                            matrices.View()(output, i + n * j) = value;
                        }
                        real mean = 0;
                        if (other != UnInitIndex && other != cell)
                        {
                            if (storage.Raw())
                                mean = bank.Mean(entry, ordinal, i, measure);
                            else
                                for (int k = 0; k < n; ++k)
                                    mean += bank.Inverse(entry, i, k) * bank.Mean(entry, ordinal, k, measure);
                        }
                        DNDS_check_throw_info(std::isfinite(mean), "nonfinite Cartesian shared mean map");
                        sources.View()(output, i) = mean;
                        for (index q = 0; q < data->quadratures; ++q)
                        {
                            real value = 0;
                            if (other == UnInitIndex)
                            {
                                if (storage.Raw())
                                    value = bank.Injection(entry, ordinal, q, i, measure);
                                else
                                    for (int k = 0; k < n; ++k)
                                        value += bank.Inverse(entry, i, k) * bank.Injection(entry, ordinal, q, k, measure);
                            }
                            DNDS_check_throw_info(std::isfinite(value), "nonfinite Cartesian shared boundary map");
                            sources.View()(output, n * (q + 1) + i) = value;
                        }
                    }
                }
                first += faces.size();
                ++group;
            }
        }
        if (packRaw && storage.PackedRawB())
        {
            data->matrices32 = Quantize(data->matrices, storage);
            data->matrices = Empty<real>(n * n, storage);
        }
        if (packRaw && storage.PackedInverse())
        {
            data->inverse32 = Quantize(data->inverse, storage);
            data->inverse = Empty<real>(inverseWidth, storage);
        }
        // Read validates the assembled descriptor while all seven leases are held.
        const Read validated(data, R::ExecutionContext::Host());
        return CartesianSweepStorage(std::move(data));
    }

    CartesianSweepStorage CartesianSweepStorage::Placed(R::Device device, R::ExecutionContext context,
                                                        ReconstructionMatrixPrecision precision) const
    {
        DNDS_check_throw_info(_data && context.device == device &&
                                  (precision == ReconstructionMatrixPrecision::FP64 || precision == ReconstructionMatrixPrecision::FP32),
                              "invalid Cartesian sweep placement");
        const bool quantized = precision == ReconstructionMatrixPrecision::FP32;
        DNDS_check_throw_info(!quantized || !_data->settings.Raw(), "FP32 precomputed-map placement does not reinterpret raw B/inverse storage");
        if (Device() == device)
        {
            DNDS_check_throw_info(quantized == _data->quantized, "change Cartesian sweep precision from its host preparation");
            return *this;
        }
        DNDS_check_throw_info(Device() == R::Device::Host(), "place Cartesian shared sweeps from host preparation");
        auto data = std::make_shared<Data>();
        data->settings = _data->settings;
        data->regular = _data->regular;
        data->modes = _data->modes;
        data->quadratures = _data->quadratures;
        data->quantized = quantized;
        data->groups = _data->groups.To(device, context);
        auto matrices32 = _data->matrices32, sources32 = _data->sources32, inverse32 = _data->inverse32;
        const bool packB = quantized || data->settings.PackedRawB(), packInverse = data->settings.PackedInverse();
        if (packB && !matrices32.RowCount())
            matrices32 = Quantize(_data->matrices, data->settings);
        if (quantized)
            sources32 = Quantize(_data->sources, data->settings);
        if (packInverse && !inverse32.RowCount())
            inverse32 = Quantize(_data->inverse, data->settings);
        data->matrices32 = Place(matrices32, context, data->settings);
        data->sources32 = Place(sources32, context, data->settings);
        data->inverse32 = Place(inverse32, context, data->settings);
        data->matrices = packB ? Empty<real>(_data->matrices.Layout().Width(), data->settings, device) : Place(_data->matrices, context, data->settings);
        data->sources = quantized ? Empty<real>(_data->sources.Layout().Width(), data->settings, device) : Place(_data->sources, context, data->settings);
        data->inverse = packInverse ? Empty<real>(_data->inverse.Layout().Width(), data->settings, device) : Place(_data->inverse, context, data->settings);
        const Read validated(data, context);
        return CartesianSweepStorage(std::move(data));
    }

    CartesianSweepStorage::Read::Read(std::shared_ptr<const Data> data, R::ExecutionContext context)
        : _data(std::move(data)), _groups(_data->groups.Read(context)), _matrices(_data->matrices.Read(context)),
          _sources(_data->sources.Read(context)), _inverse(_data->inverse.Read(context)),
          _matrices32(_data->matrices32.Read(context)), _sources32(_data->sources32.Read(context)),
          _inverse32(_data->inverse32.Read(context)),
          _view{_groups.View(), _matrices.View(), _sources.View(), _inverse.View(),
                _matrices32.View(), _sources32.View(), _inverse32.View(), _data->modes,
                _data->quadratures, _data->settings.Raw(), _data->settings.inverseTriangle, _data->quantized}
    {
        _view.ValidateDevice(context.device);
    }
    void CartesianSweepStorage::Read::Complete(const R::Completion &done)
    {
        _groups.Complete(done);
        _matrices.Complete(done);
        _sources.Complete(done);
        _inverse.Complete(done);
        _matrices32.Complete(done);
        _sources32.Complete(done);
        _inverse32.Complete(done);
    }
    CartesianSweepStorage::Read CartesianSweepStorage::AcquireRead(R::ExecutionContext context) const { return Read(_data, context); }
    R::Device CartesianSweepStorage::Device() const { return _data->groups.GetDevice(); }
    bool CartesianSweepStorage::Quantized() const { return _data->quantized; }
    CartesianRegularSweep CartesianSweepStorage::Regular() const { return _data->regular; }
    bool CartesianSweepStorage::Raw() const { return _data->settings.Raw(); }
    ReconstructionStorageReport CartesianSweepStorage::StorageReport() const
    {
        ReconstructionStorageReport report;
        std::set<uint64_t> identities;
        const auto add = [&](const char *name, const auto &array)
        {
            using Value = typename std::decay_t<decltype(array)>::value_type;
            const uint64_t payload = array.RowCount() * array.Layout().Width() * sizeof(Value);
            uint64_t bytes = 0;
            array.SharedStorage()->VisitAllocations([&](uint64_t id, size_t size, auto)
                                                    { if (identities.insert(id).second) bytes += size; });
            report.tables.push_back({name, true, payload, bytes});
            report.retainedPayloadBytes += payload;
            report.retainedAllocationBytes += bytes;
        };
        add("Cartesian/sweepClassLevels", _data->groups);
        add("Cartesian/sweepMatrices", _data->matrices);
        add("Cartesian/sweepSources", _data->sources);
        add("Cartesian/sweepInverse", _data->inverse);
        add("Cartesian/sweepMatrices32", _data->matrices32);
        add("Cartesian/sweepSources32", _data->sources32);
        add("Cartesian/sweepInverse32", _data->inverse32);
        return report;
    }
    template CartesianSweepStorage CartesianSweepStorage::Build(const CartesianReconstructionBankView<2> &, const CartesianNumericalTopologyView<2> &, const ReconstructionStorageSettings &, bool);
    template CartesianSweepStorage CartesianSweepStorage::Build(const CartesianReconstructionBankView<3> &, const CartesianNumericalTopologyView<3> &, const ReconstructionStorageSettings &, bool);
}
