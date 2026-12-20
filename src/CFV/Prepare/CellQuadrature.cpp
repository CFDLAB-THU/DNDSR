#include "CFV/Detail/ReconstructionData.hpp"
#include "Geom/Quadratures/Quadrature.hpp"

namespace DNDS::CFV
{
    void FiniteVolumePlan::PrepareCellQuadratures(Detail::FiniteVolumeData &data, const std::vector<CellQuadratureRequest> &requests, index firstCell)
    {
        namespace R = Runtime;
        std::map<int, CellQuadratureRequest> merged;
        for (const auto &request : requests)
        {
            DNDS_check_throw_info(request.order >= 1 && request.order <= Geom::Elem::INT_ORDER_MAX, "invalid FV volume quadrature order");
            auto [it, inserted] = merged.emplace(request.order, request);
            if (!inserted)
            {
                it->second.fullLocal |= request.fullLocal;
                it->second.coordinates |= request.coordinates;
                it->second.weights |= request.weights;
            }
        }
        if (merged.empty())
            return;
        if (!data.IsUnstructured())
        {
            DNDS_check_throw_info(firstCell == 0, "arithmetic volume rules do not migrate stored cell samples");
            std::visit([&](auto &payload)
                       {
                using Payload = std::decay_t<decltype(payload)>;
                if constexpr (!std::is_same_v<Payload, Detail::UnstructuredFiniteVolumeData>)
                {
                    for (const auto &[order, wanted] : merged)
                    {
                        auto request = wanted;
                        const auto previous = payload.cellQuadratures.find(order);
                        if (previous != payload.cellQuadratures.end())
                        {
                            request.fullLocal |= previous->second.FullLocal();
                            request.coordinates |= previous->second.HasCoordinates();
                            request.weights |= previous->second.HasWeights();
                        }
                        const Geom::Elem::Quadrature reference(Geom::Elem::Element{data.dim == 2 ? Geom::Elem::Quad4 : Geom::Elem::Hex8}, order);
                        if (request.weights && data.cells.NumLocal())
                            for (int q = 0; q < reference.GetNumPoints(); ++q)
                            {
                                const real weight = reference.GetWeight(q);
                                DNDS_check_throw_info(payload.cellJacobianRange[0] * weight > 0 &&
                                                          std::isfinite(payload.cellJacobianRange[1] * weight),
                                                      "Cartesian optional volume weight is not representable");
                            }
                        CellQuadrature result;
                        result._request = request;
                        if (previous != payload.cellQuadratures.end())
                            result._reference = previous->second._reference;
                        else if (order == data.intOrder)
                            result._reference = payload.cellRule;
                        else
                        {
                            result._reference = R::Array<real>(R::RowLayout::Dense(reference.GetNumPoints(), 4));
                            {
                                auto write = result._reference.Write();
                                for (index q = 0; q < reference.GetNumPoints(); ++q)
                                {
                                    const auto [point, weight] = reference.GetQuadraturePointInfo(int(q));
                                    DNDS_check_throw_info(std::isfinite(weight) && weight > 0, "invalid arithmetic volume reference weight");
                                    for (int axis = 0; axis < 3; ++axis) write.View()(q, axis) = point[axis];
                                    write.View()(q, 3) = weight;
                                }
                            }
                        }
                        const index cells = request.fullLocal ? data.cells.NumLocal() : data.cells.NumOwned();
                        result._offsets = QuadratureLayout::Uniform(cells, result._reference.RowCount(), result._reference.GetDevice());
                        result._reference.SetName("CFV/Cartesian/volumeQ" + std::to_string(order) + "/reference", DNDS_ALLOCATION_SITE());
                        payload.cellQuadratures.insert_or_assign(order, std::move(result));
                    }
                } }, data.payload);
            return;
        }
        const auto read = data.Unstructured().mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
        const auto mesh = read.HostView();
        const auto hostVolumes = data.Unstructured().cellVolume.GetDevice() == R::Device::Host() ? data.Unstructured().cellVolume : data.Unstructured().cellVolume.To(R::Device::Host());
        const auto volumeRead = hostVolumes.Read();
        const auto volumes = volumeRead.View<R::FixedRows<1>>();
        for (const auto &[order, wanted] : merged)
        {
            auto request = wanted;
            const auto previous = data.Unstructured().cellQuadratures.find(order);
            if (previous != data.Unstructured().cellQuadratures.end())
            {
                request.fullLocal |= previous->second._request.fullLocal;
                request.coordinates |= previous->second._request.coordinates;
                request.weights |= previous->second._request.weights;
                if (request.fullLocal == previous->second._request.fullLocal &&
                    request.coordinates == previous->second._request.coordinates && request.weights == previous->second._request.weights)
                    continue;
            }
            const bool sameRows = previous != data.Unstructured().cellQuadratures.end() && previous->second.FullLocal() == request.fullLocal;
            const bool fillPoints = request.coordinates && !(sameRows && previous->second._request.coordinates);
            const bool fillWeights = request.weights && !(sameRows && previous->second._request.weights);
            CellQuadrature result;
            result._request = request;
            const index rows = request.fullLocal ? data.cells.NumOwned() + data.cells.NumGhost() : data.cells.NumOwned();
            std::vector<LocalIndex> offsets(size_t(rows) + 1, 0);
            std::vector<int> preparedTypes;
            for (index cell = 0; cell < rows; ++cell)
            {
                const auto element = mesh.GetCellElement(cell);
                const Geom::Elem::Quadrature rule(element, order);
                offsets[cell + 1] = IndexBounds::Add<LocalIndex>(offsets[cell], rule.GetNumPoints(), "FV cell quadrature prefix");
                if (std::find(preparedTypes.begin(), preparedTypes.end(), int(element.type)) == preparedTypes.end())
                {
                    for (int q = 0; q < rule.GetNumPoints(); ++q)
                        (void)Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, q);
                    preparedTypes.push_back(int(element.type));
                }
            }
            result._offsets = R::Array<LocalIndex>(R::RowLayout::Dense(rows + 1, 1));
            if (fillPoints)
                result._points = R::Array<real>(R::RowLayout::Dense(offsets.back(), 3));
            if (fillWeights)
                result._weights = R::Array<real>(R::RowLayout::Dense(offsets.back(), 1));
            {
                auto offsetWrite = result._offsets.Write();
                std::copy(offsets.begin(), offsets.end(), offsetWrite.View().data);
                auto pointWrite = result._points.Write(), weightWrite = result._weights.Write();
                const auto points = pointWrite.View<R::FixedRows<3>>();
                const auto weights = weightWrite.View<R::FixedRows<1>>();
                OMP::ForSetupRows(firstCell, rows, [&](index cell)
                                  {
                    Geom::tSmallCoords coordinates;
                    mesh.GetCoordsOnCell(cell, coordinates);
                    const auto element = mesh.GetCellElement(cell);
                    const Geom::Elem::Quadrature rule(element, order);
                    for (int q = 0; q < rule.GetNumPoints(); ++q)
                    {
                        const index row = offsets[cell] + q;
                        const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, q);
                        if (fillPoints)
                        {
                            const auto point = Geom::Elem::PPhysicsCoordD01Nj(coordinates, shape);
                            for (int d = 0; d < 3; ++d)
                                points(row, d) = point[d];
                        }
                        if (fillWeights)
                        {
                            // Optional rules obey the same measure as primary
                            // FV metrics, including radius=y without 2*pi.
                            const real radius = data.axisymmetric ? Geom::Elem::PPhysicsCoordD01Nj(coordinates, shape)[1] : 1;
                            weights(row, 0) = order == 1 ? volumes(cell, 0) :
                                Geom::Elem::CellJacobianDet(mesh.Dimension(), coordinates, shape) * rule.GetWeight(q) * radius;
                        }
                    } });
            }
            const auto prefix = "CFV/metrics/volumeQ" + std::to_string(order);
            result._offsets.SetName(prefix + "/offsets", DNDS_ALLOCATION_SITE());
            result._points.SetName(prefix + "/points", DNDS_ALLOCATION_SITE());
            result._weights.SetName(prefix + "/weights", DNDS_ALLOCATION_SITE());
            if (sameRows)
            {
                result._offsets = previous->second._offsets;
                if (!fillPoints)
                    result._points = previous->second._points;
                if (!fillWeights)
                    result._weights = previous->second._weights;
            }
            data.Unstructured().cellQuadratures.insert_or_assign(order, std::move(result));
        }
    }
    CellQuadrature CellQuadrature::Placed(Runtime::Device device, Runtime::ExecutionContext context) const
    {
        auto result = *this;
        result._offsets = _offsets.To(device, context);
        result._points = _points.To(device, context);
        result._weights = _weights.To(device, context);
        result._reference = _reference.To(device, context);
        const auto prefix = "CFV/metrics/volumeQ" + std::to_string(Order());
        result._offsets.SetName(prefix + "/offsets", DNDS_ALLOCATION_SITE());
        result._points.SetName(prefix + "/points", DNDS_ALLOCATION_SITE());
        result._weights.SetName(prefix + "/weights", DNDS_ALLOCATION_SITE());
        result._reference.SetName(prefix + "/reference", DNDS_ALLOCATION_SITE());
        return result;
    }
    const CellQuadrature &FiniteVolumePlan::VolumeQuadrature(int order) const
    {
        Validate();
        return std::visit([&](const auto &payload) -> const CellQuadrature &
                          {
            // Preserve the existing public missing-rule exception contract.
            return payload.cellQuadratures.at(order); }, _data->payload);
    }
    FiniteVolumePlan FiniteVolumePlan::WithCellQuadratures(const std::vector<CellQuadratureRequest> &requests,
                                                           Runtime::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(context.device == Device(), "optional FV geometry context differs");
        auto data = std::make_shared<Detail::FiniteVolumeData>(*_data);
        PrepareCellQuadratures(*data, requests);
        std::visit([&](auto &payload)
                   {
            for (auto &[order, rule] : payload.cellQuadratures)
            {
                if (rule._offsets.GetDevice() != Device()) rule._offsets = rule._offsets.To(Device(), context);
                if (rule._points.GetDevice() != Device()) rule._points = rule._points.To(Device(), context);
                if (rule._weights.GetDevice() != Device()) rule._weights = rule._weights.To(Device(), context);
                if (rule._reference.GetDevice() != Device()) rule._reference = rule._reference.To(Device(), context);
            } }, data->payload);
        data->options.cellQuadratures.insert(data->options.cellQuadratures.end(), requests.begin(), requests.end());
        return FiniteVolumePlan(std::move(data));
    }

    uint64_t CellQuadrature::PayloadBytes() const
    {
        uint64_t bytes = IsArithmetic() ? 0 : IndexBounds::Multiply<uint64_t>(Offsets().RowCount(), sizeof(LocalIndex), "volume prefix payload");
        const auto add = [&](const auto &array)
        {
            const auto values = IndexBounds::Multiply<uint64_t>(array.RowCount(), array.Layout().Width(), "volume rule values");
            bytes = IndexBounds::Add<uint64_t>(bytes, IndexBounds::Multiply<uint64_t>(values, sizeof(real), "volume rule bytes"), "volume payload bytes");
        };
        add(_points);
        add(_weights);
        add(_reference);
        return bytes;
    }

    namespace Detail
    {
        struct CellQuadratureReadData
        {
            FiniteVolumeRead geometry;
            Runtime::ExecutionContext context;
            std::optional<QuadratureLayoutReadAccess> layout;
            std::optional<Runtime::Array<real>::ReadLease> points, weights, reference;
            Runtime::Completion completion;
            bool completed = false;
            CellQuadratureReadData(FiniteVolumeRead source, Runtime::ExecutionContext execution)
                : geometry(std::move(source)), context(execution) {}
            void Complete(Runtime::Completion ready)
            {
                DNDS_check_throw_info(!completed && ready.Matches(context), "volume read completion context mismatch or already attached");
                completion = std::move(ready);
                completed = true;
                geometry.Complete(completion);
                if (points)
                    points->Complete(completion);
                if (weights)
                    weights->Complete(completion);
                if (reference)
                    reference->Complete(completion);
            }
            void Wait()
            {
                if (!completed)
                    Complete(Runtime::Completion::Record(context));
                completion.Wait();
            }
            ~CellQuadratureReadData()
            {
                try
                {
                    Wait();
                }
                catch (...)
                {
                }
            }
        };
    }
    CellQuadratureRead::CellQuadratureRead(std::shared_ptr<const Detail::FiniteVolumeData> data, int order, Runtime::ExecutionContext context)
        : _source(std::make_shared<Detail::CellQuadratureReadData>(FiniteVolumeRead(data, context), context))
    {
        const auto &rule = std::visit([&](const auto &payload) -> const CellQuadrature &
                                      {
            const auto found = payload.cellQuadratures.find(order);
            DNDS_check_throw_info(found != payload.cellQuadratures.end(), "FV volume quadrature order was not requested");
            return found->second; }, data->payload);
        _source->layout.emplace(rule._offsets.AcquireRead(context));
        if (rule.IsArithmetic())
        {
            _source->reference.emplace(rule._reference.Read(context));
            _source->geometry.VisitTyped([&](const auto &metric)
                                         {
                using Metric = std::decay_t<decltype(metric)>;
                if constexpr (!std::is_same_v<Metric, FiniteVolumeHostView>)
                {
                    constexpr int dim = std::is_same_v<Metric, CartesianFiniteVolumeView<2>> ? 2 : 3;
                    CartesianCellQuadratureView<dim> view{CartesianCellGeometryView<dim>::From(metric.mesh, metric.axisymmetric),
                        _source->reference->View<Runtime::FixedRows<4>, false>(), metric.activeFaces.active,
                        _source->layout->UniformView(), rule.HasCoordinates(), rule.HasWeights()};
                    view.ValidateDevice(context.device);
                    _view = view;
                } });
        }
        else
        {
            _source->points.emplace(rule._points.Read(context));
            _source->weights.emplace(rule._weights.Read(context));
            StoredCellQuadratureView view{_source->layout->StoredView(),
                                          _source->points->View<Runtime::FixedRows<3>, false>(), _source->weights->View<Runtime::FixedRows<1>, false>(),
                                          rule.HasCoordinates(), rule.HasWeights(), _source->geometry.View().active};
            view.ValidateDevice(context.device);
            _view = view;
        }
    }
    void CellQuadratureRead::CheckReadable() const
    {
        DNDS_check_throw_info(_source && !_source->completed, "volume quadrature read was moved or sealed");
    }
    void CellQuadratureRead::Complete(Runtime::Completion completion)
    {
        CheckReadable();
        _source->Complete(std::move(completion));
    }
    void CellQuadratureRead::Wait()
    {
        if (_source)
            _source->Wait();
    }
    CellQuadratureRead FiniteVolumePlan::AcquireVolumeQuadratureRead(int order, Runtime::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(context.device == Device(), "volume quadrature read requires existing FV placement");
        return CellQuadratureRead(_data, order, context);
    }
}
