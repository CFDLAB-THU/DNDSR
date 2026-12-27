#include "CFV/Detail/ReconstructionData.hpp"

namespace DNDS::CFV
{
    namespace R = Runtime;
    namespace Detail
    {
        struct UnstructuredMetricRead
        {
            Geom::MeshReadAccess mesh;
            R::Array<real>::ReadLease volume, center, barycenter, scale, maxLength;
            R::Array<real>::ReadLease quadrature, radial, faceCenter, normal, area;
            R::Array<real>::ReadLease penalty;
            R::Array<uint8_t>::ReadLease periodicCodes;
            R::Array<FacePeriodicParameters>::ReadLease periodicParameters;
            R::Array<LocalIndex>::ReadLease offsets;
            explicit UnstructuredMetricRead(const UnstructuredFiniteVolumeData &data, R::ExecutionContext context)
                : mesh(data.mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux())),
                  volume(data.cellVolume.Read(context)), center(data.cellCent.Read(context)), barycenter(data.cellBary.Read(context)),
                  scale(data.cellScale.Read(context)), maxLength(data.cellMaxLenScale.Read(context)),
                  quadrature(data.faceQuadrature.Read(context)), radial(data.radialMoment.Read(context)),
                  faceCenter(data.faceCent.Read(context)), normal(data.faceMeanNorm.Read(context)), area(data.faceArea.Read(context)),
                  penalty(data.facePenaltyDistances.Read(context)),
                  periodicCodes(data.facePeriodicCodes.Read(context)), periodicParameters(data.periodicParameters.Read(context)),
                  offsets(data.faceOffsets.Read(context)) {}
            FiniteVolumeHostView View(const UnstructuredFiniteVolumeData &data, bool hasPenalty) const
            {
                return {volume.View<R::FixedRows<1>>(), center.View<R::FixedRows<3>>(), barycenter.View<R::FixedRows<3>>(), scale.View<R::FixedRows<1>>(), maxLength.View<R::FixedRows<1>>(), offsets.View<R::FixedRows<1>>(), quadrature.View<R::FixedRows<7>>(), radial.View<R::FixedRows<3>>(), faceCenter.View<R::FixedRows<3>>(), normal.View<R::FixedRows<3>>(), area.View<R::FixedRows<1>>(), {periodicCodes.View<R::FixedRows<1>>(), periodicParameters.View<R::FixedRows<1>>()}, data.boundaryFlags ? data.boundaryFlags->View() : BoundaryFaceFlagsView{}, penalty.View<R::FixedRows<1>>(), hasPenalty};
            }
            void Complete(const R::Completion &completion)
            {
                std::apply([&](auto &...lease)
                           { (lease.Complete(completion), ...); },
                           std::tie(volume, center, barycenter, scale, maxLength, quadrature, radial, faceCenter, normal, area,
                                    periodicCodes, periodicParameters, offsets, penalty));
            }
        };
        template <int dim>
        struct CartesianMetricRead
        {
            typename Geom::Cartesian::CartesianActiveSpace<dim>::Read mesh;
            Geom::TreeOverset::ActiveCellFaces::Read active;
            R::Array<Geom::Cartesian::SolidCellRecord>::ReadLease records;
            R::Array<real>::ReadLease faceRule, cellRule;
            explicit CartesianMetricRead(const CartesianFiniteVolumeData<dim> &data, R::ExecutionContext context)
                : mesh(data.projected.AcquireRead(context)), active(data.numericalFaces.AcquireRead(context)), records(data.records.Read(context)),
                  faceRule(data.faceRule.Read(context)), cellRule(data.cellRule.Read(context)) {}
            CartesianFiniteVolumeView<dim> View(const CartesianFiniteVolumeData<dim> &data) const
            {
                return {mesh.View(), Geom::ReadGeometryRows<4, false>(faceRule), Geom::ReadGeometryRows<4, false>(cellRule), data.facePoints, data.cellPoints, active.View(), data.hasFacePenaltyDistances, data.axisymmetric};
            }
            void Complete(const R::Completion &completion)
            {
                mesh.Complete(completion);
                active.Complete(completion);
                records.Complete(completion);
                faceRule.Complete(completion);
                cellRule.Complete(completion);
            }
        };
        struct FiniteVolumeReadData
        {
            std::shared_ptr<const FiniteVolumeData> data;
            R::ExecutionContext context;
            std::variant<std::shared_ptr<UnstructuredMetricRead>, std::shared_ptr<CartesianMetricRead<2>>,
                         std::shared_ptr<CartesianMetricRead<3>>>
                leases;
            std::optional<Geom::TreeOverset::ActiveCellFaces::Read> activity;
            R::Completion completion;
            bool completed = false;
            FiniteVolumeReadData(std::shared_ptr<const FiniteVolumeData> source, R::ExecutionContext execution)
                : data(std::move(source)), context(execution)
            {
                std::visit([&](const auto &payload)
                           {
                    using Payload = std::decay_t<decltype(payload)>;
                    if constexpr (std::is_same_v<Payload, UnstructuredFiniteVolumeData>)
                        leases = std::make_shared<UnstructuredMetricRead>(payload, context);
                    else if constexpr (std::is_same_v<Payload, CartesianFiniteVolumeData<2>>)
                        leases = std::make_shared<CartesianMetricRead<2>>(payload, context);
                    else
                        leases = std::make_shared<CartesianMetricRead<3>>(payload, context); }, data->payload);
                data->Validate();
                if (data->options.activity && data->IsUnstructured())
                    activity.emplace((data->placedActivity ? data->placedActivity : data->options.activity)->AcquireRead(context));
            }
            void Complete(R::Completion ready)
            {
                DNDS_check_throw_info(!completed && ready.Matches(context), "FV read completion context mismatch or already attached");
                completion = std::move(ready);
                completed = true;
                if (activity)
                    activity->Complete(completion);
                std::visit([&](auto &lease)
                           { lease->Complete(completion); }, leases);
            }
            void Wait()
            {
                if (!completed)
                    Complete(R::Completion::Record(context));
                completion.Wait();
            }
            ~FiniteVolumeReadData()
            {
                // Wait before the array leases and host generation guard die.
                try
                {
                    Wait();
                }
                catch (...)
                {
                }
            }
        };
        struct FiniteVolumeTopologyReadData
        {
            using Cartesian2 = Geom::Cartesian::CartesianActiveSpace<2>::Read;
            using Cartesian3 = Geom::Cartesian::CartesianActiveSpace<3>::Read;
            std::variant<std::shared_ptr<Geom::CellFaceIncidenceRead>, std::shared_ptr<Cartesian2>, std::shared_ptr<Cartesian3>> lease;
            explicit FiniteVolumeTopologyReadData(const FiniteVolumeData &data)
            {
                std::visit([&](const auto &payload)
                           {
                    using Payload = std::decay_t<decltype(payload)>;
                    if constexpr (std::is_same_v<Payload, UnstructuredFiniteVolumeData>)
                        lease = std::make_shared<Geom::CellFaceIncidenceRead>(payload.topology->AcquireRead());
                    else if constexpr (std::is_same_v<Payload, CartesianFiniteVolumeData<2>>)
                        lease = std::make_shared<Cartesian2>(payload.projected.AcquireRead({data.Device(), nullptr}));
                    else
                        lease = std::make_shared<Cartesian3>(payload.projected.AcquireRead({data.Device(), nullptr})); }, data.payload);
            }
            Geom::CellFaceIncidenceView View() const
            {
                return std::visit([](const auto &read) -> Geom::CellFaceIncidenceView
                                  {
                    using Read = typename std::decay_t<decltype(read)>::element_type;
                    if constexpr (std::is_same_v<Read, Geom::CellFaceIncidenceRead>)
                        return read->View();
                    else
                        return read->View().Incidence(); }, lease);
            }
        };
    }
    FiniteVolumeRead::FiniteVolumeRead(std::shared_ptr<const Detail::FiniteVolumeData> data, R::ExecutionContext context)
        : _source(std::make_shared<Detail::FiniteVolumeReadData>(std::move(data), context))
    {
        _ownedCells = _source->data->cells.NumOwned();
        std::visit([&](const auto &payload)
                   {
            using Payload = std::decay_t<decltype(payload)>;
            if constexpr (std::is_same_v<Payload, Detail::UnstructuredFiniteVolumeData>)
                _view = std::get<std::shared_ptr<Detail::UnstructuredMetricRead>>(_source->leases)->View(payload, _source->data->options.facePenaltyDistances);
            else if constexpr (std::is_same_v<Payload, Detail::CartesianFiniteVolumeData<2>>)
                _view = std::get<std::shared_ptr<Detail::CartesianMetricRead<2>>>(_source->leases)->View(payload);
            else
                _view = std::get<std::shared_ptr<Detail::CartesianMetricRead<3>>>(_source->leases)->View(payload); }, _source->data->payload);
        if (_source->activity)
        {
            const auto active = _source->activity->View();
            std::visit([&](auto &view)
                       {
                if constexpr (std::is_same_v<std::decay_t<decltype(view)>, FiniteVolumeHostView>)
                    view.active = active.active.data;
                else
                    view.activeFaces = active; }, _view);
        }
    }
    void FiniteVolumeRead::CheckReadable() const
    {
        DNDS_check_throw_info(_source && !_source->completed, "FV metric read was moved or sealed");
    }
    FiniteVolumeHostView FiniteVolumeRead::View() const DNDS_LIFETIME_BOUND
    {
        CheckReadable();
        DNDS_check_throw_info(std::holds_alternative<FiniteVolumeHostView>(_view), "array-backed FV view requires unstructured metrics; use VisitTyped");
        return std::get<FiniteVolumeHostView>(_view);
    }
    FiniteVolumeHostView FiniteVolumeRead::HostView() const DNDS_LIFETIME_BOUND
    {
        CheckReadable();
        DNDS_check_throw_info(_source->context.device == R::Device::Host(), "HostView requested from device FV metrics");
        return View();
    }
    Geom::GeometryRows<Geom::Cartesian::SolidCellRecord, 1> FiniteVolumeRead::SolidRecords() const DNDS_LIFETIME_BOUND
    {
        CheckReadable();
        return std::visit([](const auto &read) -> Geom::GeometryRows<Geom::Cartesian::SolidCellRecord, 1>
                          {
            using Read = typename std::decay_t<decltype(read)>::element_type;
            if constexpr (std::is_same_v<Read, Detail::UnstructuredMetricRead>)
                return {};
            else
                return Geom::ReadGeometryRows<1>(read->records); }, _source->leases);
    }
    void FiniteVolumeRead::Complete(R::Completion completion)
    {
        CheckReadable();
        _source->Complete(std::move(completion));
    }
    void FiniteVolumeRead::Wait()
    {
        if (_source)
            _source->Wait();
    }
    FiniteVolumeTopologyRead::FiniteVolumeTopologyRead(std::shared_ptr<const Detail::FiniteVolumeData> data)
        : _data(std::move(data)), _source(std::make_shared<Detail::FiniteVolumeTopologyReadData>(*_data))
    {
        _data->Validate();
    }
    Geom::CellFaceIncidenceView FiniteVolumeTopologyRead::View() const DNDS_LIFETIME_BOUND { return _source->View(); }
}
