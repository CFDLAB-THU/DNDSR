#include "CFV/Plans/ReconstructionAMGPlan.hpp"
#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/ReconstructionAMGKernels.hpp"
#include "CFV/CPU/ReconstructionAMGKernels.hpp"
#include "CFV/Detail/CartesianReconstruction.hpp"
#include "CFV/Detail/CartesianReconstructionAMG.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"
#include "CFV/Math/ReconstructionMatrixAccess.hpp"
#include "DNDS/Algebra/OperandChecks.hpp"
#include "DNDS/Core/Algorithm.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include <climits>

namespace DNDS::CFV
{
    namespace R = Runtime;
    namespace
    {
        template <class Donors>
        ReconstructionAMGOperator ProjectedPattern(index rows, int modes, Donors donors)
        {
            DNDS_check_throw_info(rows >= 0 && modes > 0 && modes <= 19 && rows <= INT_MAX / modes,
                                  "VR AMG rows/modes exceed provider extent");
            std::vector<std::vector<int>> columns(static_cast<size_t>(rows));
            std::vector<int> rowOffsets(size_t(rows + 1), 0);
            for (index cell = 0; cell < rows; ++cell)
            {
                auto &row = columns[size_t(cell)];
                row.push_back(int(cell));
                donors(cell, [&](index other)
                       {
                    DNDS_check_throw_info(other >= 0 && other < rows, "VR AMG requires truly local neighbor columns");
                    row.push_back(int(other)); });
                DNDS::SortUnique(row);
                DNDS_check_throw_info(row.size() <= size_t(INT_MAX - rowOffsets[size_t(cell)]), "VR AMG nonzeros exceed int32");
                rowOffsets[size_t(cell + 1)] = rowOffsets[size_t(cell)] + int(row.size());
            }
            const index entries = rowOffsets.back();
            DNDS_check_throw_info(entries + 1 <= INT_MAX / (modes * modes), "VR AMG numeric extent exceeds provider int32 arithmetic");
            ReconstructionAMGOperator result{
                R::Array<int>(R::RowLayout::Dense(rows + 1, 1)), R::Array<int>(R::RowLayout::Dense(entries, 1)),
                R::Array<real>(R::RowLayout::Dense((entries + 1) * modes * modes, 1)), modes};
            result.rowOffsets.SetName("CFV/AMG/hostRowOffsets", DNDS_ALLOCATION_SITE());
            result.columns.SetName("CFV/AMG/hostColumns", DNDS_ALLOCATION_SITE());
            result.values.SetName("CFV/AMG/setupOperator", DNDS_ALLOCATION_SITE());
            auto offsetWrite = result.rowOffsets.Write(), columnWrite = result.columns.Write();
            for (index row = 0; row <= rows; ++row)
                offsetWrite.View()(row, 0) = rowOffsets[size_t(row)];
            for (index cell = 0; cell < rows; ++cell)
                for (index entry = rowOffsets[size_t(cell)]; entry < rowOffsets[size_t(cell + 1)]; ++entry)
                    columnWrite.View()(entry, 0) = columns[size_t(cell)][size_t(entry - rowOffsets[size_t(cell)])];
            return result;
        }

        template <int dim>
        struct CartesianAMGRetainedRead
        {
            using Geometry = Detail::CartesianReconstructionAMGGeometry<dim>;
            std::shared_ptr<const Detail::ReconstructionData> owner;
            FiniteVolumeRead metricRead;
            typename Detail::CartesianReconstructionBank<dim>::Read bankRead;
            R::Array<LocalIndex>::ReadLease boundaryRead;
            R::Array<Detail::CartesianRadialReconstructionParameters>::ReadLease radialParameters;
            R::Array<real>::ReadLease radialBoundaryWeights;
            Geometry geometry;
            // A single launch descriptor, never one record per cell. The read
            // scopes above retain its borrowed topology, activity and bank.
            R::Array<Geometry> descriptor;
            std::optional<typename R::Array<Geometry>::ReadLease> descriptorRead;

            CartesianAMGRetainedRead(std::shared_ptr<const Detail::ReconstructionData> source,
                                     const FiniteVolumePlan &metrics, R::ExecutionContext context)
                : owner(std::move(source)), metricRead(metrics.AcquireRead({context.device, nullptr})),
                  bankRead(std::get<Detail::CartesianReconstructionBank<dim>>(owner->Cartesian()->bank).AcquireRead({context.device, nullptr})),
                  boundaryRead(owner->Cartesian()->boundaryFaces.Read({context.device, nullptr})),
                  radialParameters(owner->Cartesian()->radialParameters.Read({context.device, nullptr})),
                  radialBoundaryWeights(owner->Cartesian()->radialBoundaryWeights.Read({context.device, nullptr}))
            {
                bool assigned = false;
                metricRead.VisitTyped([&](const auto &view)
                                      {
                    if constexpr (std::is_same_v<std::decay_t<decltype(view)>, CartesianFiniteVolumeView<dim>>)
                    {
                        geometry.topology = view.NumericalTopology();
                        geometry.metric = view;
                        assigned = true;
                    } });
                DNDS_check_throw_info(assigned, "Cartesian AMG retained metric dimension differs");
                geometry.bank = bankRead.View();
                geometry.boundaryFaces = Geom::ReadGeometryRows<1>(boundaryRead);
                geometry.radialParameters = Geom::ReadGeometryRows<1>(radialParameters);
                geometry.radialBoundaryWeights = Geom::ReadGeometryRows<4>(radialBoundaryWeights);
                std::get<Detail::CartesianReconstructionBank<dim>>(owner->Cartesian()->bank).ValidateFor(geometry.topology);
                geometry.ValidateDevice(context.device);
                if (context.device == R::Device::Host())
                    geometry.ValidateHost();
                else
                {
                    R::Array<Geometry> host(R::RowLayout::Dense(1, 1));
                    {
                        auto write = host.Write();
                        write.View()(0, 0) = geometry;
                    }
                    descriptor = host.To(context.device, context);
                    descriptor.SetName("CFV/AMG/Cartesian/descriptor", DNDS_ALLOCATION_SITE());
                    descriptorRead.emplace(descriptor.Read({context.device, nullptr}));
                }
            }
        };
        using CartesianAMGReads = std::variant<std::monostate, std::shared_ptr<CartesianAMGRetainedRead<2>>,
                                               std::shared_ptr<CartesianAMGRetainedRead<3>>>;
    }

    struct ReconstructionAMGPlan::Data
    {
        FiniteVolumePlan metrics;
        std::shared_ptr<const Detail::ReconstructionIdentity> identity;
        R::Device device;
        index rows = 0, entries = 0, boundaryPoints = 0;
        int modes = 0;
        R::Array<int> offsets, columns, deviceOffsets, deviceColumns;
        R::Array<LocalIndex> boundaryOffsets;
        R::Array<index> neighbors;
        R::Array<real> values, vectors, injection;
        std::vector<R::Array<int>::ReadLease> intReads;
        std::vector<R::Array<LocalIndex>::ReadLease> indexReads;
        std::optional<R::Array<index>::ReadLease> neighborRead;
        std::vector<R::Array<real>::ReadLease> realReads;
        Detail::ReconstructionAMGGeometry geometry;
        CartesianAMGReads cartesian;
        // Destroy the provider before any borrowed fine storage/read scope.
        std::unique_ptr<Algebra::AmgXPreconditioner> provider;
        Data(FiniteVolumePlan geometry, std::shared_ptr<const Detail::ReconstructionIdentity> owner, R::Device placement)
            : metrics(std::move(geometry)), identity(std::move(owner)), device(placement) {}
    };

    ReconstructionAMGOperator ReconstructionAMGPlan::ExportCartesianOperator(const VariationalReconstructionPlan &source)
    {
        source.Validate();
        DNDS_check_throw_info(source._data && source._data->IsCartesian() && source.Device() == R::Device::Host() &&
                                  source._data->capabilities.sweeps && !source._data->hasRotatedPeriodicity,
                              "Cartesian AMG export requires a host sweep publication without rotated periodicity");
        const auto &data = *source._data;
        const auto &space = data.metrics.Space();
        DNDS_check_throw_info(!space.Distributed() || MPIInfo(space.Communicator()).size == 1,
                              "Cartesian AMG export requires one rank; no principal extraction is implicit");
        ReconstructionAMGOperator result;
        std::visit([&](const auto &bank)
                   {
            constexpr int dim = std::is_same_v<std::decay_t<decltype(bank)>, Detail::CartesianReconstructionBank<2>> ? 2 : 3;
            const CartesianAMGRetainedRead<dim> read(source._data, data.metrics, R::ExecutionContext::Host());
            const auto &g = read.geometry;
            result = ProjectedPattern(data.metrics.NumCell(), int(data.n), [&](index cell, auto emit)
                                               {
                const auto faces = g.topology.Faces(cell);
                for (index slot = 0; slot < faces.size(); ++slot)
                    if (const index other = g.topology.Other(cell, faces[slot], slot); other != UnInitIndex)
                        emit(other); });
            const auto offsets = result.rowOffsets.Read(), columns = result.columns.Read();
            auto values = result.values.Write();
            CPU::AssembleCartesianReconstructionAMG(CPU::CartesianReconstructionAMGSetup<dim>{g, offsets.View(), columns.View(), values.View()});
            for (index row = 0; row < values.View().RowCount(); ++row)
                DNDS_check_throw_info(std::isfinite(values.View()(row, 0)), "Cartesian projected AMG matrix is not finite"); }, data.Cartesian()->bank);
        return result;
    }

    ReconstructionAMGPlan ReconstructionAMGPlan::Prepare(const VariationalReconstructionPlan &source,
                                                         R::ExecutionContext context, ReconstructionAMGStorage storage,
                                                         Algebra::AmgXSettings settings, const FiniteVolumePlan *sharedMetrics,
                                                         const VariationalReconstructionPlan *sharedResident)
    {
        source.Validate();
        DNDS_check_throw_info(storage == ReconstructionAMGStorage::PublicUpload || storage == ReconstructionAMGStorage::NativeStorage,
                              "unknown VR AMG storage selection");
        DNDS_check_throw_info(source.Device() == R::Device::Host() && context.device.space == R::MemorySpace::CUDA &&
                                  source._data && !source._data->hasRotatedPeriodicity && source._data->capabilities.sweeps,
                              "VR AMG needs a host sweep plan, CUDA, and no rotated periodicity");
        const auto &host = *source._data;
        if (!host.IsCartesian())
            DNDS_check_throw_info(!host.Unstructured().rawMatrixB32 && !host.Unstructured().localInverse32,
                                  "VR AMG requires full-precision host matrices");
        const auto &space = host.metrics.Space();
        DNDS_check_throw_info(!space.Distributed() || MPIInfo(space.Communicator()).size == 1,
                              "VR AMG currently supports one rank/device; no hidden principal extraction");
        const index rows = host.metrics.NumCell(), n = host.n;
        DNDS_check_throw_info(rows >= 0 && n > 0 && n <= 19 && rows <= INT_MAX / n, "VR AMG rows/modes exceed provider extent");
        const auto sourceGeometry = host.metrics.AcquireRead();
        if (sharedResident)
        {
            sharedResident->Validate();
            // A device-only unstructured plan releases its host reconstruction.
            // Identity and the placed geometry still belong to the publication.
            DNDS_check_throw_info(sharedResident->_identity == host.identity &&
                                      sharedResident->Device() == context.device &&
                                      sharedResident->MigrationMetrics().SameNumericalDomain(host.metrics),
                                  "VR AMG resident reconstruction belongs to another publication or placement");
        }
        const auto residentMetrics = sharedMetrics ? *sharedMetrics : sharedResident && host.IsCartesian() ? sharedResident->MigrationMetrics()
                                                                                                           : host.metrics.Placed(context.device, context);
        residentMetrics.Validate();
        DNDS_check_throw_info(residentMetrics.SameNumericalDomain(host.metrics) && residentMetrics.Device() == context.device &&
                                  residentMetrics.IntegrationOrder() == host.metrics.IntegrationOrder() &&
                                  residentMetrics.FaceIntegrationOrder() == host.metrics.FaceIntegrationOrder() &&
                                  residentMetrics.SameBoundaryFlags(host.metrics),
                              "VR AMG metric publication, rule or placement differs from its source");
        ReconstructionAMGOperator projected;
        R::Array<real> normalizedVectors, normalizedInjection;
        if (host.IsCartesian())
            projected = ExportCartesianOperator(source);
        else
        {
            const auto offsetRead = host.metrics.CellFaceOffsets().Read(), faceRead = host.Unstructured().faces.Read();
            const auto neighborRead = host.Unstructured().neighbors.Read();
            const auto boundaryRead = host.Unstructured().boundaryOffsets.Read();
            const auto offsets = offsetRead.View(), faces = faceRead.View(), boundary = boundaryRead.View();
            const auto neighbors = neighborRead.View();
            const auto matrixRead = host.SweepMatrices().Read(), vectorRead = host.SweepVectors().Read(), injectionRead = host.SweepInjection().Read();
            const auto matrices = matrixRead.View(), vector = vectorRead.View(), injection = injectionRead.View();
            std::optional<R::Array<real>::ReadLease> inverseRead;
            std::optional<R::Array<uint8_t>::ReadLease> sideRead;
            if (host.settings.storage.Raw())
                inverseRead.emplace(host.Unstructured().localInverse->Read());
            if (host.settings.storage.faceCoupling)
                sideRead.emplace(host.Unstructured().rawFaceSide->Read());
            const auto inverse = inverseRead ? inverseRead->View() : R::ArrayView<const real>{};
            const auto sides = sideRead ? sideRead->View() : R::ArrayView<const uint8_t>{};
            projected = ProjectedPattern(rows, int(n), [&](index cell, auto emit)
                                         {
                for (index entry = offsets(cell, 0); entry < offsets(cell + 1, 0); ++entry)
                    if (const index other = neighbors(entry, 0); other != UnInitIndex) emit(other); });
            normalizedVectors = R::Array<real>(R::RowLayout::Dense(vector.rows, n));
            normalizedInjection = R::Array<real>(R::RowLayout::Dense(injection.rows, n));
            normalizedVectors.SetName("CFV/AMG/setupMeanInjection", DNDS_ALLOCATION_SITE());
            normalizedInjection.SetName("CFV/AMG/setupBoundaryInjection", DNDS_ALLOCATION_SITE());
            const auto offsetReadCSR = projected.rowOffsets.Read(), columnReadCSR = projected.columns.Read();
            auto valueWrite = projected.values.Write(), vectorWrite = normalizedVectors.Write(), injectionWrite = normalizedInjection.Write();
            CPU::AssembleReconstructionAMG({offsetReadCSR.View(), columnReadCSR.View(), offsets, neighbors, faces, boundary,
                                            matrices, vector, injection, inverse, sides, valueWrite.View(), vectorWrite.View(), injectionWrite.View(), int(n),
                                            host.settings.storage.Raw(), host.settings.storage.inverseTriangle, host.settings.storage.faceCoupling});
            for (index i = projected.columns.RowCount() * n * n; i < projected.values.RowCount(); ++i)
                valueWrite.View()(i, 0) = 0;
        }
        ReconstructionAMGPlan result;
        result._data = std::make_shared<Data>(residentMetrics, host.identity, context.device);
        auto &data = *result._data;
        data.rows = rows, data.entries = projected.columns.RowCount(), data.modes = int(n);
        data.offsets = std::move(projected.rowOffsets), data.columns = std::move(projected.columns);
        data.values = projected.values.To(context.device, context);
        data.values.SetName("CFV/AMG/nativeOperator", DNDS_ALLOCATION_SITE());
        const R::ExecutionContext retainedContext{context.device, nullptr};
        if (host.IsCartesian())
        {
            std::optional<VariationalReconstructionPlan> ownedResident;
            if (!sharedResident)
            {
                ReconstructionResidencyOptions options;
                options.sweeps = false;
                options.retainHostPayloads = false;
                ownedResident.emplace(source.Place(context.device, context, options, &residentMetrics));
                sharedResident = &*ownedResident;
            }
            data.boundaryPoints = host.Cartesian()->boundaryFaces.RowCount() * host.Cartesian()->nq;
            std::visit([&](const auto &bank)
                       {
                constexpr int dim = std::is_same_v<std::decay_t<decltype(bank)>, Detail::CartesianReconstructionBank<2>> ? 2 : 3;
                data.cartesian = std::make_shared<CartesianAMGRetainedRead<dim>>(sharedResident->_data, residentMetrics, context); }, sharedResident->_data->Cartesian()->bank);
        }
        else
        {
            data.boundaryPoints = host.Unstructured().boundaryPoints.RowCount();
            data.deviceOffsets = data.offsets.To(context.device, context), data.deviceColumns = data.columns.To(context.device, context);
            data.deviceOffsets.SetName("CFV/AMG/rowOffsets", DNDS_ALLOCATION_SITE());
            data.deviceColumns.SetName("CFV/AMG/columns", DNDS_ALLOCATION_SITE());
            data.neighbors = host.Unstructured().neighbors.To(context.device, context);
            data.boundaryOffsets = host.Unstructured().boundaryOffsets.To(context.device, context);
            data.vectors = normalizedVectors.To(context.device, context), data.injection = normalizedInjection.To(context.device, context);
            data.vectors.SetName("CFV/AMG/meanInjection", DNDS_ALLOCATION_SITE());
            data.injection.SetName("CFV/AMG/boundaryInjection", DNDS_ALLOCATION_SITE());
            data.neighbors.SetName("CFV/AMG/neighbors", DNDS_ALLOCATION_SITE());
            data.boundaryOffsets.SetName("CFV/AMG/boundaryOffsets", DNDS_ALLOCATION_SITE());
            for (const R::Array<int> &array : {std::cref(data.deviceOffsets), std::cref(data.deviceColumns)})
                data.intReads.push_back(array.Read(retainedContext));
            data.neighborRead.emplace(data.neighbors.Read(retainedContext));
            for (const R::Array<LocalIndex> &array : {std::cref(data.metrics.CellFaceOffsets()), std::cref(data.boundaryOffsets)})
                data.indexReads.push_back(array.Read(retainedContext));
            for (const R::Array<real> &array : {std::cref(data.values), std::cref(data.vectors), std::cref(data.injection)})
                data.realReads.push_back(array.Read(retainedContext));
            data.geometry = {data.indexReads[0].View(), data.neighborRead->View(), data.indexReads[1].View(),
                             data.realReads[1].View(), data.realReads[2].View(), data.intReads[0].View(), data.intReads[1].View(), data.realReads[0].View(), int(n)};
        }
        // Every source/read and route is admitted before provider mutation.
        // Provider ownership is last in Data, so borrowed fine storage and
        // geometry reads survive its destruction and queued completion.
        settings.blockFormat = Algebra::AmgXBlockFormat::RowMajor;
        data.provider = std::make_unique<Algebra::AmgXPreconditioner>(context.device, settings);
        data.provider->SetPattern(data.offsets, data.columns, int(n), false);
        if (storage == ReconstructionAMGStorage::NativeStorage)
            data.provider->AttachValues(context, data.values);
        else
        {
            const auto read = data.values.Read(context);
            auto view = read.View();
            view.rows = data.entries * n * n;
            data.provider->UpdateValuesBorrowed(context, view);
        }
        return result;
    }

    ReconstructionAMGWorkspace ReconstructionAMGPlan::BuildWorkspace(index components) const
    {
        DNDS_check_throw_info(_data && components > 0 && components <= INT_MAX / _data->modes, "invalid VR AMG component count");
        ReconstructionAMGWorkspace work{R::Array<real>(R::RowLayout::Dense(_data->rows, components * _data->modes), _data->device),
                                        R::Array<real>(R::RowLayout::Dense(_data->rows * _data->modes, 1), _data->device),
                                        R::Array<real>(R::RowLayout::Dense(_data->rows * _data->modes, 1), _data->device), components};
        work.defect.SetName("CFV/AMG/defect", DNDS_ALLOCATION_SITE());
        work.packedDefect.SetName("CFV/AMG/componentRHS", DNDS_ALLOCATION_SITE());
        work.packedCorrection.SetName("CFV/AMG/componentCorrection", DNDS_ALLOCATION_SITE());
        return work;
    }
    ReconstructionBoundaryValues ReconstructionAMGPlan::PlaceBoundaryValues(const ReconstructionBoundaryValues &source) const
    {
        DNDS_check_throw_info(_data && source.plan == _data->identity, "VR AMG boundary belongs to another reconstruction plan");
        auto result = source;
        result.values = source.values.To(_data->device, {_data->device, nullptr});
        return result;
    }
    void ReconstructionAMGPlan::SubmitDefectCorrection(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                       const FVField &mean, const FVField &input,
                                                       const ReconstructionBoundaryValues &boundary, FVField &output,
                                                       ReconstructionAMGWorkspace &work) const
    {
        DNDS_check_throw_info(_data && engine.Owns(stream) && stream.Context().device == _data->device, "VR AMG stream differs");
        auto data = _data;
        data->metrics.Validate();
        const index components = work.components, width = components * data->modes;
        DNDS_check_throw_info(components > 0 && components <= INT_MAX / data->modes &&
                                  work.defect.RowCount() == data->rows && work.defect.Layout().Width() == width &&
                                  work.packedDefect.RowCount() == data->rows * data->modes && work.packedDefect.Layout().Width() == 1 &&
                                  work.packedCorrection.RowCount() == data->rows * data->modes && work.packedCorrection.Layout().Width() == 1,
                              "VR AMG workspace shape differs");
        for (const FVField &field : {std::cref(mean), std::cref(input), std::cref(output)})
            DNDS_check_throw_info(field.Space().Same(data->metrics.Space()) && field.Device() == data->device, "VR AMG field space/device differs");
        DNDS_check_throw_info(mean.Width() == components && input.Width() == width && output.Width() == width &&
                                  boundary.plan == data->identity && boundary.values.GetDevice() == data->device &&
                                  boundary.values.RowCount() == data->boundaryPoints &&
                                  (!data->boundaryPoints || boundary.values.Layout().Width() == components) &&
                                  !input.Owned().Storage().Overlaps(output.Owned().Storage()) &&
                                  !mean.Owned().Storage().Overlaps(output.Owned().Storage()),
                              "VR AMG field width/alias differs");
        for (const R::Array<real> &array : {std::cref(mean.Owned()), std::cref(input.Owned()), std::cref(output.Owned()), std::cref(work.defect),
                                            std::cref(work.packedDefect), std::cref(work.packedCorrection), std::cref(boundary.values)})
            DNDS_check_throw_info(array.GetDevice() == data->device && array.Layout().Kind() == R::RowLayoutKind::Table,
                                  "VR AMG requires resident AoS fields/scratch");
        Algebra::Detail::RequirePairwiseDisjoint<R::Array<real>, R::Array<real>>(
            {std::cref(output.Owned()), std::cref(work.defect), std::cref(work.packedDefect), std::cref(work.packedCorrection)},
            {std::cref(mean.Owned()), std::cref(input.Owned()), std::cref(boundary.values), std::cref(data->values)},
            "VR AMG output/scratch aliases an operand");
        R::SubmitArrays(engine, stream, [data](R::ExecutionContext context, auto means, auto values, auto bc, auto defect)
                        { std::visit([&](const auto &cartesian)
                                     {
                if constexpr (std::is_same_v<std::decay_t<decltype(cartesian)>, std::monostate>)
                    Detail::BuildReconstructionAMGDefect(context, data->geometry, means, values, bc, defect);
                else
                    Detail::BuildCartesianReconstructionAMGDefect(context, cartesian->geometry, cartesian->descriptorRead->View(), means, values, bc, defect); }, data->cartesian); }, R::Read(mean.Owned()), R::Read(input.Owned()), R::Read(boundary.values), R::Write(work.defect));
        // TODO(LVR_AMGX, deferred): the true gated residual is
        // (I-D)*(b-A*x)+D*(target-x); reuse this base hierarchy as a preconditioner
        // rather than blending a solved base result. See docs/guides/amgx.md.
        // TODO(AMGX_STREAM_ORDERED, deferred): queue component adaptation and a
        // preallocated provider V-cycle on the managed caller stream.
        // The current provider is a deliberate host boundary. Drain MPI progress
        // before any provider-wide CUDA join, identically to the flow adapter.
        for (index component = 0; component < components; ++component)
        {
            R::SubmitArrays(engine, stream, [data, component](R::ExecutionContext context, auto source, auto packed)
                            { Detail::GatherReconstructionAMGComponent(context, source, packed, component, data->modes); }, R::Read(work.defect), R::Write(work.packedDefect));
            engine.Synchronize();
            {
                const auto read = work.packedDefect.Read(stream.Context());
                auto write = work.packedCorrection.Write(stream.Context());
                data->provider->ApplyBorrowed(stream.Context(), read.View(), write.View());
            }
            R::SubmitArrays(engine, stream, [data, component](R::ExecutionContext context, auto source, auto packed, auto destination)
                            { std::visit([&](const auto &cartesian)
                                         {
                    if constexpr (std::is_same_v<std::decay_t<decltype(cartesian)>, std::monostate>)
                        Detail::ScatterReconstructionAMGComponent(context, source, packed, destination, component, data->modes);
                    else
                        Detail::ScatterCartesianReconstructionAMGComponent(context, cartesian->geometry.topology.activeFaces.active,
                                                                            source, packed, destination, component, data->modes); }, data->cartesian); }, R::Read(input.Owned()), R::Read(work.packedCorrection), component == 0 ? R::Write(output.Owned()) : R::ReadWrite(output.Owned()));
        }
    }
    Algebra::AmgXMemorySnapshot ReconstructionAMGPlan::MemorySnapshot() const
    {
        DNDS_check_throw_info(_data, "empty VR AMG plan");
        return _data->provider->MemorySnapshot();
    }
    const R::Array<real> &ReconstructionAMGPlan::MatrixValues() const
    {
        DNDS_check_throw_info(_data, "empty VR AMG plan");
        return _data->values;
    }
    const R::Array<int> &ReconstructionAMGPlan::RowOffsets() const
    {
        DNDS_check_throw_info(_data, "empty VR AMG plan");
        return _data->offsets;
    }
    const R::Array<int> &ReconstructionAMGPlan::Columns() const
    {
        DNDS_check_throw_info(_data, "empty VR AMG plan");
        return _data->columns;
    }
#ifndef DNDS_USE_CUDA
    namespace Detail
    {
        void BuildReconstructionAMGDefect(R::ExecutionContext, ReconstructionAMGGeometry, R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<real>)
        {
            DNDS_check_throw_info(false, "CUDA VR AMG is unavailable");
        }
        void GatherReconstructionAMGComponent(R::ExecutionContext, R::ArrayView<const real>, R::ArrayView<real>, index, int)
        {
            DNDS_check_throw_info(false, "CUDA VR AMG is unavailable");
        }
        void ScatterReconstructionAMGComponent(R::ExecutionContext, R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<real>, index, int)
        {
            DNDS_check_throw_info(false, "CUDA VR AMG is unavailable");
        }
        template <int dim>
        void BuildCartesianReconstructionAMGDefect(R::ExecutionContext, const CartesianReconstructionAMGGeometry<dim> &,
                                                   R::ArrayView<const CartesianReconstructionAMGGeometry<dim>>,
                                                   R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<real>)
        {
            DNDS_check_throw_info(false, "CUDA Cartesian VR AMG is unavailable");
        }
        template void BuildCartesianReconstructionAMGDefect(R::ExecutionContext, const CartesianReconstructionAMGGeometry<2> &,
                                                            R::ArrayView<const CartesianReconstructionAMGGeometry<2>>,
                                                            R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<real>);
        template void BuildCartesianReconstructionAMGDefect(R::ExecutionContext, const CartesianReconstructionAMGGeometry<3> &,
                                                            R::ArrayView<const CartesianReconstructionAMGGeometry<3>>,
                                                            R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<real>);
        void ScatterCartesianReconstructionAMGComponent(R::ExecutionContext, Geom::GeometryRows<uint8_t, 1>, R::ArrayView<const real>,
                                                        R::ArrayView<const real>, R::ArrayView<real>, index, int)
        {
            DNDS_check_throw_info(false, "CUDA Cartesian VR AMG is unavailable");
        }
    }
#endif
}
