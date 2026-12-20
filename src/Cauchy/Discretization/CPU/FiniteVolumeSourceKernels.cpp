#include "Cauchy/Discretization/CPU/FiniteVolumeSourceKernels.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "DNDS/Algebra/BlockIndex.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Cauchy/Discretization/RANSReconstruction.hpp"
#include "Cauchy/Physics/PerfectGasPoint.hpp"
#include "Physics/Incompressible/RANSPoint.hpp"
#include <limits>

namespace DNDS::Cauchy::CPU
{
    using namespace EquationFVDetail;
    template <class Geometry>
    static NumericalStatus BodyMean(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation,
                                    index cell, BodyForcingParameters &forcing, real (&mean)[5]) noexcept
    {
        forcing = request.forcing;
        if (!forcing.Enabled())
            return {};
        forcing.rate *= request.geometry.BodyForcingWeight(cell);
        if (!forcing.Enabled())
            return {};
        const int n = equation.IsACM() ? 4 : 5;
        for (int j = 0; j < n; ++j)
        {
            mean[j] = request.flowMean(cell, j);
            if (!std::isfinite(mean[j]))
                return NumericalStatus{NumericalError::InvalidState}.At(cell);
        }
        if (!equation.IsACM())
        {
            FlowState flow;
            std::copy_n(mean, 5, flow.begin());
            const auto properties = TryPerfectGasPoint(equation.Gas(), flow, false);
            if (!properties)
                return properties.status.At(cell);
        }
        return {};
    }
    template <class Geometry>
    static NumericalStatus BodyContribution(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation,
                                            index cell, bool needDerivative, BodyForcingParameters &forcing,
                                            real (&source)[5], real (&derivative)[25]) noexcept
    {
        real mean[5]{};
        const auto status = BodyMean(request, equation, cell, forcing, mean);
        if (!status || !forcing.Enabled())
            return status;
        const real volume = request.geometry.CellVolume(cell);
        if (!(std::isfinite(volume) && volume > 0))
            return NumericalStatus{NumericalError::InvalidState}.At(cell);
        const int n = equation.IsACM() ? 4 : 5;
        if (equation.IsACM())
        {
            forcing.Evaluate<true>(mean, source);
            if (needDerivative)
                forcing.Derivative<true>(mean, derivative, n);
        }
        else
        {
            forcing.Evaluate<false>(mean, source);
            if (needDerivative)
                forcing.Derivative<false>(mean, derivative, n);
        }
        for (int j = 0; j < n; ++j)
        {
            source[j] *= volume;
            if (!std::isfinite(source[j]))
                return NumericalStatus{NumericalError::InvalidState}.At(cell);
        }
        if (needDerivative)
            for (int j = 0; j < n * n; ++j)
            {
                derivative[j] *= -volume;
                if (!std::isfinite(derivative[j]))
                    return NumericalStatus{NumericalError::InvalidState}.At(cell);
            }
        return {};
    }
    template <class Geometry>
    static NumericalStatus AssembleCenterSourceJacobianRows(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation, PointEvaluator &evaluator,
                                                            PointScratch &point, index first, index last) noexcept
    {
        // Direction descriptors have exactly three entries. Validate once,
        // before both the point scratch fill and any output mutation.
        const int dimension = request.dimension;
        if (dimension < 1 || dimension > 3)
            return NumericalStatus{NumericalError::InvalidInput};
        const index nv = request.components;
        const int independent = request.independentSpecies;
        for (index i = first; i < last; ++i)
        {
            const index iCell = request.rows.RowAt(i);
            if (!request.geometry.IsActive(iCell))
                continue;
            if (request.constitutive)
            {
                const real volume = request.geometry.CellVolume(iCell);
                Gather(request.blocks, iCell, point, false);
                if (request.ransFirst >= 0)
                    for (index iBlock = 0; iBlock < request.locations.size(); ++iBlock)
                    {
                        const auto location = request.locations[iBlock];
                        for (index j = 0; j < location.componentNumber; ++j)
                            for (int d = 0; d < dimension; ++d)
                                point.gradient(request.logicalFirst[iBlock] + j, d) = request.gradients[location.physicalField][d](iCell, location.firstComponent + j);
                    }
                PointProperties properties;
                if (!equation.IsACM())
                {
                    const auto status = evaluator.TryEvaluate(point.Flow(request.flowFirst), point.Species(request.speciesFirst, independent), 0,
                                                              {request.ransFirst >= 0, false, bool(request.linearization), request.chemical, request.chemical}, properties);
                    if (!status)
                        return status.At(iCell);
                    if (request.linearization)
                    {
                        const auto stored = request.linearization->FillRow(iCell, point, properties);
                        if (!stored)
                            return stored;
                    }
                }
                if (request.ransFirst >= 0)
                {
                    const auto &model = equation.RANS();
                    const auto distance = request.walls.cellMean(iCell, 0);
                    const auto length = request.CellLength(iCell);
                    const auto input = equation.IsACM()
                                           ? Physics::Incompressible::RANSPoint(point.values, point.gradient, model.ComponentNumber(), equation.ACMParameters().kinematicViscosity, distance, length)
                                           : RANSPoint(point, request.flowFirst, request.ransFirst, model, properties, distance, length);
                    const auto destruction = model.TrySource(input, 1);
                    if (!destruction)
                        return destruction.status.At(iCell);
                    for (int j = 0; j < model.ComponentNumber(); ++j)
                    {
                        const index row = request.ransFirst + j;
                        auto &entry = request.matrix(iCell, request.fullBlock ? row + nv * row : row);
                        const real diagonal = request.scale * volume * destruction.value[j];
                        if (equation.IsACM())
                            entry = diagonal; // ACM assembles its complete flux/temporal row next.
                        else
                            entry += diagonal;
                    }
                }
                if (request.chemical)
                    for (int j = 0; j < 5 + independent; ++j)
                    {
                        const index column = j < 5 ? request.flowFirst + j : request.speciesFirst + j - 5;
                        for (int k = 0; k < independent; ++k)
                        {
                            const index row = request.speciesFirst + k;
                            const real derivative = properties.sourceJacobian(k, j);
                            if (!std::isfinite(derivative))
                                return NumericalStatus{NumericalError::InvalidState}.At(iCell);
                            if (request.fullBlock || row == column)
                                request.matrix(iCell, request.fullBlock ? (request.rowMajorBlocks ? row * nv + column : row + nv * column) : row) -= request.scale * volume * derivative;
                        }
                    }
            }
            real source[5]{}, derivative[25]{};
            BodyForcingParameters forcing;
            const auto status = BodyContribution(request, equation, iCell, true, forcing, source, derivative);
            if (!status)
                return status;
            if (forcing.Enabled())
            {
                const int n = equation.IsACM() ? 4 : 5;
                for (int row = 0; row < n; ++row)
                    for (int col = 0; col < n; ++col)
                        if (request.fullBlock || row == col)
                        {
                            const index r = request.flowFirst + row, c = request.flowFirst + col;
                            const index entry = request.fullBlock ? Algebra::DenseBlockEntry(r, c, nv, request.rowMajorBlocks) : r;
                            request.matrix(iCell, entry) += request.scale * derivative[row * n + col];
                        }
            }
        }
        return {};
    }
    namespace
    {
        template <class Geometry>
        using PointSampler = void (*)(const SourceKernelRequestT<Geometry> &, index, index, const real (&)[4][19], PointScratch &);
        template <int Width>
        auto CompactRows(RHSScalarView rows)
        {
            return Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<Width, Width>>{
                rows.data, nullptr, rows.rows, Width, Width, nullptr, Runtime::RowLayoutKind::Table, rows.device};
        }
        template <int C, int D, int M, class Geometry>
        void SampleCompactPoint(const SourceKernelRequestT<Geometry> &request, index cell, index, const real (&basis)[4][19], PointScratch &point)
        {
            const auto mean = CompactRows<C>(request.samples[0])[cell];
            for (int j = 0; j < C; ++j)
            {
                point.values[j] = mean[j];
                if constexpr (M > 0)
                {
                    const auto coefficients = CompactRows<C * M>(request.coefficients[0])[cell];
                    for (int m = 0; m < M; ++m)
                        point.values[j] += basis[0][m] * coefficients[j * M + m];
                    for (int d = 0; d < D; ++d)
                    {
                        real value = 0;
                        for (int m = 0; m < M; ++m)
                            value += basis[1 + d][m] * coefficients[j * M + m];
                        point.gradient(j, d) = value;
                    }
                }
                else
                {
                    const auto gradient = CompactRows<C * D>(request.gradients[0][0].values)[cell];
                    for (int d = 0; d < D; ++d)
                        point.gradient(j, d) = gradient[j * D + d];
                }
            }
        }
        template <class Geometry>
        void SampleGenericPoint(const SourceKernelRequestT<Geometry> &request, index iCell, index iPoint, const real (&basis)[4][19], PointScratch &point)
        {
            const int modes = request.geometry.ModeCount(), dimension = request.dimension;
            for (index iBlock = 0; iBlock < request.locations.size(); ++iBlock)
            {
                const auto location = request.locations[iBlock];
                const index inputRow = request.cellInputs || modes > 0 ? iCell : iPoint;
                const auto values = request.samples[location.physicalField][inputRow];
                for (index j = 0; j < location.componentNumber; ++j)
                {
                    const index logical = request.logicalFirst[iBlock] + j, physical = location.firstComponent + j;
                    point.values[logical] = values[physical];
                    if (modes > 0)
                    {
                        const auto coefficients = request.coefficients[location.physicalField][iCell];
                        for (int m = 0; m < modes; ++m)
                            point.values[logical] += basis[0][m] * coefficients[physical * modes + m];
                        if (request.ransFirst >= 0)
                            for (int d = 0; d < dimension; ++d)
                            {
                                real derivative = 0;
                                for (int m = 0; m < modes; ++m)
                                    derivative += basis[1 + d][m] * coefficients[physical * modes + m];
                                point.gradient(logical, d) = derivative;
                            }
                    }
                    else if (request.ransFirst >= 0)
                    {
                        const int gradDim = std::min(dimension, 3);
                        for (int d = 0; d < gradDim; ++d)
                            point.gradient(logical, d) = request.gradients[location.physicalField][d](inputRow, physical);
                    }
                }
            }
        }
        template <int C, int D, class Geometry>
        PointSampler<Geometry> SelectModes(int modes)
        {
            if (modes == 0)
                return SampleCompactPoint<C, D, 0, Geometry>;
            if (modes == D)
                return SampleCompactPoint<C, D, D, Geometry>;
            if (modes == (D == 2 ? 5 : 9))
                return SampleCompactPoint < C, D, D == 2 ? 5 : 9, Geometry > ;
            if (modes == (D == 2 ? 9 : 19))
                return SampleCompactPoint < C, D, D == 2 ? 9 : 19, Geometry > ;
            return SampleGenericPoint<Geometry>;
        }
        template <class Geometry>
        PointSampler<Geometry> SelectSourcePointSampler(const SourceKernelRequestT<Geometry> &r, const EquationSystem &equation)
        {
            // Only the common RANS combined AoS layout specializes point
            // construction. Thermodynamics, cell integration, and matrix
            // placement still run through the same worker-local arithmetic.
            if (equation.HasMixture() || r.ransFirst < 0 || r.samples.size() != 1)
                return SampleGenericPoint<Geometry>;
            const int c = int(r.components), d = r.dimension, m = r.geometry.ModeCount();
            const auto compact = [](RHSScalarView a, index w)
            { return a.kind == Runtime::RowLayoutKind::Table && a.Width() == w && a.stride == w; };
            if (!compact(r.samples[0], c))
                return SampleGenericPoint<Geometry>;
            for (index b = 0; b < r.locations.size(); ++b)
                if (r.locations[b].physicalField != 0 || r.locations[b].firstComponent != r.logicalFirst[b])
                    return SampleGenericPoint<Geometry>;
            if (m > 0)
            {
                if (r.coefficients.size() != 1 || !compact(r.coefficients[0], c * m))
                    return SampleGenericPoint<Geometry>;
            }
            else
            {
                if (!r.cellInputs || r.gradients.size() != 1)
                    return SampleGenericPoint<Geometry>;
                for (int k = 0; k < d; ++k)
                {
                    const auto &g = r.gradients[0][k];
                    if (!compact(g.values, c * d) || g.componentStride != d || g.direction != k || g.values.data != r.gradients[0][0].values.data)
                        return SampleGenericPoint<Geometry>;
                }
            }
            switch (c)
            {
            case 5:
                return d == 2 ? SelectModes<5, 2, Geometry>(m) : SelectModes<5, 3, Geometry>(m);
            case 6:
                return d == 2 ? SelectModes<6, 2, Geometry>(m) : SelectModes<6, 3, Geometry>(m);
            case 7:
                return d == 2 ? SelectModes<7, 2, Geometry>(m) : SelectModes<7, 3, Geometry>(m);
            default:
                return SampleGenericPoint<Geometry>;
            }
        }
    }
    template <bool ProduceResidual, bool ProduceDerivative, class Geometry>
    static NumericalStatus EvaluateVolumeSourceRows(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation, PointEvaluator &evaluator,
                                                    SourceRowScratch &worker, index first, index last) noexcept
    {
        auto &point = worker.point;
        auto &rowRHS = worker.rowRHS;
        auto &rowDerivative = worker.rowDerivative;
        const int dimension = request.dimension;
        if (dimension < 1 || dimension > 3)
            return NumericalStatus{NumericalError::InvalidInput};
        const auto samplePoint = SelectSourcePointSampler(request, equation);
        const index nv = request.components;
        const int independent = request.independentSpecies;
        if constexpr (ProduceDerivative)
            rowDerivative.resize(request.fullBlock ? nv * nv : nv);
        for (index i = first; i < last; ++i)
        {
            const index iCell = request.rows.RowAt(i);
            if (!request.geometry.IsActive(iCell))
            {
                // This is an additive operation: inactive destination bytes
                // are held. A freshly published derivative record is neutral.
                if constexpr (ProduceResidual && ProduceDerivative)
                    for (index j = 0; j < index(rowDerivative.size()); ++j)
                        request.preparedDerivative(iCell, j) = 0;
                continue;
            }
            if constexpr (ProduceResidual)
            {
                if (request.chemical)
                    for (int k = 0; k < independent; ++k)
                        rowRHS[request.speciesFirst + k] = request.speciesOutput(iCell, k);
                if (request.ransFirst >= 0)
                    for (int k = 0; k < equation.RANS().ComponentNumber(); ++k)
                        rowRHS[request.ransFirst + k] = request.ransOutput(iCell, k);
            }
            if constexpr (ProduceDerivative)
                std::fill(rowDerivative.begin(), rowDerivative.end(), real(0));
            if (request.constitutive)
                for (index iPoint = request.geometry.Begin(iCell); iPoint < request.geometry.End(iCell); ++iPoint)
                {
                    const int modes = request.geometry.ModeCount();
                    real basis[4][19];
                    if (modes > 0)
                        request.geometry.Fill(iCell, iPoint, request.ransFirst >= 0 ? dimension + 1 : 1, basis);
                    samplePoint(request, iCell, iPoint, basis, point);
                    if (request.ransFirst >= 0)
                    {
                        const auto &model = equation.RANS();
                        const RANSReconstructionView rans{model.Kind(), model.ComponentNumber()};
                        const auto mean = request.ransMean[iCell];
                        auto *values = point.values.data() + request.ransFirst;
                        rans.RepairPoint(mean, values);
                    }
                    PointProperties properties;
                    if (!equation.IsACM())
                    {
                        const auto status = evaluator.TryEvaluate(point.Flow(request.flowFirst), point.Species(request.speciesFirst, independent), 0,
                                                                  {request.ransFirst >= 0, false, false, request.chemical, ProduceDerivative && request.chemical}, properties);
                        if (!status)
                            return status.At(iCell, iPoint);
                    }
                    const real weight = request.geometry.Weight(iPoint);
                    if (request.chemical)
                    {
                        if constexpr (ProduceResidual)
                            for (int k = 0; k < independent; ++k)
                                rowRHS[request.speciesFirst + k] += weight * properties.chemicalSource[k];
                        if constexpr (ProduceDerivative)
                            for (int k = 0; k < independent; ++k)
                                for (int j = 0; j < 5 + independent; ++j)
                                {
                                    const index column = j < 5 ? request.flowFirst + j : request.speciesFirst + j - 5;
                                    const index row = request.speciesFirst + k;
                                    const real derivative = properties.sourceJacobian(k, j);
                                    if (!std::isfinite(derivative))
                                        return NumericalStatus{NumericalError::InvalidState}.At(iCell, iPoint);
                                    if (request.fullBlock || row == column)
                                        rowDerivative[request.fullBlock ? row * nv + column : row] -= weight * derivative;
                                }
                    }
                    if (request.ransFirst >= 0)
                    {
                        const auto &model = equation.RANS();
                        const real distance = request.walls.cells(iCell, iPoint - request.geometry.Begin(iCell));
                        const auto input = equation.IsACM()
                                               ? Physics::Incompressible::RANSPoint(point.values, point.gradient, model.ComponentNumber(), equation.ACMParameters().kinematicViscosity, distance, request.CellLength(iCell))
                                               : RANSPoint(point, request.flowFirst, request.ransFirst, model, properties, distance, request.CellLength(iCell));
                        if constexpr (ProduceResidual)
                        {
                            const auto source = model.TrySource(input);
                            if (!source)
                                return source.status.At(iCell, iPoint);
                            for (int j = 0; j < model.ComponentNumber(); ++j)
                                rowRHS[request.ransFirst + j] += weight * source.value[j];
                        }
                        if constexpr (ProduceDerivative)
                        {
                            const auto destruction = model.TrySource(input, 1);
                            if (!destruction)
                                return destruction.status.At(iCell, iPoint);
                            for (int j = 0; j < model.ComponentNumber(); ++j)
                            {
                                const index row = request.ransFirst + j;
                                rowDerivative[request.fullBlock ? row * nv + row : row] += weight * destruction.value[j];
                            }
                        }
                    }
                }
            real force[5]{}, derivative[25]{};
            BodyForcingParameters forcing;
            const auto bodyStatus = BodyContribution(request, equation, iCell, ProduceDerivative, forcing, force, derivative);
            if (!bodyStatus)
                return bodyStatus;
            if (forcing.Enabled())
            {
                const int n = equation.IsACM() ? 4 : 5;
                if constexpr (ProduceResidual)
                {
                    for (int j = 0; j < n; ++j)
                    {
                        request.flowOutput(iCell, j) += force[j];
                        if (request.lowFlowOutput.RowCount())
                            request.lowFlowOutput(iCell, j) += force[j];
                    }
                }
                if constexpr (ProduceDerivative)
                {
                    for (int row = 0; row < n; ++row)
                        for (int col = 0; col < n; ++col)
                            if (request.fullBlock || row == col)
                            {
                                const index r = request.flowFirst + row, c = request.flowFirst + col;
                                rowDerivative[request.fullBlock ? r * nv + c : r] += derivative[row * n + col];
                            }
                }
            }
            if constexpr (ProduceResidual)
            {
                if (request.chemical)
                    for (int k = 0; k < independent; ++k)
                        request.speciesOutput(iCell, k) = rowRHS[request.speciesFirst + k];
                if (request.ransFirst >= 0)
                    for (int k = 0; k < equation.RANS().ComponentNumber(); ++k)
                        request.ransOutput(iCell, k) = rowRHS[request.ransFirst + k];
            }
            if constexpr (ProduceDerivative)
            {
                for (index k = 0; k < index(rowDerivative.size()); ++k)
                    if constexpr (ProduceResidual)
                        request.preparedDerivative(iCell, k) = rowDerivative[k];
                    else
                    {
                        const index entry = request.fullBlock && !request.rowMajorBlocks ? (k % nv) * nv + k / nv : k;
                        request.matrix(iCell, entry) += request.scale * rowDerivative[k];
                    }
            }
        }
        return {};
    }
    namespace
    {
        template <class Request, class Operation>
        NumericalStatus SourceWorkers(const Request &request, const EquationSystem &equation,
                                      SpanView<SourceWorkerScratch> workers, Operation operation) noexcept
        {
            if (workers.empty())
                return NumericalStatus{NumericalError::InvalidInput};
            OMP::ForRows(0, workers.size(), [&](index iWorker)
                         {
                const index quotient = request.rows.RowCount() / workers.size(), remainder = request.rows.RowCount() % workers.size();
                const index first = iWorker * quotient + std::min(iWorker, remainder);
                auto &worker = workers[iWorker];
                DNDS_assert(index(worker.point.values.size()) == request.components);
                worker.status = operation(request, equation, worker.evaluator, worker,
                                          first, first + quotient + (iWorker < remainder)); });
            // Contiguous ranges make the first failing slot the earliest cell.
            for (const auto &worker : workers)
                if (!worker.status)
                    return worker.status;
            return {};
        }
    }
    template <class Geometry>
    NumericalStatus AssembleCenterSourceJacobian(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation, PointEvaluator &evaluator) noexcept
    {
        PointScratch point(request.components);
        return AssembleCenterSourceJacobianRows(request, equation, evaluator, point, 0, request.rows.RowCount());
    }
    template <class Geometry>
    NumericalStatus AssembleCenterSourceJacobian(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation, SpanView<SourceWorkerScratch> workers) noexcept
    {
        return SourceWorkers(request, equation, workers, [](const auto &r, const auto &eq, auto &e, auto &w, index first, index last)
                             { return AssembleCenterSourceJacobianRows(r, eq, e, w.point, first, last); });
    }
    template <class Geometry>
    NumericalStatus AddQuadratureSourceJacobian(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation, PointEvaluator &evaluator) noexcept
    {
        SourceRowScratch row(request.components);
        return EvaluateVolumeSourceRows<false, true>(request, equation, evaluator, row, 0, request.rows.RowCount());
    }
    template <class Geometry>
    NumericalStatus AddQuadratureSourceJacobian(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation, SpanView<SourceWorkerScratch> workers) noexcept
    {
        return SourceWorkers(request, equation, workers, EvaluateVolumeSourceRows<false, true, Geometry>);
    }
    template <class Geometry>
    NumericalStatus EvaluateVolumeSource(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation, PointEvaluator &evaluator) noexcept
    {
        SourceRowScratch row(request.components);
        return request.preparedDerivative.data
                   ? EvaluateVolumeSourceRows<true, true>(request, equation, evaluator, row, 0, request.rows.RowCount())
                   : EvaluateVolumeSourceRows<true, false>(request, equation, evaluator, row, 0, request.rows.RowCount());
    }
    template <class Geometry>
    NumericalStatus EvaluateVolumeSource(const SourceKernelRequestT<Geometry> &request, const EquationSystem &equation, SpanView<SourceWorkerScratch> workers) noexcept
    {
        return request.preparedDerivative.data
                   ? SourceWorkers(request, equation, workers, EvaluateVolumeSourceRows<true, true, Geometry>)
                   : SourceWorkers(request, equation, workers, EvaluateVolumeSourceRows<true, false, Geometry>);
    }
    namespace
    {
        SourceKernelRequestT<LegacyVolumeSourceGeometry> LegacyRequest(const SourceKernelRequest &source)
        {
            SourceKernelRequestT<LegacyVolumeSourceGeometry> result;
            static_cast<SourceKernelRequest &>(result) = source;
            result.geometry = {source.metric.cellVolume, source.offsets, source.weights, source.basis};
            return result;
        }
    }
#define DNDS_SOURCE_LEGACY_WRAPPER(Name)                                                                                                     \
    NumericalStatus Name(const SourceKernelRequest &request, const EquationSystem &equation, PointEvaluator &evaluator) noexcept             \
    {                                                                                                                                        \
        return Name(LegacyRequest(request), equation, evaluator);                                                                            \
    }                                                                                                                                        \
    NumericalStatus Name(const SourceKernelRequest &request, const EquationSystem &equation, SpanView<SourceWorkerScratch> workers) noexcept \
    {                                                                                                                                        \
        return Name(LegacyRequest(request), equation, workers);                                                                              \
    }
    DNDS_SOURCE_LEGACY_WRAPPER(AssembleCenterSourceJacobian)
    DNDS_SOURCE_LEGACY_WRAPPER(AddQuadratureSourceJacobian)
    DNDS_SOURCE_LEGACY_WRAPPER(EvaluateVolumeSource)
#undef DNDS_SOURCE_LEGACY_WRAPPER
#define DNDS_SOURCE_INSTANTIATE(Name, Geometry)                                                                               \
    template NumericalStatus Name(const SourceKernelRequestT<Geometry> &, const EquationSystem &, PointEvaluator &) noexcept; \
    template NumericalStatus Name(const SourceKernelRequestT<Geometry> &, const EquationSystem &, SpanView<SourceWorkerScratch>) noexcept;
#define DNDS_SOURCE_GEOMETRY_INSTANTIATE(Geometry)                  \
    DNDS_SOURCE_INSTANTIATE(AssembleCenterSourceJacobian, Geometry) \
    DNDS_SOURCE_INSTANTIATE(AddQuadratureSourceJacobian, Geometry)  \
    DNDS_SOURCE_INSTANTIATE(EvaluateVolumeSource, Geometry)
    DNDS_SOURCE_GEOMETRY_INSTANTIATE(LegacyVolumeSourceGeometry)
    DNDS_SOURCE_GEOMETRY_INSTANTIATE(StoredVolumeSourceGeometry)
    DNDS_SOURCE_GEOMETRY_INSTANTIATE(CartesianVolumeSourceGeometry<2>)
    DNDS_SOURCE_GEOMETRY_INSTANTIATE(CartesianVolumeSourceGeometry<3>)
#undef DNDS_SOURCE_GEOMETRY_INSTANTIATE
#undef DNDS_SOURCE_INSTANTIATE
    template <class Cells>
    void ApplyVolumeSourceDerivative(Cells cells, Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows> source, RHSOutputView diagonal,
                                     index n, bool full, bool rowMajor, real scale)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), cells, source, diagonal);
        DNDS_check_throw_info(n > 0 && n <= std::numeric_limits<index>::max() / n && std::isfinite(scale) &&
                                  cells.NumCell() == source.RowCount() && source.RowCount() == diagonal.RowCount() &&
                                  source.Width() == n * n && diagonal.Width() == (full ? n * n : n) &&
                                  (!source.data || source.data != diagonal.data),
                              "invalid source derivative block placement");
        OMP::ForRows(0, source.RowCount(), [&](index cell)
                     {
            if (!cells.IsActive(cell)) return;
            for (index row = 0; row < n; ++row)
                if (full)
                    for (index col = 0; col < n; ++col)
                        diagonal(cell, Algebra::DenseBlockEntry(row, col, n, rowMajor)) += scale * source(cell, row * n + col);
                else
                    diagonal(cell, row) += scale * source(cell, row * n + row); });
    }
#define DNDS_SOURCE_APPLY_INSTANTIATE(Cells) \
    template void ApplyVolumeSourceDerivative(Cells, Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>, RHSOutputView, index, bool, bool, real);
    DNDS_SOURCE_APPLY_INSTANTIATE(CFV::StoredFiniteVolumeCellView)
    DNDS_SOURCE_APPLY_INSTANTIATE(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_SOURCE_APPLY_INSTANTIATE(CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_SOURCE_APPLY_INSTANTIATE
    void ApplyVolumeSourceDerivative(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows> source, RHSOutputView diagonal,
                                     index n, bool full, bool rowMajor, real scale)
    {
        OMP::ForRows(0, source.RowCount(), [&](index cell)
                     {
            for (index row=0;row<n;++row)
                if (full)
                    for(index col=0;col<n;++col)
                        diagonal(cell, Algebra::DenseBlockEntry(row,col,n,rowMajor)) += scale*source(cell,row*n+col);
                else
                    diagonal(cell,row) += scale*source(cell,row*n+row); });
    }
    void AddEquationRotationSource(CFV::FiniteVolumeHostView metric, const RigidFrame &frame,
                                   EquationBlockReadView flow, EquationBlockArrayView<real> output,
                                   std::optional<EquationBlockArrayView<real>> lowOutput, int firstMomentum, LocalRowSelection rows)
    {
        const auto motion = frame.KernelParameters();
        OMP::ForRows(0, rows.RowCount(), [&](index row)
                     {
            const index iCell = rows.RowAt(row);
            const auto source = motion.MomentumSource({flow(iCell, firstMomentum), flow(iCell, firstMomentum + 1), flow(iCell, firstMomentum + 2)});
            for (int d = 0; d < 3; ++d)
            {
                const real force = metric.GetCellVol(iCell) * source[d];
                output(iCell, firstMomentum + d) += force;
                if (lowOutput) (*lowOutput)(iCell, firstMomentum + d) += force;
            } });
    }
}
