#include "CFV/Plans/PolynomialSamplingPlan.hpp"
#include "CFV/Detail/PolynomialSamplingKernels.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/Algebra/OperandChecks.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"

namespace DNDS::CFV
{
    namespace R = Runtime;
    void PolynomialSamplingPlan::ValidateOutput(const FVField &mean, const FVField &coefficients, const R::Array<real> &output, int derivative) const
    {
        ValidateField(mean, mean.Width());
        ValidateField(coefficients, mean.Width() * _modes);
        DNDS_check_throw_info(derivative >= 0 && derivative <= _maximumDerivative && output.GetDevice() == Device() &&
                                  !output.Layout().IsVariable() && output.RowCount() == Size() && output.Layout().Width() == index(mean.Width()),
                              "polynomial sample output shape/placement or derivative mismatch");
        Algebra::Detail::RequirePairwiseDisjoint<R::Array<real>, R::Array<real>>(
            {std::cref(output)},
            {std::cref(mean.Owned()), std::cref(mean.Ghost()), std::cref(coefficients.Owned()), std::cref(coefficients.Ghost())},
            "polynomial sample output overlaps an input");
        if (IsCartesian())
            Algebra::Detail::RequirePairwiseDisjoint<R::Array<real>, R::Array<real>>({std::cref(output)}, {std::cref(_points)}, "polynomial sample output overlaps immutable query points");
        if (Device().space == R::MemorySpace::CUDA)
        {
            for (const R::Array<real> &array : {std::cref(mean.Owned()), std::cref(mean.Ghost()), std::cref(coefficients.Owned()), std::cref(coefficients.Ghost()), std::cref(output)})
                DNDS_check_throw_info(IsCartesian() ? !array.Layout().IsVariable() : array.Layout().Kind() == R::RowLayoutKind::Table,
                                      "Cartesian CUDA sampling requires uniform rows; unstructured CUDA sampling requires AoS tables");
        }
    }
    void PolynomialSamplingPlan::Evaluate(const FVField &mean, const FVField &coefficients, R::Array<real> &output, int derivative) const
    {
        ValidateOutput(mean, coefficients, output, derivative);
        if (IsCartesian() && Device() == R::Device::Host())
        {
            R::EagerEngine engine;
            const auto stream = engine.CreateCPUStream();
            Evaluate(engine, stream, mean, coefficients, output, derivative);
            engine.Close();
            return;
        }
        if (Device() != R::Device::Host())
        {
#ifndef DNDS_USE_CUDA
            DNDS_check_throw_info(false, "CUDA polynomial sampling is not built");
#else
            R::EagerEngine engine;
            const auto stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(Device().ordinal));
            Evaluate(engine, stream, mean, coefficients, output, derivative);
            engine.Close(); // Explicitly synchronous convenience; queued overload does not join.
#endif
            return;
        }
        const auto geometryGuard = Unstructured().mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
        Validate();
        const auto meanRead = mean.Owned().Read(), coefficientRead = coefficients.Owned().Read();
        const auto meanGhost = (_needsGhost ? mean.Ghost() : _empty).Read();
        const auto coefficientGhost = (_needsGhost ? coefficients.Ghost() : _empty).Read();
        const auto cells = _cells.Read(), basisRows = _basisRows.Read(), outputRows = _outputRows.Read();
        const auto points = _points.Read(), basis = Unstructured().basis.Read(), moments = Unstructured().moments.Read();
        const auto cellCent = Unstructured().cellCent.Read(), cellScale = Unstructured().cellScale.Read();
        auto writer = output.Write();
        Detail::PolynomialSamplingView plan{cells.View<R::FixedRows<1>>(), basisRows.View<R::FixedRows<1>>(), outputRows.View<R::FixedRows<1>>(), points.View<R::FixedRows<3>>(),
                                            basis.View<R::TableRows>(), moments.View<R::TableRows>(),
                                            cellCent.View<R::FixedRows<3>>(), cellScale.View<R::FixedRows<1>>(),
                                            Math::TaylorBasis(_dimension, _degree).KernelParameters(), _cachedDerivatives};
        Detail::EvaluatePolynomialSamples(plan,
                                          {meanRead.View<R::UniformTableRows>(), meanGhost.View<R::UniformTableRows>()},
                                          {coefficientRead.View<R::UniformTableRows>(), coefficientGhost.View<R::UniformTableRows>()},
                                          writer.View<R::UniformTableRows>(), derivative);
    }
    void PolynomialSamplingPlan::Evaluate(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                          const FVField &mean, const FVField &coefficients, R::Array<real> &output, int derivative) const
    {
        ValidateOutput(mean, coefficients, output, derivative);
        DNDS_check_throw_info(stream.Context().device == Device(), "sampling stream and plan placement differ");
#ifndef DNDS_USE_CUDA
        DNDS_check_throw_info(Device() == R::Device::Host(), "CUDA polynomial sampling is not built");
#endif
        if (IsCartesian())
        {
            EvaluateCartesian(engine, stream, mean, coefficients, output, derivative);
            return;
        }
        auto geometryGuard = std::make_shared<Geom::MeshReadAccess>(Unstructured().mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux()));
        Validate();
        // SubmitArrays' retirement record retains the captured geometry guard,
        // while declared operands retain all sampling payloads. Repeated value
        // refreshes therefore need no engine-wide retained-owner accumulation.
        const auto polynomial = Math::TaylorBasis(_dimension, _degree).KernelParameters();
        R::SubmitArrays(engine, stream, [geometryGuard, polynomial, derivative, cachedDerivatives = _cachedDerivatives](R::ExecutionContext context, auto cells, auto basisRows, auto outputRows, auto points, auto basis, auto moments, auto cellCent, auto cellScale, auto meanOwned, auto meanGhost, auto coefficientOwned, auto coefficientGhost, auto result)
                        {
                            Detail::PolynomialSamplingView plan{cells, basisRows, outputRows, points, basis, moments, cellCent, cellScale, polynomial, cachedDerivatives};
                            const Detail::SamplingField mean{meanOwned, meanGhost}, coefficients{coefficientOwned, coefficientGhost};
                            if (context.device == R::Device::Host())
                                Detail::EvaluatePolynomialSamples(plan, mean, coefficients, result, derivative);
#ifdef DNDS_USE_CUDA
                            else
                                Detail::LaunchPolynomialSamples(context, plan, mean, coefficients, result, derivative);
#endif
                        },
                        R::ReadAs<R::FixedRows<1>>(_cells), R::ReadAs<R::FixedRows<1>>(_basisRows), R::ReadAs<R::FixedRows<1>>(_outputRows), R::ReadAs<R::FixedRows<3>>(_points), R::ReadAs<R::TableRows>(Unstructured().basis), R::ReadAs<R::TableRows>(Unstructured().moments), R::ReadAs<R::FixedRows<3>>(Unstructured().cellCent), R::ReadAs<R::FixedRows<1>>(Unstructured().cellScale), R::ReadAs<R::UniformTableRows>(mean.Owned()), R::ReadAs<R::UniformTableRows>(_needsGhost ? mean.Ghost() : _empty), R::ReadAs<R::UniformTableRows>(coefficients.Owned()), R::ReadAs<R::UniformTableRows>(_needsGhost ? coefficients.Ghost() : _empty), R::WriteAs<R::UniformTableRows>(output));
    }
    void PolynomialSamplingPlan::EvaluateDeviceValueGradient(const FVField &mean, const FVField &coefficients, const PolynomialSampleOutputs &outputs) const
    {
        const auto arrays = outputs.InDerivativeOrder();
        bool any = false;
        for (int i = 0; i < 4; ++i)
            if (arrays[i])
            {
                any = true;
                DNDS_check_throw_info(i == 0 || i <= _dimension, "polynomial gradient direction is outside geometry dimension");
                ValidateOutput(mean, coefficients, *arrays[i], i);
            }
        Algebra::Detail::RequirePairwiseDisjoint<R::Array<real>>(
            {arrays[0], arrays[1], arrays[2], arrays[3]},
            {},
            "polynomial sample outputs overlap");
        DNDS_check_throw_info(any, "polynomial sampling needs at least one output");
        R::EagerEngine engine;
        R::ExecutionStream stream;
        if (Device() == R::Device::Host())
            stream = engine.CreateCPUStream();
        else
        {
#ifndef DNDS_USE_CUDA
            DNDS_check_throw_info(false, "CUDA polynomial sampling is not built");
#else
            stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(Device().ordinal));
#endif
        }
        for (int i = 0; i < 4; ++i)
            if (arrays[i])
                Evaluate(engine, stream, mean, coefficients, *arrays[i], i);
        engine.Close();
    }
}
