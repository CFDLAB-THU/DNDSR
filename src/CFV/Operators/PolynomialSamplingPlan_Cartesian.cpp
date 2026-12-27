#include "CFV/Plans/PolynomialSamplingPlan.hpp"
#include "CFV/Detail/CartesianBasisRead.hpp"
#include "CFV/Detail/CartesianPolynomialSamplingKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV::Detail
{
    namespace
    {
        template <int dim>
        void Evaluate(CartesianPolynomialSamplingView<dim> plan, SamplingField mean, SamplingField coefficients,
                      SamplingOutput output, int derivative)
        {
            Runtime::ValidateViewDevices(Runtime::Device::Host(), plan, mean, coefficients, output);
            if (plan.basis.identityAxes)
                OMP::ForRows(0, plan.cells.RowCount(), [&](index query)
                             { plan.template Evaluate<true>(query, mean, coefficients, output, derivative); });
            else
                OMP::ForRows(0, plan.cells.RowCount(), [&](index query)
                             { plan.template Evaluate<false>(query, mean, coefficients, output, derivative); });
        }
    }
    void EvaluateCartesianPolynomialSamples(CartesianPolynomialSamplingView<2> plan, SamplingField mean, SamplingField coefficients,
                                            SamplingOutput output, int derivative)
    {
        Evaluate(plan, mean, coefficients, output, derivative);
    }
    void EvaluateCartesianPolynomialSamples(CartesianPolynomialSamplingView<3> plan, SamplingField mean, SamplingField coefficients,
                                            SamplingOutput output, int derivative)
    {
        Evaluate(plan, mean, coefficients, output, derivative);
    }
}

namespace DNDS::CFV
{
    namespace R = Runtime;

    void PolynomialSamplingPlan::EvaluateCartesian(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                   const FVField &mean, const FVField &coefficients,
                                                   R::Array<real> &output, int derivative) const
    {
        const auto &publication = std::get<CartesianPublication>(_backend);
        auto retained = std::make_shared<Detail::CartesianBasisRead>(publication->AcquireRead(stream.Context()));
        retained->VisitTyped([&](const auto &basis)
                             { R::SubmitArrays(engine, stream, [retained, basis, derivative](R::ExecutionContext context, auto cells, auto destinations, auto points, auto meanOwned, auto meanGhost, auto coefficientOwned, auto coefficientGhost, auto result)
                                               {
                    const auto plan = Detail::MakeCartesianPolynomialSamplingView(basis, cells, destinations, points);
                    const Detail::SamplingField means{meanOwned, meanGhost}, coefficients{coefficientOwned, coefficientGhost};
                    if (context.device == R::Device::Host())
                        Detail::EvaluateCartesianPolynomialSamples(plan, means, coefficients, result, derivative);
#ifdef DNDS_USE_CUDA
                    else
                        Detail::LaunchCartesianPolynomialSamples(context, plan, means, coefficients, result, derivative);
#endif
                    retained->Complete(R::Completion::Record(context)); }, R::ReadAs<R::FixedRows<1, 1>>(_cells), R::ReadAs<R::FixedRows<1, 1>>(_outputRows), R::ReadAs<R::FixedRows<3, 3>>(_points), R::ReadAs<R::UniformTableRows>(mean.Owned()), R::ReadAs<R::UniformTableRows>(_needsGhost ? mean.Ghost() : _empty), R::ReadAs<R::UniformTableRows>(coefficients.Owned()), R::ReadAs<R::UniformTableRows>(_needsGhost ? coefficients.Ghost() : _empty), R::WriteAs<R::UniformTableRows>(output)); });
    }
}
