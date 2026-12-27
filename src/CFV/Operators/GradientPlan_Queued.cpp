#include "CFV/Plans/GradientPlan.hpp"
#include "CFV/Detail/GradientKernels.hpp"
#include "CFV/Detail/CartesianGradient.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "Geom/Access/MeshAccess.hpp"
#include <limits>

namespace DNDS::CFV
{
    namespace R = Runtime;
    void GradientPlan::ValidateEvaluation(const FVField &mean, const R::Array<real> &boundaryValues,
                                          const FVField &gradient, ReconstructionRegion region) const
    {
        _data->metrics.Validate();
        _data->partition.Validate();
        DNDS_check_throw_info(region == ReconstructionRegion::All || region == ReconstructionRegion::Core || region == ReconstructionRegion::HaloDependent,
                              "unknown gradient work region");
        const index components = mean.Width(), dim = _data->metrics.Dimension();
        DNDS_check_throw_info(components > 0 && components <= std::numeric_limits<index>::max() / dim,
                              "gradient component count is invalid");
        _data->metrics.ValidateField(mean, components);
        _data->metrics.ValidateField(gradient, dim * components);
        DNDS_check_throw_info(boundaryValues.GetDevice() == Device() && boundaryValues.Layout().Kind() == R::RowLayoutKind::Table &&
                                  boundaryValues.RowCount() == NumBoundaryQuadrature() && boundaryValues.Layout().Width() == components,
                              "gradient boundary value shape or placement differs");
        for (const R::Array<real> &input : {std::cref(mean.Owned()), std::cref(mean.Ghost()), std::cref(boundaryValues)})
            DNDS_check_throw_info(gradient.Owned().Identity() != input.Identity() &&
                                      !Algebra::Detail::Overlaps(gradient.Owned().Storage(), input.Storage()),
                                  "gradient output overlaps its inputs");
        if (Device().space == R::MemorySpace::CUDA && !IsCartesian())
            for (const R::Array<real> &array : {std::cref(mean.Owned()), std::cref(mean.Ghost()), std::cref(gradient.Owned())})
                DNDS_check_throw_info(array.Layout().Kind() == R::RowLayoutKind::Table, "CUDA gradient requires combined AoS fields");
    }
    void GradientPlan::ValidateWorkspace(const GradientWorkspace &workspace, index components) const
    {
        DNDS_check_throw_info(workspace.plan == _data->identity &&
                                  workspace.components == components && workspace.empty.GetDevice() == Device() &&
                                  workspace.empty.RowCount() == 0 && workspace.empty.Layout().Kind() == R::RowLayoutKind::Table &&
                                  workspace.periodicVectorStarts.GetDevice() == Device() &&
                                  workspace.periodicVectorStarts.Identity() == workspace.vectorIdentity && workspace.periodicVectorStarts.Version() == workspace.vectorVersion &&
                                  workspace.periodicVectorStarts.ShapeVersion() == workspace.vectorShapeVersion &&
                                  workspace.periodicVectorStarts.Layout().Kind() == R::RowLayoutKind::Table && workspace.periodicVectorStarts.Layout().Width() == 1 &&
                                  workspace.periodicVectorStarts.Layout().Stride() == 1,
                              "gradient workspace metadata/placement changed");
    }
    void GradientPlan::Evaluate(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                const FVField &mean, const R::Array<real> &boundaryValues, FVField &gradient,
                                const GradientWorkspace &workspace, ReconstructionRegion region) const
    {
        ValidateEvaluation(mean, boundaryValues, gradient, region);
        ValidateWorkspace(workspace, mean.Width());
        DNDS_check_throw_info(stream.Context().device == Device(), "gradient stream placement differs");
#ifndef DNDS_USE_CUDA
        DNDS_check_throw_info(Device() == R::Device::Host(), "CUDA gradients are not built");
#endif
        // Retain the canonical incidence placement and source generation.
        if (IsCartesian())
        {
            Detail::SubmitCartesianGradient(_data->Cartesian(), _data->metrics, _data->regionRows.Get(region),
                                            engine, stream, mean, boundaryValues, gradient, {}, workspace, region);
            return;
        }
        // Neither topology nor periodic metadata is uploaded during submission.
        auto geometry = std::make_shared<FiniteVolumeTopologyRead>(_data->metrics.AcquireTopologyRead());
        const auto &selected = _data->regionRows.Get(region);
        const int dimension = _data->metrics.Dimension();
        R::SubmitArrays(engine, stream, [geometry, shape = selected.shape, dimension](R::ExecutionContext context, auto offsets, auto boundaryIds, auto weights, auto codes, auto parameters, auto rows, auto owned, auto ghost, auto boundary, auto starts, auto output)
                        {
                            const Detail::GradientKernelView plan{offsets, boundaryIds, weights, geometry->View(), {codes, parameters}, dimension};
                            const LocalRowSelection selection{shape, rows};
                            const Detail::GradientField values{owned, ghost};
                            if (context.device == R::Device::Host())
                                Detail::EvaluateGradient(plan, selection, {{starts.data, starts.RowCount()}}, values, boundary, output);
#ifdef DNDS_USE_CUDA
                            else
                                Detail::LaunchGradient(context, plan, selection, {starts.DynamicView()}, values, boundary, output);
#endif
                        },
                        R::ReadAs<R::FixedRows<1>>(_data->metrics.CellFaceOffsets()), R::ReadAs<R::FixedRows<1>>(_data->Unstructured().boundaryIds), R::ReadAs<R::FixedRows<3>>(_data->Unstructured().weights), R::ReadAs<R::FixedRows<1>>(_data->metrics.FacePeriodicCodes()), R::ReadAs<R::FixedRows<1>>(_data->metrics.PeriodicParameters()), R::ReadAs<R::FixedRows<1>>(selected.indices), R::ReadAs<R::UniformTableRows>(mean.Owned()), R::ReadAs<R::UniformTableRows>(region == ReconstructionRegion::Core ? workspace.empty : mean.Ghost()), R::ReadAs<R::UniformTableRows>(boundaryValues), R::ReadAs<R::FixedRows<1>>(workspace.periodicVectorStarts), R::WriteAs<R::UniformTableRows>(gradient.Owned()));
    }
    void GradientPlan::EvaluateBarth(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                     const FVField &mean, const R::Array<real> &boundaryValues,
                                     FVField &gradient, FVField &limited, const GradientWorkspace &workspace,
                                     ReconstructionRegion region) const
    {
        ValidateEvaluation(mean, boundaryValues, gradient, region);
        ValidateEvaluation(mean, boundaryValues, limited, region);
        ValidateWorkspace(workspace, mean.Width());
        DNDS_check_throw_info(stream.Context().device == Device() && (IsCartesian() || (mean.Width() >= 4 && mean.Width() <= 6)),
                              "fused gradient/Barth requires 4--6 components on the stream device");
        DNDS_check_throw_info(gradient.Owned().Identity() != limited.Owned().Identity() &&
                                  !Algebra::Detail::Overlaps(gradient.Owned().Storage(), limited.Owned().Storage()),
                              "raw and limited gradient outputs overlap");
#ifndef DNDS_USE_CUDA
        DNDS_check_throw_info(Device() == R::Device::Host(), "CUDA gradients are not built");
#endif
        if (IsCartesian())
        {
            Detail::SubmitCartesianGradient(_data->Cartesian(), _data->metrics, _data->regionRows.Get(region),
                                            engine, stream, mean, boundaryValues, gradient, std::ref(limited), workspace, region);
            return;
        }
        auto geometry = std::make_shared<FiniteVolumeTopologyRead>(_data->metrics.AcquireTopologyRead());
        const auto &selected = _data->regionRows.Get(region);
        const int dimension = _data->metrics.Dimension();
        R::SubmitArrays(engine, stream, [geometry, shape = selected.shape, dimension](R::ExecutionContext context, auto offsets, auto boundaryIds, auto weights, auto codes, auto parameters, auto rows, auto centers, auto faces, auto owned, auto ghost, auto boundary, auto starts, auto raw, auto output)
                        {
                            const Detail::GradientKernelView plan{offsets, boundaryIds, weights, geometry->View(), {codes, parameters}, dimension};
                            const Detail::GradientBarthGeometry metric{centers, faces};
                            const LocalRowSelection selection{shape, rows};
                            const Detail::GradientField values{owned, ghost};
                            if (context.device == R::Device::Host())
                                Detail::EvaluateGradientBarth(plan, metric, selection, {{starts.data, starts.RowCount()}}, values, boundary, raw, output);
#ifdef DNDS_USE_CUDA
                            else
                                Detail::LaunchGradientBarth(context, plan, metric, selection, {starts.DynamicView()}, values, boundary, raw, output);
#endif
                        },
                        R::ReadAs<R::FixedRows<1>>(_data->metrics.CellFaceOffsets()), R::ReadAs<R::FixedRows<1>>(_data->Unstructured().boundaryIds), R::ReadAs<R::FixedRows<3>>(_data->Unstructured().weights), R::ReadAs<R::FixedRows<1>>(_data->metrics.FacePeriodicCodes()), R::ReadAs<R::FixedRows<1>>(_data->metrics.PeriodicParameters()), R::ReadAs<R::FixedRows<1>>(selected.indices), R::ReadAs<R::FixedRows<3>>(_data->metrics.CellBarycenters()), R::ReadAs<R::FixedRows<3>>(_data->metrics.FaceCenters()), R::ReadAs<R::UniformTableRows>(mean.Owned()), R::ReadAs<R::UniformTableRows>(region == ReconstructionRegion::Core ? workspace.empty : mean.Ghost()), R::ReadAs<R::UniformTableRows>(boundaryValues), R::ReadAs<R::FixedRows<1>>(workspace.periodicVectorStarts), R::WriteAs<R::UniformTableRows>(gradient.Owned()), R::WriteAs<R::UniformTableRows>(limited.Owned()));
    }
}
