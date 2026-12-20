#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"
#include <optional>
#ifdef DNDS_USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    template <class Stencil>
    void RHSGeometryT<Stencil>::ValidateDevice(R::Device device) const
    {
        R::ValidateViewDevices(device, stencil);
        if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
            R::ValidateViewDevices(device, faceOffsets, cellCent, cellBary, quadrature);
        if (acm.RowCount())
            R::ValidateViewDevices(device, acm, acmBC);
        else
            conditions.ValidateDevice(device);
        if (hasBasis)
            basis.ValidateDevice(device);
        if (hasWall)
            R::ValidateViewDevices(device, wallMean, wallFaces);
    }
    template <class Geometry>
    struct RHSGeometryStorage
    {
        Geometry host;
        R::Array<Geometry> storage;
        std::optional<typename R::Array<Geometry>::ReadLease> read;
        RHSGeometryStorage(Geometry geometry, R::ExecutionContext context) : host(geometry)
        {
            host.ValidateDevice(context.device);
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && host.stencil.jacobianOffsets.RowCount() > 0 &&
                                      host.stencil.jacobianOffsets.RowCount() - 1 <= host.LocalCells(),
                                  "invalid CUDA RHS geometry publication");
            if constexpr (std::is_same_v<Geometry, RHSGeometry>)
                DNDS_check_throw_info(host.stencil.jacobianOffsets.RowCount() - 1 <= host.cellCent.RowCount() &&
                                          host.cellBary.RowCount() == host.cellCent.RowCount(),
                                      "invalid CUDA stored RHS cell geometry");
            R::Array<Geometry> staging(R::RowLayout::Dense(1, 1));
            {
                auto write = staging.Write();
                write.View()(0, 0) = host;
            }
            storage = staging.To(context.device, context);
            storage.SetName("Cauchy/RHSGeometryArguments", DNDS_ALLOCATION_SITE());
            read.emplace(storage.Read(context));
        }
    };
    struct RHSGeometryPublication::Data
    {
        std::variant<std::shared_ptr<RHSGeometryStorage<RHSGeometry>>,
                     std::shared_ptr<RHSGeometryStorage<CartesianRHSGeometry<2>>>,
                     std::shared_ptr<RHSGeometryStorage<CartesianRHSGeometry<3>>>>
            payload;
        int multiprocessors = 0;
        R::Device device;
        template <class Geometry>
        Data(Geometry geometry, R::ExecutionContext context) : device(context.device)
        {
#ifdef DNDS_USE_CUDA
            cudaDeviceProp properties;
            DNDS_check_throw_info(cudaGetDeviceProperties(&properties, context.device.ordinal) == cudaSuccess, "RHS placement device query failed");
            multiprocessors = properties.multiProcessorCount;
#endif
            payload = std::make_shared<RHSGeometryStorage<Geometry>>(geometry, context);
        }
        template <class Geometry>
        const auto &Get() const
        {
            return *std::get<std::shared_ptr<RHSGeometryStorage<Geometry>>>(payload);
        }
    };
    RHSGeometryPublication::RHSGeometryPublication(RHSGeometry geometry, R::ExecutionContext context)
        : _data(std::make_shared<Data>(geometry, context)) {}
    template <int dim>
    RHSGeometryPublication::RHSGeometryPublication(CartesianRHSGeometry<dim> geometry, R::ExecutionContext context)
        : _data(std::make_shared<Data>(geometry, context)) {}
    const RHSGeometry &RHSGeometryPublication::HostDescriptor() const { return _data->Get<RHSGeometry>().host; }
    R::ArrayView<const RHSGeometry, R::AccessBoundsChecks, R::FixedRows<1>> RHSGeometryPublication::View() const
    {
        return _data->Get<RHSGeometry>().read->template View<R::FixedRows<1>>();
    }
    template <int dim>
    const CartesianRHSGeometry<dim> &RHSGeometryPublication::CartesianHostDescriptor() const
    {
        return _data->Get<CartesianRHSGeometry<dim>>().host;
    }
    template <int dim>
    R::ArrayView<const CartesianRHSGeometry<dim>, R::AccessBoundsChecks, R::FixedRows<1>> RHSGeometryPublication::CartesianView() const
    {
        return _data->Get<CartesianRHSGeometry<dim>>().read->template View<R::FixedRows<1>>();
    }
    R::Device RHSGeometryPublication::Device() const { return _data->device; }
    int RHSGeometryPublication::MultiprocessorCount() const { return _data->multiprocessors; }
    int RHSGeometryPublication::CartesianDimension() const { return _data->payload.index() ? int(_data->payload.index()) + 1 : 0; }
    template struct RHSGeometryT<FiniteVolumeStencilView>;
    template struct RHSGeometryT<CartesianFiniteVolumeStencilView<2>>;
    template struct RHSGeometryT<CartesianFiniteVolumeStencilView<3>>;
    template RHSGeometryPublication::RHSGeometryPublication(CartesianRHSGeometry<2>, R::ExecutionContext);
    template RHSGeometryPublication::RHSGeometryPublication(CartesianRHSGeometry<3>, R::ExecutionContext);
    template const CartesianRHSGeometry<2> &RHSGeometryPublication::CartesianHostDescriptor<2>() const;
    template const CartesianRHSGeometry<3> &RHSGeometryPublication::CartesianHostDescriptor<3>() const;
    template R::ArrayView<const CartesianRHSGeometry<2>, R::AccessBoundsChecks, R::FixedRows<1>> RHSGeometryPublication::CartesianView<2>() const;
    template R::ArrayView<const CartesianRHSGeometry<3>, R::AccessBoundsChecks, R::FixedRows<1>> RHSGeometryPublication::CartesianView<3>() const;
    void RHSKernelParameters::Validate(int components) const
    {
        physics.Validate(components);
        DNDS_check_throw_info(thermal.flowFirst == 0 && thermal.components == components && thermal.independent == 0 &&
                                  thermal.speciesEnergies[0].empty() && thermal.speciesEnergies[1].empty(),
                              "invalid perfect-gas RHS policy");
    }
    void RHSKernelControls::Validate() const
    {
        DNDS_check_throw_info(std::isfinite(time) && components >= (mechanical ? 4 : 5) && components <= (mechanical ? 6 : 7) && (dimension == 2 || dimension == 3), "invalid CUDA RHS shape/profile");
        DNDS_check_throw_info(solver >= Riemann::Solver::Rusanov && solver <= Riemann::Solver::HLLE, "unknown CUDA Riemann solver");
        const auto rotation = fluxPolicy.settings.rotation;
        DNDS_check_throw_info(!rotation.Enabled() ||
                                  (!mechanical && rotation.mode <= Riemann::RotationMode::FaceNormal &&
                                   rotation.secondary >= Riemann::Solver::Rusanov && rotation.secondary <= Riemann::Solver::HLLE),
                              "invalid CUDA rotated Riemann dispatch");
        DNDS_check_throw_info(direct || firstOrder || (modes > 0 && modes <= 19), "RHS polynomial degree/shape is missing");
        DNDS_check_throw_info(!primitiveGradient || components == 5, "primitive viscous gradients require pure flow5");
        DNDS_check_throw_info(!produceLow || components == 5, "low-order flux blending applies to flow5 only");
        using P = DNDS::Math::ComputePrecision;
        DNDS_check_throw_info(blockSize == 64 || blockSize == 128 || blockSize == 256 || blockSize == 512, "invalid CUDA RHS block size");
        const bool fp64 = polynomialPrecision == P::FP64 && dissipationPrecision == P::FP64 && fluxPrecision == P::FP64;
        if (mechanical)
        {
            DNDS_check_throw_info(fp64 && !produceLow && !positivity && !primitiveGradient && !faceFallback &&
                                      (mapping == RHSFaceMapping::Thread || mapping == RHSFaceMapping::CTASegments) &&
                                      reduction == RHSFaceReduction::Serial && !doubleBuffer && !hoistFaceRows &&
                                      gridBlocks >= 0 && (mapping != RHSFaceMapping::CTASegments || blockSize >= 128),
                                  "unsupported CUDA ACM spatial kernel policy");
            return;
        }
        DNDS_check_throw_info(!hoistFaceRows || (fp64 && mapping == RHSFaceMapping::Thread), "face-row binding requires FP64 thread mapping");
        DNDS_check_throw_info(!doubleBuffer || (fp64 && mapping == RHSFaceMapping::CTASegments), "double buffering requires FP64 CTA segments");
        DNDS_check_throw_info(mapping == RHSFaceMapping::Thread || (fp64 && mapping == RHSFaceMapping::CTASegments),
                              "CUDA RHS requires thread or FP64 CTA segments");
        DNDS_check_throw_info(reduction >= RHSFaceReduction::Serial && reduction <= RHSFaceReduction::WarpTree && gridBlocks >= 0,
                              "invalid CUDA RHS mapping/reduction/grid selector");
        P selected = P::FP64;
        for (const auto precision : {polynomialPrecision, dissipationPrecision, fluxPrecision})
        {
            DNDS_check_throw_info(precision >= P::FP64 && precision <= P::FloatFloat, "unknown CUDA RHS arithmetic");
#ifndef DNDS_USE_CCCL_COMPUTE
            DNDS_check_throw_info(precision != P::FloatFloat, "float-float RHS requires the CCCL compute build option");
#endif
            if (precision != P::FP64)
            {
                DNDS_check_throw_info(selected == P::FP64 || selected == precision,
                                      "one face launch requires one common reduced arithmetic type");
                selected = precision;
            }
        }
        DNDS_check_throw_info(selected == P::FP64 || components == 5, "reduced RHS arithmetic is specialized for flow5");
        DNDS_check_throw_info(fluxPrecision == P::FP64 || (!primitiveGradient && dissipationPrecision == P::FP64),
                              "full reduced flux uses conservative gradients and includes its own dissipation");
        const auto roe = [](Riemann::Solver kind)
        { return kind >= Riemann::Solver::Roe && kind <= Riemann::Solver::Roe_M9; };
        DNDS_check_throw_info(dissipationPrecision == P::FP64 || (roe(solver) && (!rotation.Enabled() || roe(rotation.secondary))),
                              "reduced dissipation currently requires the Roe family");
    }
}
