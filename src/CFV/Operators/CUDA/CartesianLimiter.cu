#include "CFV/Detail/CartesianLimiterKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        template <int dim>
        struct LimiterArguments
        {
            using Mesh = Geom::Cartesian::CartesianMeshKernelView<dim>;
            decltype(Mesh::cellKeys) cells;
            decltype(Mesh::faceKeys) faces;
            decltype(Mesh::cellFaces) cellFaces;
            decltype(Mesh::faceCells) faceCells;
            decltype(Mesh::parentMaps) parents;
            decltype(Mesh::root) root;
            unsigned height;
            index owned, local;
            const void *identity;
            const void *activityIdentity;
            CartesianActiveFaceArguments activeFaces;
            R::ArrayView<const uint32_t> lookup;
            decltype(CartesianReconstructionBankView<dim>::boundaryZones) boundaryZones;
            R::ArrayView<const real> secondary;
            R::ArrayView<const index> selected;
            R::PairReadView<real> input;
            R::ArrayView<real> output, scratch;
            DeviceCharacteristicView transform;
            DevicePeriodicBlocks vectors;
            R::ArrayView<const real> indicator;
            index count, components, begin, orderModes;
            int modes;
            real threshold, centerWeight, epsilon;
            bool all;
            explicit LimiterArguments(const CartesianLimiterView<dim> &v)
                : cells(v.mesh.cellKeys), faces(v.mesh.faceKeys), cellFaces(v.mesh.cellFaces), faceCells(v.mesh.faceCells),
                  parents(v.mesh.parentMaps), root(v.mesh.root), height(v.mesh.height), owned(v.mesh.ownedCells), local(v.mesh.localCells),
                  identity(v.mesh.publicationIdentity), activityIdentity(v.bank.activityIdentity), activeFaces(v.activeFaces), lookup(v.bank.lookup), boundaryZones(v.bank.boundaryZones), secondary(v.bank.secondary), selected(v.selected),
                  input(v.input), output(v.output), scratch(v.scratch), transform(v.transform), vectors(v.vectors),
                  indicator(v.indicator), count(v.count), components(v.components), begin(v.begin),
                  orderModes(v.orderModes), modes(v.bank.modes), threshold(v.threshold), centerWeight(v.centerWeight),
                  epsilon(v.epsilon), all(v.all) {}
            DNDS_DEVICE_CALLABLE CartesianLimiterView<dim> Expand() const
            {
                CartesianLimiterView<dim> v;
                v.mesh.cellKeys = cells;
                v.mesh.faceKeys = faces;
                v.mesh.cellFaces = cellFaces;
                v.mesh.faceCells = faceCells;
                v.mesh.parentMaps = parents;
                v.mesh.root = root;
                v.mesh.height = height;
                v.mesh.ownedCells = owned;
                v.mesh.localCells = local;
                v.mesh.publicationIdentity = identity;
                v.activeFaces = activeFaces.Expand();
                v.bank.lookup = lookup;
                v.bank.boundaryZones = boundaryZones;
                v.bank.secondary = secondary;
                v.bank.height = height;
                v.bank.modes = modes;
                v.bank.hasSecondary = true;
                v.bank.publicationIdentity = identity;
                v.bank.activityIdentity = activityIdentity;
                v.selected = selected;
                v.input = input;
                v.output = output;
                v.scratch = scratch;
                v.transform = transform;
                v.vectors = vectors;
                v.indicator = indicator;
                v.count = count;
                v.components = components;
                v.begin = begin;
                v.orderModes = orderModes;
                v.threshold = threshold;
                v.centerWeight = centerWeight;
                v.epsilon = epsilon;
                v.all = all;
                return v;
            }
        };
        __global__ void ValidateActivation(Geom::GeometryRows<uint8_t, 1> active, R::ArrayView<const real> indicator, R::ArrayView<int> status)
        {
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < indicator.RowCount(); row += index(gridDim.x) * blockDim.x)
                if (active(row, 0) && !isfinite(indicator(row, 0)))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim>
        __global__ void Limit(LimiterArguments<dim> arguments, R::ArrayView<int> status)
        {
            const auto view = arguments.Expand();
            for (index row = blockIdx.x; row < view.count; row += gridDim.x)
                if (!view.Limit(row, blockIdx.x, {index(threadIdx.x), index(blockDim.x)}))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim>
        void Launch(R::ExecutionContext context, CartesianLimiterView<dim> view, R::ArrayView<int> status, index workers)
        {
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && workers > 0 && workers <= 1024,
                                  "invalid Cartesian limiter CUDA execution configuration");
            view.mesh.ValidateDevice(context.device);
            view.activeFaces.ValidateDevice(context.device);
            view.bank.ValidateDevice(context.device);
            R::ValidateViewDevices(context.device, view.selected, view.input, view.output, view.scratch,
                                   view.transform, view.vectors, view.indicator, status);
            R::CheckKernelArgumentBudget<LimiterArguments<dim>, decltype(status)>();
            const auto stream = R::CUDAStream(context);
            if (view.indicator.RowCount())
                ValidateActivation<<<unsigned(std::min<index>(256, (view.indicator.RowCount() + 127) / 128)), 128, 0, stream>>>(view.activeFaces.active, view.indicator, status);
            if (view.count)
                Limit<<<unsigned(workers), 128, 0, stream>>>(LimiterArguments<dim>(view), status);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian WBAP launch failed");
        }
    }
    void LaunchCartesianLimiter(R::ExecutionContext context, CartesianLimiterView<2> view, R::ArrayView<int> status, index workers)
    {
        Launch(context, view, status, workers);
    }
    void LaunchCartesianLimiter(R::ExecutionContext context, CartesianLimiterView<3> view, R::ArrayView<int> status, index workers)
    {
        Launch(context, view, status, workers);
    }
}
