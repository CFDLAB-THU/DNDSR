#pragma once
#include "Cauchy/Interface/InterfacePacketView.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/Boundary/BoundaryInputs.hpp"

namespace DNDS::Cauchy::CUDA
{
    /// One thread per unique receiver query. Combined AoS only; wrapper checks
    /// residency/shape once. Array and metadata ownership stay in the operator.
    void FillInterfacePacket(Runtime::ExecutionContext, InterfacePacketTableView);

    template <class T>
    using PacketScalar = Runtime::ArrayView<T, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    template <class T>
    using PacketTable = Runtime::ArrayView<T, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;

    void CheckVolumeRows(Runtime::ExecutionContext, AdmissibilityView, PacketScalar<const index>, PacketTable<const real>,
                         PacketTable<real>, PacketScalar<unsigned long long>);
    void SampleShield(Runtime::ExecutionContext, PacketScalar<real>, PacketScalar<const index> = {}, PacketTable<const real> = {});
    void ScatterShield(Runtime::ExecutionContext, PacketScalar<const InterfacePacketRow>, PacketScalar<const real>,
                       PacketScalar<real>, PacketScalar<real>);
    void CheckShield(Runtime::ExecutionContext, Runtime::ArrayView<const BoundaryFaceRange, Runtime::AccessBoundsChecks, Runtime::FixedRows<1, 1>>, PacketScalar<const real>,
                     PacketScalar<const real>, PacketScalar<int>);
    void ClearShield(Runtime::ExecutionContext, PacketScalar<real>);
}
