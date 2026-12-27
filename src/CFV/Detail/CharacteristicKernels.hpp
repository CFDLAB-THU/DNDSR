#pragma once
#include "CFV/Detail/ReconstructionDeviceView.hpp"
#include "Geom/TreeOverset/ActiveCellFacesView.hpp"
#include <cmath>

namespace DNDS::CFV::Detail
{
    /// Same finite/inverse criterion for host and device publications. Neither
    /// coefficients nor solution values participate in this setup check.
    template <class Forward, class Inverse>
    DNDS_DEVICE_CALLABLE bool CharacteristicPairValid(Forward forward, Inverse inverse, index face, index count)
    {
        for (index entry = 0; entry < count * count; ++entry)
            if (!std::isfinite(forward(face, entry)) || !std::isfinite(inverse(face, entry)))
                return false;
        real errorLR = 0, errorRL = 0, normLR = 0, normRL = 0;
        for (index i = 0; i < count; ++i)
            for (index j = 0; j < count; ++j)
            {
                real lr = 0, rl = 0;
                for (index k = 0; k < count; ++k)
                {
                    lr += forward(face, i + count * k) * inverse(face, k + count * j);
                    rl += inverse(face, i + count * k) * forward(face, k + count * j);
                }
                normLR += lr * lr;
                normRL += rl * rl;
                lr -= i == j;
                rl -= i == j;
                errorLR += lr * lr;
                errorRL += rl * rl;
            }
        return std::isfinite(errorLR) && std::isfinite(errorRL) && std::isfinite(normLR) && std::isfinite(normRL) &&
               errorLR <= 1e-20 * std::fmin(normLR, real(count)) && errorRL <= 1e-20 * std::fmin(normRL, real(count));
    }

    /// Eligibility borrows the authoritative active incidences and finite zone
    /// palette. Shared interior faces can be checked twice, without a face mask.
    template <size_t Width>
    struct CartesianCharacteristicFacesView
    {
        Geom::IncidenceRows<Geom::TreeOverset::ActiveFaceIncidence> faces;
        // Gradient [zone, flags] and VR [zone, class, mirror] are the
        // two immutable palettes. Both store their native compact rows.
        static_assert(Width == 2 || Width == 3);
        Geom::GeometryRows<int32_t, Width> policies;
        static constexpr index mirrorColumn = Width - 1;
        static constexpr uint32_t mirrorMask = Width == 2 ? 2 : 1;
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, faces, policies);
        }
        DNDS_DEVICE_CALLABLE bool Uses(const Geom::TreeOverset::ActiveFaceIncidence &incidence) const
        {
            if (incidence.neighbor != UnInitIndex)
                return true;
            index first = 0, end = policies.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                if (policies(middle, 0) < incidence.zone)
                    first = middle + 1;
                else
                    end = middle;
            }
            return first < policies.RowCount() && policies(first, 0) == incidence.zone &&
                   (uint32_t(policies(first, mirrorColumn)) & mirrorMask);
        }
        DNDS_DEVICE_CALLABLE index FirstInvalidFace(DeviceCharacteristicView transform, index ownedCell) const
        {
            for (const auto &incidence : faces[ownedCell])
                if (Uses(incidence) && !CharacteristicPairValid(transform.forward, transform.inverse, incidence.face, transform.count))
                    return incidence.face;
            return UnInitIndex;
        }
    };

    /// Verify finite matrices and both inverse products on the execution stream.
    /// On failure set sticky status to nonzero. Consumers must read that status
    /// after this launch, with the same retained matrix read reservation.
    void LaunchValidateCharacteristics(Runtime::ExecutionContext, DeviceCharacteristicView, Runtime::ArrayView<int> status);
    template <size_t Width>
    void LaunchValidateCharacteristics(Runtime::ExecutionContext, DeviceCharacteristicView,
                                       CartesianCharacteristicFacesView<Width>, Runtime::ArrayView<int> status);
}
