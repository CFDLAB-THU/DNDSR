#pragma once

#include "CartesianRadialReconstructionParameters.hpp"
#include "CartesianReconstructionBank.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"
#include "CFV/Math/SmallFilteredInverse.hpp"
#include "DNDS/Math/ComputeScalar.hpp"
#include "DNDS/Core/RowRanges.hpp"

namespace DNDS::CFV::Detail
{
    enum class CartesianRadialStorage
    {
        AsPrepared,
        PhysicalFP64
    };

    /// Physical radial operator assembled in bounded worker-local scratch.
    /// Only one face's coupling/injection is live; no incidence map or radius
    /// class is published. Public arrays are column-major with leading modes.
    template <int dim>
    struct CartesianRadialReconstructionRow
    {
        static constexpr int MaxModes = 9, MaxQuadrature = 4;
        std::array<real, MaxModes * MaxModes> matrix{}, inverse{}, coupling{};
        std::array<real, MaxModes> mean{};
        std::array<real, MaxModes * MaxQuadrature> injection{};
        Math::SmallInverseDiagnostics diagnostics;
        int modes = 0, nq = 0;
        index cell = UnInitIndex;
        const CartesianFiniteVolumeView<dim> *geometry = nullptr;
        const CartesianReconstructionBankView<dim> *bank = nullptr;
        const CartesianRadialReconstructionParameters *parameters = nullptr;
        Geom::GeometryRows<real, 4> boundaryWeights;
        bool raw = false;

        DNDS_DEVICE_CALLABLE real MomentCorrection(index material, int mode) const
        {
            const auto &powers = bank->basis.orders[mode];
            real result = 0;
            const real ratio = .5 * geometry->mesh.CellSide(material) / geometry->mesh.CellCenter(material)[1];
            for (int axis = 0; axis < dim; ++axis)
            {
                auto raised = powers;
                ++raised[axis];
                result -= ratio * geometry->mesh.root.axes[1][axis] * Math::CartesianTaylorBasisParameters::MonomialMean(raised);
            }
            return result;
        }
        DNDS_DEVICE_CALLABLE real Basis(index material, const Math::CartesianBasisRow<dim> &point, int derivative, int mode) const
        {
            const real value = point(derivative, mode);
            return derivative ? value : value + MomentCorrection(material, mode + 1);
        }
        DNDS_DEVICE_CALLABLE Geom::tPoint HalfBox(index material) const
        {
            const Geom::tPoint shift = geometry->GetCellBary(material) - geometry->GetCellCent(material);
            Geom::tPoint result = Geom::tPoint::Zero();
            for (int d = 0; d < dim; ++d)
            {
                result[d] = std::abs(shift[d]);
                for (int k = 0; k < dim; ++k)
                    result[d] += .5 * geometry->mesh.CellSide(material) * std::abs(geometry->mesh.root.axes[d][k]);
            }
            return result;
        }
        DNDS_DEVICE_CALLABLE static bool Narrow(real &value)
        {
            const float stored = float(value);
            if (!std::isfinite(stored))
                return false;
            value = stored;
            return true;
        }
        template <bool ConsumeMatrix = false>
        DNDS_DEVICE_CALLABLE bool PrepareCell(const CartesianFiniteVolumeView<dim> &metric,
                                              const CartesianReconstructionBankView<dim> &shared,
                                              const CartesianRadialReconstructionParameters &recipe, Geom::GeometryRows<real, 4> palette,
                                              index material, bool wantInverse, CartesianRadialStorage storage = CartesianRadialStorage::AsPrepared)
        {
            if constexpr (dim != 2)
                return false;
            geometry = &metric;
            bank = &shared;
            parameters = &recipe;
            raw = storage == CartesianRadialStorage::AsPrepared && recipe.raw;
            boundaryWeights = palette;
            cell = material;
            modes = bank->modes;
            nq = int(metric.faceRule.RowCount());
            if (!metric.axisymmetric || !metric.IsActive(cell) || modes < 1 || modes > MaxModes || nq < 1 || nq > MaxQuadrature)
                return false;
            // C++17 std::array::fill is host-only on the supported CUDA toolchain.
            for (auto &value : matrix)
                value = 0;
            for (auto &value : inverse)
                value = 0;
            const auto faces = metric.BorrowTopology().ActiveIncidences(cell);
            for (rowsize slot = 0; slot < faces.size(); ++slot)
                if (!PrepareFace(faces[slot], true))
                    return false;
            for (int entry = 0; entry < modes * modes; ++entry)
                if (!std::isfinite(matrix[entry]))
                    return false;
            if (!wantInverse)
                return true;
            // Sweep and defect consume only the inverse. The next PrepareFace
            // resets coupling, so both dense buffers can serve the Jacobi SVD.
            // Other callers can still request the original physical matrix.
            if constexpr (ConsumeMatrix)
            {
                if (!Math::SmallFilteredInverseWithWorkspace<MaxModes>(matrix.data(), modes, modes, inverse.data(),
                                                                       recipe.relativeCutoff, recipe.absoluteCutoff, diagnostics,
                                                                       matrix.data(), coupling.data()))
                    return false;
            }
            else if (!Math::SmallFilteredInverse<MaxModes>(matrix.data(), modes, modes, inverse.data(),
                                                           recipe.relativeCutoff, recipe.absoluteCutoff, diagnostics))
                return false;
            if (raw)
            {
                if (recipe.inverseTriangle)
                    for (int column = 0; column < modes; ++column)
                        for (int row = 0; row < column; ++row)
                            inverse[row + modes * column] = inverse[column + modes * row];
                if (recipe.inverseFP32)
                    for (int entry = 0; entry < modes * modes; ++entry)
                        if (!Narrow(inverse[entry]))
                            return false;
            }
            return true;
        }
        DNDS_DEVICE_CALLABLE bool PrepareFace(const Geom::TreeOverset::ActiveFaceIncidence &link, bool accumulateMatrix = false)
        {
            for (auto &value : coupling)
                value = 0;
            for (auto &value : mean)
                value = 0;
            for (auto &value : injection)
                value = 0;
            const auto &mesh = geometry->mesh;
            const index face = link.face, other = link.neighbor;
            const unsigned side = link.back ? 0 : 1;
            const bool boundary = other == UnInitIndex;
            const real ownHalf = .5 * mesh.CellSide(cell);
            const auto periodic = geometry->Periodic();
            const auto bary = geometry->GetCellBary(cell);
            const auto faceCenter = periodic.FacePoint(face, int(side), geometry->GetFaceCent(face));
            const auto difference = boundary ? Geom::tPoint(2 * (faceCenter - bary)) : Geom::tPoint(periodic.OtherPoint(face, int(side), geometry->GetCellBary(other)) - bary);
            Geom::tPoint normal = Geom::tPoint::Zero();
            const unsigned normalAxis = mesh.IntegrationFaceKey(face).axis;
            for (int d = 0; d < dim; ++d)
                normal[d] = mesh.root.axes[d][normalAxis];
            const real distance = boundary ? std::abs(difference.dot(normal)) : difference.norm();
            // Radius weighting needs only the key/point, not the full face
            // descriptor's normal-sign table used by general FV consumers.
            const real geometricMeasure = dim == 2 ? mesh.FaceSide(face) : mesh.FaceSide(face) * mesh.FaceSide(face);
            real area = geometricMeasure * faceCenter[1];
            if (area <= 0)
                area = geometricMeasure;
            std::array<real, 4> weights{};
            if (!Math::TryReconstructionOrderWeights(parameters->functional, dim, bank->degree, area, distance,
                                                     Geom::tPoint(mesh.FaceSide(face), 0, 0), weights))
                return false;
            if (boundary)
            {
                const index boundaryClass = index(bank->BoundaryClass(link.zone)) - 1;
                if (boundaryClass < 0 || boundaryClass >= boundaryWeights.RowCount() || boundaryWeights.Width() != 4)
                    return false;
                for (int order = 0; order <= bank->degree; ++order)
                    weights[order] *= parameters->bcWeight * boundaryWeights(boundaryClass, order);
            }
            real length = distance;
            if (parameters->functional.scaleType == ReconstructionFunctionalSettings::LengthScale::MeanAACBB)
            {
                const Geom::tPoint box = boundary ? HalfBox(cell) : Geom::tPoint(.5 * (HalfBox(cell) + HalfBox(other)));
                length = std::sqrt(box.head(dim).squaredNorm() / dim);
            }
            else if (parameters->functional.scaleType == ReconstructionFunctionalSettings::LengthScale::CellMax)
                length = .5 * (boundary ? geometry->GetCellMaxLenScale(cell) : std::fmax(geometry->GetCellMaxLenScale(cell), geometry->GetCellMaxLenScale(other)));
            // Contract derivatives in the receiver's normalized root frame.
            // h/2 cancels before taking powers, avoiding physical h^-6 pairs.
            const real normalizedLength = length * parameters->functional.scaleMultiplier / ownHalf;
            real diagonal[MaxModes + 1]{};
            for (int derivative = 0; derivative <= modes; ++derivative)
            {
                const auto &powers = bank->basis.orders[derivative];
                const int order = powers[0] + powers[1] + powers[2];
                real numerator = 1, denominator = 1;
                for (int n = 2; n <= order; ++n)
                    numerator *= n;
                for (int axis = 0; axis < dim; ++axis)
                    for (int n = 2; n <= powers[axis]; ++n)
                        denominator *= n;
                const real value = weights[order] * std::pow(normalizedLength, order);
                diagonal[derivative] = value * value * numerator / denominator;
                if (!std::isfinite(diagonal[derivative]))
                    return false;
            }
            // Scale donor derivatives into the receiver's normalized frame.
            // Parent slots also identify the two images of a self-periodic face.
            const auto offset = [&](unsigned parent)
            {
                const auto map = mesh.FaceInParent(face, parent);
                return (index(map.boxSide) * bank->Patches + map.subface) * nq;
            };
            const index own = offset(side), neighbor = boundary ? own : offset(1 - side);
            const real scale = boundary ? 1. : mesh.CellSide(cell) / mesh.CellSide(other);
            for (int q = 0; q < nq; ++q)
            {
                const Math::CartesianBasisRow<dim> point{bank->faceBasis[own + q].data(), modes, 1.};
                const Math::CartesianBasisRow<dim> donor{bank->faceBasis[neighbor + q].data(), modes, scale};
                const real quadrature = geometry->GetFaceWeight(geometry->FaceQuadratureBegin(face) + q);
                if (!std::isfinite(quadrature) || quadrature < 0)
                    return false;
                for (int row = 0; row < modes; ++row)
                {
                    const real value = diagonal[0] * quadrature * Basis(cell, point, 0, row);
                    if (boundary)
                        injection[row + modes * q] = value;
                    else
                        mean[row] += value;
                }
                for (int derivative = 0; derivative <= modes; ++derivative)
                {
                    real left[MaxModes]{}, right[MaxModes]{};
                    for (int mode = 0; mode < modes; ++mode)
                    {
                        left[mode] = Basis(cell, point, derivative, mode);
                        if (!boundary)
                            right[mode] = Basis(other, donor, derivative, mode);
                    }
                    const real weight = diagonal[derivative] * quadrature;
                    for (int column = 0; column < modes; ++column)
                        for (int row = 0; row < modes; ++row)
                        {
                            if (accumulateMatrix)
                                matrix[row + modes * column] += weight * left[row] * left[column];
                            if (!boundary)
                                coupling[row + modes * column] += weight * left[row] * right[column];
                        }
                }
            }
            if (other == cell)
            {
                if (accumulateMatrix)
                    for (int entry = 0; entry < modes * modes; ++entry)
                        matrix[entry] -= coupling[entry];
                for (auto &value : coupling)
                    value = 0;
                for (auto &value : mean)
                    value = 0;
            }
            for (int entry = 0; entry < modes * modes; ++entry)
            {
                if (!std::isfinite(coupling[entry]))
                    return false;
                if (!accumulateMatrix && raw && parameters->rawBFP32 && !Narrow(coupling[entry]))
                    return false;
            }
            for (int mode = 0; mode < modes; ++mode)
                if (!std::isfinite(mean[mode]))
                    return false;
            for (int entry = 0; entry < modes * nq; ++entry)
                if (!std::isfinite(injection[entry]))
                    return false;
            return true;
        }
        DNDS_DEVICE_CALLABLE bool ProjectFace(bool quantizedMaps)
        {
            if (raw)
                return true;
            real scratch[MaxModes]{};
            for (int column = 0; column < modes; ++column)
            {
                for (int row = 0; row < modes; ++row)
                {
                    scratch[row] = 0;
                    for (int inner = 0; inner < modes; ++inner)
                        scratch[row] += inverse[row + modes * inner] * coupling[inner + modes * column];
                }
                for (int row = 0; row < modes; ++row)
                    coupling[row + modes * column] = scratch[row];
            }
            const auto project = [&](real *values)
            {
                for (int row = 0; row < modes; ++row)
                {
                    scratch[row] = 0;
                    for (int inner = 0; inner < modes; ++inner)
                        scratch[row] += inverse[row + modes * inner] * values[inner];
                }
                for (int row = 0; row < modes; ++row)
                    values[row] = scratch[row];
            };
            project(mean.data());
            for (int q = 0; q < nq; ++q)
                project(injection.data() + modes * q);
            for (int entry = 0; entry < modes * modes; ++entry)
                if (!std::isfinite(coupling[entry]) || (quantizedMaps && !Narrow(coupling[entry])))
                    return false;
            for (int mode = 0; mode < modes; ++mode)
                if (!std::isfinite(mean[mode]) || (quantizedMaps && !Narrow(mean[mode])))
                    return false;
            for (int entry = 0; entry < modes * nq; ++entry)
                if (!std::isfinite(injection[entry]) || (quantizedMaps && !Narrow(injection[entry])))
                    return false;
            return true;
        }
    };

    template <bool Ordered, bool Limited, class Compute, bool FullAccumulation, class Plan>
    DNDS_DEVICE_CALLABLE bool CartesianRadialSweep(const Plan &plan, index cell, WorkerRowRanges worker)
    {
        constexpr int dim = std::decay_t<decltype(plan.geometry)>::Dimension;
        if (plan.radialParameters.RowCount() != 1)
            return false;
        const auto &recipe = plan.radialParameters(0, 0);
        CartesianRadialReconstructionRow<dim> row;
        if (!row.template PrepareCell<true>(plan.geometry, plan.bank, recipe, plan.radialBoundaryWeights, cell, true))
            return false;
        const auto topology = plan.geometry.BorrowTopology();
        const auto faces = topology.ActiveIncidences(cell);
        const real penalty = Limited ? plan.alpha(cell, 0) : 0;
        const real scale = plan.relaxation * (1 - penalty);
        constexpr int Chunk = 4;
        for (index firstComponent = 0; firstComponent < plan.components; firstComponent += Chunk)
        {
            Compute rhs[Chunk * CartesianRadialReconstructionRow<dim>::MaxModes]{};
            const index count = std::min(index(Chunk), plan.components - firstComponent);
            for (rowsize slot = 0; slot < faces.size(); ++slot)
            {
                const index face = faces[slot].face, neighbor = faces[slot].neighbor;
                if (neighbor == cell)
                    continue;
                if (!row.PrepareFace(faces[slot]) || !row.ProjectFace(plan.quantizedSweepMaps))
                    return false;
                index boundaryRow = -1;
                if (neighbor == UnInitIndex)
                {
                    index begin = 0, end = plan.boundaryFaces.RowCount();
                    while (begin < end)
                    {
                        const index middle = begin + (end - begin) / 2;
                        if (plan.boundaryFaces(middle, 0) < face)
                            begin = middle + 1;
                        else
                            end = middle;
                    }
                    if (begin == plan.boundaryFaces.RowCount() || plan.boundaryFaces(begin, 0) != face)
                        return false;
                    boundaryRow = begin;
                }
                bool completed = false;
                if constexpr (Ordered)
                    completed = neighbor != UnInitIndex && worker.Contains(neighbor) && plan.Position(neighbor) < plan.Position(cell);
                for (index local = 0; local < count; ++local)
                {
                    const index component = firstComponent + local;
                    for (int i = 0; i < row.modes; ++i)
                    {
                        auto &value = rhs[local * row.modes + i];
                        if (neighbor != UnInitIndex)
                        {
                            value += DNDS::Math::ScalarCast<Compute>(row.mean[i]) *
                                     (DNDS::Math::ScalarCast<Compute>(plan.mean(neighbor, component)) - DNDS::Math::ScalarCast<Compute>(plan.mean(cell, component)));
                            for (int j = 0; j < row.modes; ++j)
                                value += DNDS::Math::ScalarCast<Compute>(row.coupling[i + row.modes * j]) *
                                         DNDS::Math::ScalarCast<Compute>(completed ? plan.output(neighbor, component * row.modes + j) : plan.coefficients(neighbor, component * row.modes + j));
                        }
                        else
                            for (int q = 0; q < row.nq; ++q)
                                value += DNDS::Math::ScalarCast<Compute>(row.injection[i + row.modes * q]) *
                                         (DNDS::Math::ScalarCast<Compute>(plan.boundary(boundaryRow * row.nq + q, component)) - DNDS::Math::ScalarCast<Compute>(plan.mean(cell, component)));
                    }
                }
            }
            for (index local = 0; local < count; ++local)
                for (int i = 0; i < row.modes; ++i)
                {
                    const index column = (firstComponent + local) * row.modes + i;
                    Compute correction = rhs[local * row.modes + i];
                    if (recipe.raw)
                    {
                        correction = DNDS::Math::ScalarCast<Compute>(0);
                        for (int j = 0; j < row.modes; ++j)
                            correction += DNDS::Math::ScalarCast<Compute>(row.inverse[i + row.modes * j]) * rhs[local * row.modes + j];
                    }
                    real value;
                    if constexpr (FullAccumulation)
                    {
                        const auto r = DNDS::Math::ScalarCast<Compute>(plan.relaxation), p = DNDS::Math::ScalarCast<Compute>(penalty);
                        Compute result = r * (DNDS::Math::ScalarCast<Compute>(1) - p) * correction +
                                         (DNDS::Math::ScalarCast<Compute>(1) - r) * DNDS::Math::ScalarCast<Compute>(plan.coefficients(cell, column));
                        if constexpr (Limited)
                            if (penalty > 0)
                                result += r * p * DNDS::Math::ScalarCast<Compute>(plan.target(cell, column));
                        value = DNDS::Math::ScalarCast<real>(result);
                    }
                    else
                    {
                        value = scale * DNDS::Math::ScalarCast<real>(correction) + (1 - plan.relaxation) * plan.coefficients(cell, column);
                        if constexpr (Limited)
                            if (penalty > 0)
                                value += plan.relaxation * penalty * plan.target(cell, column);
                    }
                    if (!std::isfinite(value))
                        return false;
                    plan.output(cell, column) = value;
                }
        }
        return true;
    }
}
