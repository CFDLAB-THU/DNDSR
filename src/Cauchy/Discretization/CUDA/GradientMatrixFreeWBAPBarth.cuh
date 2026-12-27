// Included inside the gradient implementation's anonymous namespace.
// Rare failures use the unchanged serial compressor and stored endpoint retry.
template <int Components, class Stencil>
__device__ __noinline__ NumericalStatus SlowCompactGradientPP(GradientLimiterGeometryT<Stencil> geometry, GradientInput mean,
                                                              GradientOutput output, index cell, GradientPositivityParameters p, real &beta)
{
    return PositiveCell<Components>(geometry, mean, output, cell, p, beta);
}

template <bool Cartesian>
struct CompactSharedFaceData
{
    index face, neighbor;
    int side;
    bool rotates;
    real displacement[3], rotation[Cartesian ? 1 : 9], otherMean[7];
};
// Each row address is resolved once. Separate unrolled copies expose
// independent loads without repeating characteristic or limiter arithmetic.
template <int Components, bool Cartesian>
__device__ void StageCompactFace(const CompactSharedFaceData<Cartesian> &face, GradientMeans gradients, real *stage, int lane)
{
    if (face.neighbor == UnInitIndex)
        return;
    const real *raw = gradients.Row(face.neighbor);
#pragma unroll
    for (int k = lane; k < Components * 3; k += 8)
        stage[k] = raw[k];
}

// Eight threads per cell: one component/thread, three directions in registers.
// Independent subwarp masks permit different face counts in neighboring groups.
template <int Components, bool CheckInverse, class Stencil>
__global__ __launch_bounds__(128) void CompactGroupGradient(GradientLimiterGeometryT<Stencil> geometry,
                                                            GradientMeans means, GradientMeans gradients, GradientOutput accepted, LocalRowSelection selected,
                                                            GradientPositivityParameters p, ModalPositivitySummary partials, GradientCharacteristicInputs producer)
{
    constexpr int Group = 8, Threads = 128, Groups = Threads / Group;
    const int lane = threadIdx.x % Group, group = threadIdx.x / Group;
    const unsigned mask = (0xffffffffu >> (32 - Group)) << ((threadIdx.x & 31) / Group * Group);
    constexpr bool Cartesian = std::is_same_v<Stencil, CartesianFiniteVolumeStencilView<3>> ||
                               std::is_same_v<Stencil, CartesianFiniteVolumeStencilView<2>>;
    using FaceData = CompactSharedFaceData<Cartesian>;
    // Offset the four subwarps' shared rows by one bank pair.
    constexpr int Pad = Cartesian ? 1 : 0;
    __shared__ real scratch[Groups * (96 + Pad)];
    __shared__ FaceData faceData[Groups * 8];
    __shared__ real neighborGradients[Groups * (32 + Pad)], baseData[Groups * 8];
    __shared__ InlineCharacteristicScratch<Threads> diagnostics;
    extern __shared__ real preparedFaces[];
    constexpr int BasisStride = CompactGradientCharacteristics::Width + 1;
    real *prepared = preparedFaces + group * 8 * BasisStride;
    FaceData *sharedFaces = faceData + group * 8;
    real *neighborGradient = neighborGradients + group * (32 + Pad), *baseShared = baseData + group * 8;
    real *centerShared = scratch + group * (96 + Pad), *otherShared = centerShared + 32, *limitedShared = centerShared + 64;
    const auto &stencil = geometry.stencil(0, 0);
    PositivityReductionDetail::SummaryValue stats{{}, 0, 1};
    NumericalStatus characteristicStatus;
    int characteristicFallbacks = 0;
    for (index row = index(blockIdx.x) * Groups + group; row < selected.RowCount(); row += index(gridDim.x) * Groups)
    {
        const index cell = selected.RowAt(row);
        if (!stencil.IsActive(cell))
        {
            for (int j = lane; j < Components * 3; j += Group)
                accepted(cell, j) = 0;
            continue;
        }
        real center[3]{}, up[3], down[3];
        bool valid[3]{true, true, true};
#pragma unroll
        for (int d = 0; d < 3; ++d)
        {
            center[d] = lane < Components ? gradients(cell, lane * 3 + d) : 0.;
            up[d] = down[d] = producer.centerWeight;
            if (lane < Components)
                centerShared[lane * 3 + d] = center[d];
        }
        __syncwarp(mask);
        const auto faces = GradientFaces(stencil, cell);
        if (faces.size() > 8)
        {
            if (lane == 0)
                stats.status = PositivityReductionDetail::FirstFailure{}(
                    stats.status, NumericalStatus{NumericalError::InvalidInput}.At(cell));
            continue;
        }
        if (lane < Components)
            baseShared[lane] = means(cell, lane);
        for (int s = lane; s < int(faces.size()); s += Group)
        {
            auto &data = sharedFaces[s];
            LoadGradientIncidence(stencil, cell, faces, s, data);
            const bool mirror = data.neighbor == UnInitIndex && stencil.MirrorsBoundary(data.face);
            if (mirror)
                data.neighbor = cell;
            data.rotates = mirror || stencil.metric.periodic.Rotates(data.face);
            const auto rotation = mirror ? GradientBoundaryReflection(stencil, data.face) : data.rotates ? stencil.metric.periodic.OtherRotation(data.face, data.side)
                                                                                                         : Eigen::Matrix3d::Identity().eval();
            if constexpr (!Cartesian)
                for (int d = 0; d < 3; ++d)
                    for (int k = 0; k < 3; ++k)
                        data.rotation[d * 3 + k] = rotation(d, k);
            const auto displacement = stencil.GradientDisplacement(cell, data.face, data.side);
            for (int d = 0; d < 3; ++d)
                data.displacement[d] = displacement[d];
            for (int j = 0; j < Components; ++j)
            {
                real value = data.neighbor == UnInitIndex ? means(cell, j) : means(data.neighbor, j);
                if (data.neighbor != UnInitIndex && data.rotates && j >= 1 && j <= 3)
                {
                    value = 0;
                    for (int k = 0; k < 3; ++k)
                        value += rotation(j - 1, k) * means(data.neighbor, k + 1);
                }
                data.otherMean[j] = value;
            }
            if (data.neighbor != UnInitIndex)
            {
                // Reconstruct both canonical parents from this slot before
                // reflecting a wall. The mirror's synthetic neighbor is local.
                const auto parents = [&]()
                {
                    if constexpr (Cartesian)
                    {
                        const index other = mirror ? UnInitIndex : data.neighbor;
                        return data.side ? std::array<index, 2>{other, cell} : std::array<index, 2>{cell, other};
                    }
                    else
                        return stencil.topology.FaceCells(data.face);
                }();
                const auto result = PrepareCompactGradientFace(stencil, means, 0, data.face, producer.gas, CheckInverse, parents);
                if (!result && characteristicStatus)
                    characteristicStatus = result.status.At(cell, data.face);
                const index owner = parents[0] == UnInitIndex ? parents[1] : parents[0];
                if (result && result.value.value[14] == 0 && (owner == cell || owner >= geometry.ownedCells))
                    ++characteristicFallbacks;
                for (int k = 0; k < CompactGradientCharacteristics::Width; ++k)
                    prepared[s * BasisStride + k] = result.value.value[k];
            }
        }
        __syncwarp(mask);
        if (faces.size())
            StageCompactFace<Components>(sharedFaces[0], gradients, neighborGradient, lane);
        __syncwarp(mask);
        for (rowsize s = 0; s < rowsize(faces.size()); ++s)
        {
            const auto &data = sharedFaces[s];
            const index neighbor = data.neighbor;
            const real *input = neighborGradient;
            if (neighbor != UnInitIndex)
            {
                real other[3]{};
#pragma unroll
                for (int d = 0; d < 3; ++d)
                    if (lane < Components)
                    {
                        other[d] = input[lane * 3 + d];
                        otherShared[lane * 3 + d] = other[d];
                    }
                __syncwarp(mask);
                if (data.rotates)
                {
                    // Cartesian periodicity is translational even with a rotated
                    // root. Only mirrored walls need this matrix, so reconstruct
                    // it here instead of staging nine doubles for every face.
                    Eigen::Matrix3d reflection;
                    if constexpr (Cartesian)
                        reflection = GradientBoundaryReflection(stencil, data.face);
                    const auto entry = [&](int row, int col)
                    {
                        if constexpr (Cartesian)
                            return reflection(row, col);
                        else
                            return data.rotation[row * 3 + col];
                    };

#pragma unroll
                    for (int d = 0; d < 3; ++d)
                    {
                        real value = 0;
                        if (lane >= 1 && lane <= 3)
                            for (int v = 0; v < 3; ++v)
                                for (int k = 0; k < 3; ++k)
                                    value += entry(lane - 1, v) * otherShared[(v + 1) * 3 + k] * entry(d, k);
                        else if (lane < Components)
                            for (int k = 0; k < 3; ++k)
                                value += entry(d, k) * otherShared[lane * 3 + k];
                        other[d] = value;
                    }
                    __syncwarp(mask);
#pragma unroll
                    for (int d = 0; d < 3; ++d)
                        if (lane < Components)
                            otherShared[lane * 3 + d] = other[d];
                    __syncwarp(mask);
                }
                if (lane < 3)
                {
                    CompactGradientCharacteristics characteristic;
                    for (int j = 0; j < CompactGradientCharacteristics::Width; ++j)
                        characteristic.value[j] = prepared[s * BasisStride + j];
                    real left[5], right[5], a[5], b[5], result[5];
#pragma unroll
                    for (int k = 0; k < 5; ++k)
                    {
                        left[k] = centerShared[k * 3 + lane];
                        right[k] = otherShared[k * 3 + lane];
                    }
                    characteristic.Forward(left, a);
                    characteristic.Forward(right, b);
#pragma unroll
                    for (int k = 0; k < 5; ++k)
                        a[k] = CFV::Math::WBAPBiway(a[k], b[k]);
                    characteristic.Inverse(a, result);
#pragma unroll
                    for (int k = 0; k < 5; ++k)
                        limitedShared[k * 3 + lane] = result[k];
#pragma unroll
                    for (int k = 5; k < Components; ++k)
                        limitedShared[k * 3 + lane] = CFV::Math::WBAPBiway(centerShared[k * 3 + lane], otherShared[k * 3 + lane]);
                }
                __syncwarp(mask);
                real limited[3]{};
#pragma unroll
                for (int d = 0; d < 3; ++d)
                    if (lane < Components)
                        limited[d] = limitedShared[lane * 3 + d];
#pragma unroll
                for (int d = 0; d < 3; ++d)
                    if (limited[d] == 0)
                        valid[d] = false;
                    else
                    {
                        const real ratio = CFV::Math::WBAPClampedRatio(center[d], limited[d], std::pow(verySmallReal, .25));
                        const real square = ratio * ratio;
                        up[d] += square * ratio;
                        down[d] += square * square;
                    }
            }
            __syncwarp(mask);
            if (s + 1 < faces.size())
                StageCompactFace<Components>(sharedFaces[s + 1], gradients, neighborGradient, lane);
            __syncwarp(mask);
        }
        real slope[3];
#pragma unroll
        for (int d = 0; d < 3; ++d)
            slope[d] = valid[d] ? center[d] * up[d] / down[d] : 0.;
        const int component = lane < Components ? lane : 0;
        const real mean = baseShared[component];
        real lo = mean, hi = mean, positive = 0, negative = 0;
        for (rowsize s = 0; s < rowsize(faces.size()); ++s)
        {
            const auto &data = sharedFaces[s];
            if (data.neighbor != UnInitIndex)
            {
                const real other = data.otherMean[component];
                lo = std::min(lo, other);
                hi = std::max(hi, other);
            }
            const auto *displacement = data.displacement;
            real delta = 0;
#pragma unroll
            for (int d = 0; d < 3; ++d)
                delta += slope[d] * displacement[d];
            positive = std::max(positive, delta);
            negative = std::min(negative, delta);
        }
        real alpha = std::min(real(1), (hi - mean) / (positive + verySmallReal));
        alpha = std::min(alpha, (mean - lo) / (-negative + verySmallReal));
        alpha = std::max(real(0), std::min(real(1), alpha));
        if (lane < Components)
        {
#pragma unroll
            for (int d = 0; d < 3; ++d)
                accepted(cell, lane * 3 + d) = alpha * slope[d];
        }
        __syncwarp(mask);
        std::array<real, Components> base{};
        for (int j = 0; j < Components; ++j)
            base[j] = baseShared[j];
        bool good = lane != 0 || p.bounds.Admissible(base);
        for (index q = lane; q < faces.size(); q += Group)
        {
            const auto *displacement = sharedFaces[q].displacement;
            auto values = base;
            for (int j = 0; j < Components; ++j)
                for (int d = 0; d < 3; ++d)
                    values[j] += accepted(cell, j * 3 + d) * displacement[d];
            good = good && p.bounds.RawThermallyAdmissible(values) && p.bounds.ClippedReferenceAdmissible(values) &&
                   p.rans.Compute(MeanValues<Components>{base}, MeanValues<Components>{values}, 5, 0, 1) == 1.;
        }
        if (!__all_sync(mask, good) && lane == 0)
        {
            real beta = 1.;
            const auto status = SlowCompactGradientPP<Components>(geometry, means.owned, accepted, cell, p, beta);
            stats.status = PositivityReductionDetail::FirstFailure{}(stats.status, status);
            if (status && beta < 1.)
            {
                ++stats.count;
                stats.minimum = std::min(stats.minimum, beta);
            }
        }
        __syncwarp(mask);
    }
    PositivityReductionDetail::PublishPositivitySummary<Threads>(stats, partials);
    PublishInlineCharacteristics<Threads>(characteristicStatus, characteristicFallbacks, producer, diagnostics);
}
