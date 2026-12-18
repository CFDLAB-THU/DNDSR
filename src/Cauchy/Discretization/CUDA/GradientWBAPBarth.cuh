// Included inside the gradient implementation's anonymous namespace.
// Rare failures use the unchanged serial compressor and stored endpoint retry.
template <class Stencil>
__device__ __noinline__ NumericalStatus SlowFusedGradientPP(GradientLimiterGeometryT<Stencil> geometry, GradientInput mean,
                                                            GradientOutput output, index cell, GradientPositivityParameters p, real &beta)
{
    return PositiveCell<6>(geometry, mean, output, cell, p, beta);
}

struct SharedFaceData
{
    index face, neighbor;
    int side;
    bool rotates;
    real displacement[3], rotation[9], otherMean[6];
};
// Eight threads per cell: one component/thread, three directions in registers.
// Independent subwarp masks permit different face counts in neighboring groups.
template <int Group, int Threads, class Stencil>
__global__ __launch_bounds__(Threads) void ComponentGroupGradient(GradientLimiterGeometryT<Stencil> geometry,
                                                                  GradientMeans means, GradientMeans gradients, GradientOutput accepted, LocalRowSelection selected,
                                                                  GradientPositivityParameters p, ModalPositivitySummary partials, GradientCharacteristicInputs producer)
{
    constexpr int Groups = Threads / Group;
    const int lane = threadIdx.x % Group, group = threadIdx.x / Group;
    const unsigned mask = ((1u << Group) - 1u) << ((threadIdx.x & 31) / Group * Group);
    __shared__ real scratch[Groups * 96];
    __shared__ SharedFaceData faceData[Groups * 8];
    __shared__ real matrixData[Groups * 64], baseData[Groups * 8];
    SharedFaceData *sharedFaces = faceData + group * 8;
    real *matrix = matrixData + group * 64, *baseShared = baseData + group * 8;
    real *centerShared = scratch + group * 96, *otherShared = centerShared + 32, *limitedShared = centerShared + 64;
    const auto &stencil = geometry.stencil(0, 0);
    PositivityReductionDetail::SummaryValue stats{{}, 0, 1};
    for (index row = index(blockIdx.x) * Groups + group; row < selected.RowCount(); row += index(gridDim.x) * Groups)
    {
        const index cell = selected.RowAt(row);
        if (!stencil.IsActive(cell))
        {
            for (int j = lane; j < 6 * 3; j += Group)
                accepted(cell, j) = 0;
            continue;
        }
        real center[3]{}, up[3], down[3];
        bool valid[3]{true, true, true};
#pragma unroll
        for (int d = 0; d < 3; ++d)
        {
            center[d] = lane < 6 ? gradients(cell, lane * 3 + d) : 0.;
            up[d] = down[d] = producer.centerWeight;
            if (lane < 6)
                centerShared[lane * 3 + d] = center[d];
        }
        __syncwarp(mask);
        const auto faces = stencil.topology.CellFaces(cell);
        if (faces.size() > 8)
        {
            if (lane == 0)
                stats.status = PositivityReductionDetail::FirstFailure{}(
                    stats.status, NumericalStatus{NumericalError::InvalidInput}.At(cell));
            continue;
        }
        if (lane < 6)
            baseShared[lane] = means(cell, lane);
        for (int s = lane; s < int(faces.size()); s += Group)
        {
            auto &data = sharedFaces[s];
            data.face = faces[s];
            data.neighbor = stencil.topology.CellFaceOther(cell, data.face, s);
            data.side = stencil.topology.CellIsFaceBack(cell, data.face, s) ? 0 : 1;
            const bool mirror = data.neighbor == UnInitIndex && stencil.MirrorsBoundary(data.face);
            if (mirror)
                data.neighbor = cell;
            data.rotates = mirror || stencil.metric.periodic.Rotates(data.face);
            const auto rotation = mirror ? GradientBoundaryReflection(stencil, data.face) : data.rotates ? stencil.metric.periodic.OtherRotation(data.face, data.side)
                                                                                                         : Eigen::Matrix3d::Identity().eval();
            for (int d = 0; d < 3; ++d)
                for (int k = 0; k < 3; ++k)
                    data.rotation[d * 3 + k] = rotation(d, k);
            const auto displacement = Geom::tPoint(stencil.metric.periodic.FacePoint(data.face, data.side,
                                                                                     stencil.metric.GetFaceCent(data.face)) -
                                                   stencil.metric.GetCellBary(cell));
            for (int d = 0; d < 3; ++d)
                data.displacement[d] = displacement[d];
            for (int j = 0; j < 6; ++j)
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
        }
        __syncwarp(mask);
        for (rowsize s = 0; s < rowsize(faces.size()); ++s)
        {
            const auto &data = sharedFaces[s];
            const index face = data.face, neighbor = data.neighbor;
            if (neighbor == UnInitIndex)
                continue;
            for (int k = lane; k < 25; k += Group)
            {
                matrix[k] = producer.forward(face, k);
                matrix[32 + k] = producer.inverse(face, k);
            }
            real other[3]{};
#pragma unroll
            for (int d = 0; d < 3; ++d)
                if (lane < 6)
                {
                    other[d] = gradients(neighbor, lane * 3 + d);
                    otherShared[lane * 3 + d] = other[d];
                }
            __syncwarp(mask);
            if (data.rotates)
            {

#pragma unroll
                for (int d = 0; d < 3; ++d)
                {
                    real value = 0;
                    if (lane >= 1 && lane <= 3)
                        for (int v = 0; v < 3; ++v)
                            for (int k = 0; k < 3; ++k)
                                value += data.rotation[(lane - 1) * 3 + v] * otherShared[(v + 1) * 3 + k] * data.rotation[d * 3 + k];
                    else if (lane < 6)
                        for (int k = 0; k < 3; ++k)
                            value += data.rotation[d * 3 + k] * otherShared[lane * 3 + k];
                    other[d] = value;
                }
                __syncwarp(mask);
#pragma unroll
                for (int d = 0; d < 3; ++d)
                    if (lane < 6)
                        otherShared[lane * 3 + d] = other[d];
                __syncwarp(mask);
            }
            real limited[3]{};
            if (lane < 5)
            {
                real left[3]{}, right[3]{};
#pragma unroll
                for (int k = 0; k < 5; ++k)
                {
                    const real coefficient = matrix[lane + 5 * k];
#pragma unroll
                    for (int d = 0; d < 3; ++d)
                    {
                        left[d] += coefficient * centerShared[k * 3 + d];
                        right[d] += coefficient * otherShared[k * 3 + d];
                    }
                }
#pragma unroll
                for (int d = 0; d < 3; ++d)
                    limited[d] = CFV::Math::WBAPBiway(left[d], right[d]);
            }
            else if (lane == 5)
            {
#pragma unroll
                for (int d = 0; d < 3; ++d)
                    limited[d] = CFV::Math::WBAPBiway(center[d], other[d]);
            }
            if (lane < 6)
            {
#pragma unroll
                for (int d = 0; d < 3; ++d)
                    limitedShared[lane * 3 + d] = limited[d];
            }
            __syncwarp(mask);
            if (lane < 5)
            {
                real inverted[3]{};
#pragma unroll
                for (int k = 0; k < 5; ++k)
                {
                    const real coefficient = matrix[32 + lane + 5 * k];
#pragma unroll
                    for (int d = 0; d < 3; ++d)
                        inverted[d] += coefficient * limitedShared[k * 3 + d];
                }
#pragma unroll
                for (int d = 0; d < 3; ++d)
                    limited[d] = inverted[d];
            }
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
            __syncwarp(mask);
        }
        real slope[3];
#pragma unroll
        for (int d = 0; d < 3; ++d)
            slope[d] = valid[d] ? center[d] * up[d] / down[d] : 0.;
        const int component = lane < 6 ? lane : 0;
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
        if (lane < 6)
        {
#pragma unroll
            for (int d = 0; d < 3; ++d)
                accepted(cell, lane * 3 + d) = alpha * slope[d];
        }
        __syncwarp(mask);
        std::array<real, 6> base{};
        for (int j = 0; j < 6; ++j)
            base[j] = baseShared[j];
        bool good = lane != 0 || p.bounds.Admissible(base);
        for (index q = lane; q < faces.size(); q += Group)
        {
            const auto *displacement = sharedFaces[q].displacement;
            auto values = base;
            for (int j = 0; j < 6; ++j)
                for (int d = 0; d < 3; ++d)
                    values[j] += accepted(cell, j * 3 + d) * displacement[d];
            good = good && p.bounds.RawThermallyAdmissible(values) && p.bounds.ClippedReferenceAdmissible(values) &&
                   p.rans.Compute(MeanValues<6>{base}, MeanValues<6>{values}, 5, 0, 1) == 1.;
        }
        if (!__all_sync(mask, good) && lane == 0)
        {
            real beta = 1.;
            const auto status = SlowFusedGradientPP(geometry, means.owned, accepted, cell, p, beta);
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
}
