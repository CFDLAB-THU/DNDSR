#include "CFV/Detail/CartesianGradient.hpp"
#include "CFV/Detail/CartesianOperatorPreparation.hpp"
#include "CFV/Detail/PrepareImmersedRows.hpp"
#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include <map>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    template <int dim>
    CartesianGradientData BuildCartesianGradient(const CartesianNumericalTopologyView<dim> &topology,
                                                 GradientMethod method, real cutoff, LeastSquaresWeights weighting,
                                                 const std::vector<int> &excluded, const std::vector<int> &mirrors, bool radial)
    {
        const auto &mesh = topology.mesh;
        mesh.ValidateDevice(R::Device::Host());
        topology.activeFaces.ValidateDevice(R::Device::Host());
        using View = CartesianGradientView<dim>;
        CartesianGradientData data;
        data.dimension = dim;
        data.axisymmetric = radial;
        data.method = method;
        data.leastSquares = weighting;
        data.relativeCutoff = cutoff;
        data.publicationIdentity = mesh.publicationIdentity;
        data.activityIdentity = topology.activeFaces.publicationIdentity;
        std::map<int32_t, int32_t> policies;
        if (method == GradientMethod::LeastSquares)
            for (const auto zone : excluded)
                policies[zone] |= 1;
        for (const auto zone : mirrors)
            policies[zone] |= 2;
        data.boundaryPolicies = R::Array<int32_t>(R::RowLayout::Dense(policies.size(), 2));
        {
            auto write = data.boundaryPolicies.Write();
            index row = 0;
            for (const auto &[zone, flags] : policies)
            {
                write.View()(row, 0) = zone;
                write.View()(row++, 1) = flags;
            }
        }
        data.boundaryPolicies.SetName("CFV/gradient/Cartesian/boundaryPolicies", DNDS_ALLOCATION_SITE());
        const auto policyRead = data.boundaryPolicies.Read();
        Geom::tGPoint axes = Geom::tGPoint::Identity();
        for (int i = 0; i < dim; ++i)
            for (int j = 0; j < dim; ++j)
                axes(i, j) = mesh.root.axes[i][j];
        const auto frame = Math::MakeCartesianTaylorBasis(dim, 1, axes);
        data.inverseAxes = frame.worldToRoot;
        data.identityAxes = frame.identityAxes;
        View descriptor;
        descriptor.mesh = mesh;
        descriptor.activeFaces = topology.activeFaces;
        descriptor.boundaryPolicies = Geom::ReadGeometryRows<2>(policyRead);
        descriptor.axisymmetric = radial;
        descriptor.method = method;
        descriptor.leastSquares = weighting;
        descriptor.relativeCutoff = cutoff;
        std::map<typename View::Key, index> classes;
        for (index cell = 0; cell < mesh.ownedCells; ++cell)
        {
            if (!topology.IsActive(cell))
                continue;
            const real h = mesh.CellSide(cell);
            DNDS_check_throw_info(h > 0 && std::isfinite(1 / h), "Cartesian gradient scale is not representable");
            const auto faces = topology.ActiveIncidences(cell);
            for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
            {
                const auto other = mesh.FaceCells(faces[slot].face)[faces[slot].back ? 1 : 0];
                DNDS_check_throw_info(other == UnInitIndex || (other >= 0 && other < mesh.cellKeys.RowCount() &&
                                                               std::abs(int(mesh.CellKey(other).level) - int(mesh.CellKey(cell).level)) <= 1),
                                      "Cartesian gradient requires complete 2:1 face closure");
            }
            if (!radial)
                classes.emplace(descriptor.MakeKey(cell), cell);
        }
        data.signatures = R::Array<uint32_t>(R::RowLayout::Dense(classes.size(), View::KeyWidth));
        data.weights = R::Array<real>(R::RowLayout::Dense(classes.size(), 3 * View::Capacity));
        data.signatures.SetName("CFV/gradient/Cartesian/signatures", DNDS_ALLOCATION_SITE());
        data.weights.SetName("CFV/gradient/Cartesian/weights", DNDS_ALLOCATION_SITE());
        {
            auto keyWrite = data.signatures.Write();
            auto weightWrite = data.weights.Write();
            const auto keys = keyWrite.View();
            const auto weights = weightWrite.View();
            index row = 0;
            for (const auto &[key, cell] : classes)
            {
                for (int j = 0; j < View::KeyWidth; ++j)
                    keys(row, j) = key[j];
                for (int j = 0; j < 3 * View::Capacity; ++j)
                    weights(row, j) = 0;
                const index count = key[0];
                Eigen::MatrixXd design(count, dim), initial(dim, count);
                Eigen::VectorXd scales(count);
                Eigen::MatrixXd correction = Eigen::MatrixXd::Identity(dim, dim);
                const auto faces = topology.ActiveIncidences(cell);
                for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
                {
                    const auto &link = faces[slot];
                    const auto face = link.face;
                    const auto token = descriptor.Token(cell, link);
                    index ordinal = 0;
                    while (key[1 + ordinal] != token)
                        ++ordinal;
                    const int axis = token & 3u;
                    const real sign = token & 4u ? 1 : -1;
                    const int relation = int((token >> 3) & 3u);
                    const bool boundary = token & (1u << 7);
                    const real ratio = relation == 2 ? .5 : relation == 0 ? 2
                                                                          : 1;
                    Geom::tPoint point = Geom::tPoint::Zero(), delta = Geom::tPoint::Zero(), normal = Geom::tPoint::Zero();
                    const auto reference = mesh.FaceReferenceInParent(face, link.back ? 0 : 1, {});
                    int tangent = 0;
                    for (int j = 0; j < dim; ++j)
                    {
                        real neighbor = j == axis ? sign * (1 + ratio) * .5 : 0;
                        if (j != axis)
                        {
                            if (relation == 2)
                                neighbor = ((token >> (5 + tangent)) & 1u ? .25 : -.25);
                            if (relation == 0)
                                neighbor = ((token >> (5 + tangent)) & 1u ? .5 : -.5);
                            ++tangent;
                        }
                        for (int d = 0; d < dim; ++d)
                        {
                            point[d] += axes(d, j) * .5 * reference[j];
                            delta[d] += axes(d, j) * neighbor;
                        }
                    }
                    if (boundary)
                        delta = point;
                    for (int d = 0; d < dim; ++d)
                        normal[d] = sign * axes(d, axis);
                    const real area = relation == 2 ? std::ldexp(1., -(dim - 1)) : 1;
                    const real length = delta.head(dim).norm();
                    DNDS_check_throw_info(std::isfinite(length) && length > 0, "invalid normalized Cartesian gradient sample");
                    real scale = 1;
                    if (method == GradientMethod::LeastSquares)
                    {
                        scale = token & (1u << 8) ? 0 : std::pow(area, .5 * weighting.areaPower) * std::pow(length, .5 * weighting.distancePower);
                        DNDS_check_throw_info(std::isfinite(scale) && scale >= 0, "invalid normalized LS gradient weight");
                    }
                    design.row(ordinal) = delta.head(dim).transpose() * scale;
                    scales[ordinal] = scale;
                    real fraction = 1;
                    if (!boundary)
                    {
                        const real own = std::abs(point.dot(normal)), other = std::abs((delta - point).dot(normal));
                        fraction = method == GradientMethod::GGMP ? .5 : own / (own + other);
                        if (method == GradientMethod::GGMP)
                            correction.noalias() -= area * normal.head(dim) * (point - .5 * delta).head(dim).transpose();
                    }
                    initial.col(ordinal) = area * fraction * normal.head(dim);
                }
                Eigen::MatrixXd inverse;
                if (method == GradientMethod::LeastSquares)
                {
                    const auto diagnostic = HardEigen::EigenSVDInverse(design, inverse, cutoff);
                    DNDS_check_throw_info(diagnostic.rank == dim, "least-squares gradient stencil is rank deficient after boundary exclusions");
                    for (index j = 0; j < count; ++j)
                        initial.col(j) = inverse.col(j) * scales[j];
                }
                else if (method == GradientMethod::GGMP)
                {
                    HardEigen::EigenSVDInverse(correction, inverse, cutoff);
                    initial = (inverse * initial).eval();
                }
                DNDS_check_throw_info(initial.allFinite(), "Cartesian gradient template weights are not finite");
                for (index j = 0; j < count; ++j)
                    for (int d = 0; d < dim; ++d)
                        weights(row, 3 * j + d) = initial(d, j);
                ++row;
            }
        }
        {
            const auto keyRead = data.signatures.Read();
            const auto weightRead = data.weights.Read();
            descriptor.signatures = Geom::ReadGeometryRows<View::KeyWidth>(keyRead);
            descriptor.weights = Geom::ReadGeometryRows<3 * View::Capacity>(weightRead);
            for (index cell = 0; cell < mesh.ownedCells; ++cell)
            {
                if (!topology.IsActive(cell))
                    continue;
                if (radial)
                {
                    DNDS_check_throw_info(descriptor.PrepareRadialWeights(cell).valid,
                                          "radial Cartesian gradient fit is deficient, nonconverged or unrepresentable");
                    continue;
                }
                const auto selected = descriptor.Select(cell);
                const auto faces = topology.ActiveIncidences(cell);
                for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
                    for (int d = 0; d < dim; ++d)
                        DNDS_check_throw_info(std::isfinite(descriptor.Weight(selected, cell, faces[slot].face, slot, d)),
                                              "physical Cartesian gradient weight is not representable");
            }
        }
        std::vector<std::array<LocalIndex, 3>> boundaries;
        for (index cell = 0; cell < mesh.ownedCells; ++cell)
        {
            const auto faces = topology.ActiveIncidences(cell);
            for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
                if (faces[slot].neighbor == UnInitIndex)
                    boundaries.push_back({IndexBounds::Cast<LocalIndex>(faces[slot].face, "Cartesian gradient boundary face"),
                                          IndexBounds::Cast<LocalIndex>(cell, "Cartesian gradient boundary cell"),
                                          IndexBounds::Cast<LocalIndex>(slot, "Cartesian gradient boundary slot")});
        }
        std::sort(boundaries.begin(), boundaries.end());
        for (size_t row = 1; row < boundaries.size(); ++row)
            DNDS_check_throw_info(boundaries[row - 1][0] != boundaries[row][0], "Cartesian gradient boundary face has multiple active parents");
        data.boundaryFaces = R::Array<LocalIndex>(R::RowLayout::Dense(boundaries.size(), 3));
        {
            auto write = data.boundaryFaces.Write();
            for (index row = 0; row < index(boundaries.size()); ++row)
                for (int column = 0; column < 3; ++column)
                    write.View()(row, column) = boundaries[size_t(row)][column];
        }
        data.signatures.SetName("CFV/gradient/Cartesian/templateSignatures", DNDS_ALLOCATION_SITE());
        data.weights.SetName("CFV/gradient/Cartesian/templateWeights", DNDS_ALLOCATION_SITE());
        data.boundaryFaces.SetName("CFV/gradient/Cartesian/boundaryFaces", DNDS_ALLOCATION_SITE());
        return data;
    }
    template CartesianGradientData BuildCartesianGradient(const CartesianNumericalTopologyView<2> &, GradientMethod, real, LeastSquaresWeights, const std::vector<int> &, const std::vector<int> &, bool);
    template CartesianGradientData BuildCartesianGradient(const CartesianNumericalTopologyView<3> &, GradientMethod, real, LeastSquaresWeights, const std::vector<int> &, const std::vector<int> &, bool);

    CartesianGradientData CartesianGradientData::Placed(R::Device device, R::ExecutionContext context) const
    {
        auto result = *this;
        result.signatures = signatures.To(device, context);
        result.weights = weights.To(device, context);
        result.boundaryFaces = boundaryFaces.To(device, context);
        if (immersed)
            result.immersed = immersed->Placed(device, context);
        result.boundaryPolicies = boundaryPolicies.To(device, context);
        return result;
    }
    ReconstructionStorageReport CartesianGradientData::StorageReport() const
    {
        ReconstructionStorageReport report;
        const auto add = [&](const char *name, const auto &array)
        {
            using Value = typename std::decay_t<decltype(array)>::value_type;
            const uint64_t bytes = uint64_t(array.RowCount()) * array.Layout().Width() * sizeof(Value);
            uint64_t allocated = 0;
            array.SharedStorage()->VisitAllocations([&](uint64_t, size_t extent, auto)
                                                    { allocated += extent; });
            report.tables.push_back({name, true, bytes, allocated});
            report.retainedPayloadBytes += bytes;
            report.retainedAllocationBytes += allocated;
        };
        add("Cartesian/gradient/signatures", signatures);
        add("Cartesian/gradient/weights", weights);
        add("Cartesian/gradient/boundaryFaces", boundaryFaces);
        add("Cartesian/gradient/boundaryPolicies", boundaryPolicies);
        report.preparationRuntimePeakBytes = report.retainedAllocationBytes;
        return report;
    }
}

namespace DNDS::CFV
{
    GradientPlan GradientPlan::Prepare(FiniteVolumePlan metrics, GradientMethod method, real cutoff,
                                       Diagnostics::SetupProgress progress, LeastSquaresWeights weighting,
                                       const std::vector<int> &extrapolatedZones)
    {
        if (!metrics.IsCartesian())
            return metrics.MeshOwnerFacade().VisitSource([&](auto source) -> GradientPlan
                                                         {
                if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                    return Prepare(*source, metrics, method, cutoff, progress, weighting, extrapolatedZones);
                else { DNDS_check_throw_info(false, "gradient backend mismatch"); return GradientPlan(nullptr); } });
        auto stage = progress.Stage("FV/CartesianGradientTemplates");
        auto communication = metrics.Communication();
        using Preparation = Detail::CartesianOperatorPreparation;
        Preparation::Input request{metrics, method, cutoff, weighting, {}, progress};
        std::string controls;
        communication->LocalStage([&]
                                  {
            request.extrapolatedZones = extrapolatedZones;
            controls = Preparation::DescribeGradient(request); });
        Geom::Setup::AgreeControl(communication, controls);
        std::optional<GradientPlan> result;
        communication->LocalStage([&]
                                  { result.emplace(Preparation::AssembleGradient(request)); });
        return std::move(*result);
    }

    std::string Detail::CartesianOperatorPreparation::DescribeGradient(Input &input)
    {
        const auto &metrics = input.metrics;
        metrics.Validate();
        DNDS_check_throw_info(metrics.IsCartesian() && metrics.Device() == Runtime::Device::Host(),
                              "Cartesian gradients require host preparation");
        const auto method = input.method;
        DNDS_check_throw_info(method == GradientMethod::GreenGauss || method == GradientMethod::LeastSquares || method == GradientMethod::GGMP,
                              "unknown gradient method");
        const auto weighting = input.weighting;
        DNDS_check_throw_info(std::isfinite(input.cutoff) && input.cutoff >= 0 && std::isfinite(weighting.areaPower) &&
                                  std::isfinite(weighting.distancePower),
                              "invalid Cartesian gradient controls");
        auto &zones = input.extrapolatedZones;
        std::sort(zones.begin(), zones.end());
        zones.erase(std::unique(zones.begin(), zones.end()), zones.end());
        return nlohmann::ordered_json({int(method), input.cutoff, weighting.areaPower, weighting.distancePower, zones}).dump();
    }

    GradientPlan Detail::CartesianOperatorPreparation::AssembleGradient(const Input &input)
    {
        const auto &metrics = input.metrics;
        const auto method = input.method;
        const auto cutoff = input.cutoff;
        const auto weighting = input.weighting;
        const auto &zones = input.extrapolatedZones;
        auto data = std::make_shared<GradientPlan::Data>(metrics);
        const auto read = metrics.AcquireRead();
        read.VisitTyped([&](const auto &geometry)
                        {
            using Geometry = std::decay_t<decltype(geometry)>;
            if constexpr (!std::is_same_v<Geometry, FiniteVolumeHostView>)
            {
                auto payload = std::make_shared<Detail::CartesianGradientData>(Detail::BuildCartesianGradient(
                    geometry.NumericalTopology(), method, cutoff, weighting, zones, metrics._data->options.wbapMirrorZones, metrics.Axisymmetric()));
                if (const auto &wall = metrics._data->options.immersed)
                {
                    DNDS_check_throw_info(!metrics.Axisymmetric(),"immersed reconstruction requires Cartesian coordinates");
                    payload->immersed.emplace(Detail::PrepareImmersedGradient(geometry.NumericalTopology(),*wall,
                        cutoff,weighting.areaPower,weighting.distancePower,zones));
                }
                data->boundaryCount = payload->boundaryFaces.RowCount();
                data->backend = std::move(payload);
            } });
        return GradientPlan(std::move(data));
    }
    ReconstructionStorageReport GradientPlan::StorageReport() const
    {
        _data->metrics.Validate();
        ReconstructionStorageReport report = IsCartesian() ? _data->Cartesian()->StorageReport() : ReconstructionStorageReport{};
        const auto add = [&](const char *name, const auto &array)
        {
            using Value = typename std::decay_t<decltype(array)>::value_type;
            const uint64_t bytes = uint64_t(array.RowCount()) * array.Layout().Width() * sizeof(Value);
            uint64_t allocation = 0;
            array.SharedStorage()->VisitAllocations([&](uint64_t, size_t extent, auto)
                                                    { allocation += extent; });
            report.tables.push_back({name, true, bytes, allocation});
            report.retainedPayloadBytes += bytes;
            report.retainedAllocationBytes += allocation;
        };
        if (!IsCartesian())
        {
            add("Unstructured/gradient/weights", _data->Unstructured().weights);
            add("Unstructured/gradient/boundaryIds", _data->Unstructured().boundaryIds);
        }
        add("Gradient/coreRows", _data->regionRows.core.indices);
        add("Gradient/dependentRows", _data->regionRows.dependent.indices);
        report.preparationRuntimePeakBytes = report.retainedAllocationBytes;
        return report;
    }
}
