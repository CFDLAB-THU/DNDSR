#include "CartesianReconstructionBank.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include <map>
#include <set>
#include <limits>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        template <int dim>
        uint32_t EncodeFace(const Math::CartesianStencilFace &face)
        {
            uint32_t mask = 0;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != face.axis)
                {
                    const bool positive = face.neighborLevel == 1 ? face.patchCenter[axis] > 0 : face.neighborLevel == -1 && face.neighborCenter[axis] > 0;
                    if (positive)
                        mask |= 1u << tangent;
                    ++tangent;
                }
            const uint32_t relation = face.role == Math::CartesianFaceRole::DomainBoundary ? 3u : uint32_t(face.neighborLevel + 1);
            return uint32_t(face.axis) | (uint32_t(face.side > 0) << 2) | (relation << 3) | (mask << 5) |
                   (uint32_t(face.role) << 7) | (uint32_t(face.boundaryClass) << 9) | (face.self ? 1u << 17 : 0);
        }

        template <int dim>
        Math::CartesianStencilFace TransformFace(Math::CartesianStencilFace face, const Math::CartesianAxisSymmetry<dim> &map)
        {
            const auto source = face;
            face.patchCenter = map.Apply(source.patchCenter);
            face.neighborCenter = map.Apply(source.neighborCenter);
            for (int axis = 0; axis < dim; ++axis)
                if (map.source[axis] == source.axis)
                {
                    face.axis = uint8_t(axis);
                    face.side = int8_t(map.sign[axis] * source.side);
                }
            return face;
        }

        template <int dim>
        std::array<real, 20> FaceDiagonal(const Math::CartesianStencilFace &face,
                                          const ReconstructionSettings &settings,
                                          const std::vector<std::array<real, 4>> &boundaryWeights,
                                          const ReconstructionFunctionalSettings &functional,
                                          real boxRMS, real boxMaximum, real physicalSide)
        {
            const bool boundary = face.role != Math::CartesianFaceRole::Interior;
            const real patch = std::ldexp(1., -int(face.patchLevel));
            const real physicalPatch = physicalSide * patch;
            const real area = dim == 2 ? physicalPatch : physicalPatch * physicalPatch;
            Geom::tPoint offset = Geom::tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                offset[axis] = .25 * face.neighborCenter[axis];
            const real distance = boundary ? 1. : offset.norm();
            const real neighborRatio = std::ldexp(1., -int(face.neighborLevel));
            // Surface principal spans, independent of the cell AABB policy.
            const Geom::tPoint spans{physicalPatch, dim == 3 ? physicalPatch : 0., 0.};
            auto weights = Math::ReconstructionOrderWeights(functional, dim, settings.maxOrder, area, physicalSide * distance, spans);
            if (boundary)
                for (int order = 0; order <= settings.maxOrder; ++order)
                    weights[order] *= settings.bcWeight * boundaryWeights.at(face.boundaryClass - 1)[order];
            real length = distance;
            if (functional.scaleType == ReconstructionFunctionalSettings::LengthScale::MeanAACBB)
                length = (boundary ? .5 : .25 * (1 + neighborRatio)) * boxRMS;
            else if (functional.scaleType == ReconstructionFunctionalSettings::LengthScale::CellMax)
                length = .5 * (boundary ? 1 : std::max(real(1), neighborRatio)) * boxMaximum;
            // Derivatives use the unit receiver box; physical h cancels with
            // derivative length. Physical geometry still enters order weights.
            std::array<real, 20> diagonal{};
            Math::FunctionalWeights(diagonal.data(), dim, settings.maxOrder, length * functional.scaleMultiplier,
                                    weights.data(), functional.dirWeightCombPowV);
            return diagonal;
        }

        template <int dim>
        void FillFaceTable(R::Array<real> &table, const Math::CartesianTaylorBasisParameters &parameters,
                           Geom::GeometryRows<real, 4> rule)
        {
            using View = CartesianReconstructionBankView<dim>;
            auto write = table.Write();
            const auto rows = write.View();
            for (int side = 0; side < 2 * dim; ++side)
                for (int patch = 0; patch < View::Patches; ++patch)
                    for (index q = 0; q < rule.RowCount(); ++q)
                    {
                        std::array<real, 3> coordinate{};
                        int tangent = 0;
                        for (int axis = 0; axis < dim; ++axis)
                            if (axis == side / 2)
                                coordinate[axis] = side % 2 ? 1 : -1;
                            else
                            {
                                const real point = rule(q, tangent);
                                coordinate[axis] = patch ? .5 * (point + (((patch - 1) >> tangent) & 1 ? 1 : -1)) : point;
                                ++tangent;
                            }
                        const index row = (side * View::Patches + patch) * rule.RowCount() + q;
                        parameters.FillReferenceRow(rows[row].data(), coordinate);
                    }
        }

        template <int dim, class Rule, class Coupling>
        Math::SmallMatrix AssembleFace(const Math::CartesianStencilFace &face,
                                       const ReconstructionSettings &settings, Rule rule, R::ArrayView<const real> rows, Coupling coupling, index target,
                                       bool retainCoupling, const std::vector<std::array<real, 4>> &boundaryWeights,
                                       const ReconstructionFunctionalSettings &functional, real boxRMS, real boxMaximum,
                                       real physicalSide = 1)
        {
            using View = CartesianReconstructionBankView<dim>;
            const int modes = Math::PolynomialSize(dim, settings.maxOrder) - 1;
            const auto token = EncodeFace<dim>(face);
            const index own = View::FaceTemplate(token) * rule.RowCount();
            const index other = View::FaceTemplate(token, true) * rule.RowCount();
            Math::SmallMatrix A(modes, modes), left(modes + 1, modes), right(modes + 1, modes), weighted;
            A.setZero();
            {
                const bool boundary = face.role != Math::CartesianFaceRole::Interior;
                const bool assembleCoupling = !boundary && (retainCoupling || face.self);
                const real patchSide = std::ldexp(1., -int(face.patchLevel));
                const real area = dim == 2 ? patchSide : patchSide * patchSide;
                const real jacobian = std::ldexp(area, 1 - dim);
                const real neighborInverse = std::ldexp(2., int(face.neighborLevel));
                const auto diagonal = FaceDiagonal<dim>(face, settings, boundaryWeights, functional, boxRMS, boxMaximum, physicalSide);
                Math::SmallMatrix B(modes, modes);
                B.setZero();
                Eigen::VectorXd b = Eigen::VectorXd::Zero(modes);
                for (index q = 0; q < rule.RowCount(); ++q)
                {
                    const Math::CartesianBasisRow<dim> receiver{rows[own + q].data(), modes, 2.};
                    const Math::CartesianBasisRow<dim> donor{rows[other + q].data(), modes, neighborInverse};
                    for (int derivative = 0; derivative <= modes; ++derivative)
                        for (int mode = 0; mode < modes; ++mode)
                        {
                            left(derivative, mode) = receiver(derivative, mode);
                            if (assembleCoupling)
                                right(derivative, mode) = donor(derivative, mode);
                        }
                    const real quadratureWeight = jacobian * rule(q, 3);
                    weighted = left;
                    for (int derivative = 0; derivative <= modes; ++derivative)
                        weighted.row(derivative) *= diagonal[derivative] * quadratureWeight;
                    A.noalias() += left.transpose() * weighted;
                    if (assembleCoupling)
                    {
                        b.noalias() += left.row(0).transpose() * (diagonal[0] * quadratureWeight);
                        B.noalias() += weighted.transpose() * right;
                    }
                }
                if (face.self)
                {
                    A -= B;
                    B.setZero();
                    b.setZero();
                }
                DNDS_check_throw_info(A.allFinite() && B.allFinite() && b.allFinite() && std::isfinite(diagonal[0] * jacobian),
                                      "Cartesian normalized reconstruction system is not finite");
                if (retainCoupling)
                {
                    for (int j = 0; j < modes; ++j)
                        for (int i = 0; i < modes; ++i)
                            coupling(target, i + modes * j) = B(i, j);
                    for (int i = 0; i < modes; ++i)
                        coupling(target, modes * modes + i) = b[i];
                    coupling(target, modes * modes + modes) = boundary ? diagonal[0] * jacobian : 0;
                }
            }
            return A;
        }

        template <int dim, class Secondary>
        void AssembleSecondary(const Math::CartesianStencilFace &face, const Math::TaylorBasisParameters &basis,
                               Secondary secondary, index target)
        {
            // Donor normalized coordinates are t + diag(scale) * xi_receiver.
            // Derivative/factorial scaling is the baseline secondary convention:
            // c_alpha = (s_receiver^|alpha| / alpha!) D^alpha p(c_receiver).
            // Subtracted cell means affect only the constant term, not this map.
            std::array<real, 3> translation{}, scale{1, 1, 1};
            const bool boundary = face.role != Math::CartesianFaceRole::Interior;
            if (boundary)
            {
                translation[face.axis] = 2 * face.side;
                scale[face.axis] = -1;
            }
            else
                for (int axis = 0; axis < dim; ++axis)
                {
                    scale[axis] = std::ldexp(1., face.neighborLevel);
                    translation[axis] = -.5 * scale[axis] * face.neighborCenter[axis];
                }
            const auto point = Math::TaylorPointEvaluation::FromNormalized(translation, 1.);
            const int modes = basis.size - 1;
            for (int row = 0; row < modes; ++row)
            {
                real factor = 1;
                for (int axis = 0; axis < dim; ++axis)
                    for (int exponent = 1; exponent <= basis.orders[row + 1][axis]; ++exponent)
                        factor *= scale[axis] / exponent;
                for (int column = 0; column < modes; ++column)
                {
                    const real value = factor * basis.Derivative(row + 1, column + 1, point);
                    DNDS_check_throw_info(std::isfinite(value), "Cartesian secondary transform is not finite");
                    secondary(target, row + modes * column) = value;
                }
            }
        }
    }

    template <int dim>
    struct CartesianReconstructionBank<dim>::State
    {
        R::Array<uint32_t> lookup, levelInteractions;
        R::Array<int32_t> boundaryZones;
        R::Array<real> matrix, inverse, coupling, rule, secondary, levelFactors;
        Math::TaylorBasisParameters basis;
        R::Array<Math::CartesianTaylorBasisParameters> rootBasis;
        R::Array<real> faceBasis, radialRootBasis;
        int modes = 0, degree = 0;
        bool hasMatrix = false, hasInverse = false, hasCoupling = false, hasSecondary = false, hasDiagnostics = false;
        bool levelWeighted = false, directLevels = false;
        index canonicalCount = 0, interactionCount = 0, spectrumCount = 0, levelCount = 0, couplingCount = 0;
        unsigned height = 0;
        real rootSide = 0;
        const void *publicationIdentity = nullptr;
        const void *activityIdentity = nullptr;
    };

    template <int dim>
    CartesianReconstructionBank<dim> CartesianReconstructionBank<dim>::Build(
        const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
        const ReconstructionSettings &settings, const R::Array<real> &faceRule, bool secondary)
    {
        ReconstructionCapabilities capabilities;
        capabilities.wbap = secondary;
        return Build(mesh, settings, faceRule, capabilities);
    }

    template <int dim>
    CartesianReconstructionBank<dim> CartesianReconstructionBank<dim>::Build(
        const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
        const ReconstructionSettings &settings, const R::Array<real> &faceRule, const ReconstructionCapabilities &capabilities)
    {
        return Build(CartesianNumericalTopologyView<dim>::AllActiveGeometry(mesh), settings, faceRule, capabilities);
    }

    template <int dim>
    CartesianReconstructionBank<dim> CartesianReconstructionBank<dim>::Build(
        const CartesianNumericalTopologyView<dim> &topology,
        const ReconstructionSettings &settings, const R::Array<real> &faceRule, const ReconstructionCapabilities &capabilities,
        const std::vector<int> &mirrorZones, bool radial)
    {
        const auto &mesh = topology.mesh;
        using View = CartesianReconstructionBankView<dim>;
        using Signature = typename View::Signature;
        using Key = std::array<uint32_t, View::KeyWidth>;
        using Functional = ReconstructionFunctionalSettings;
        const bool needInverse = capabilities.sweeps || capabilities.localPreconditioner;
        const bool needSpectrum = needInverse || capabilities.inverseDiagnostics;
        const bool needCoupling = capabilities.sweeps || capabilities.linearSystem;
        const bool needSystem = capabilities.linearSystem || needSpectrum;
        const bool needGeometry = needSystem || capabilities.wbap;
        topology.ValidateDevice(R::Device::Host());
        settings.Validate();
        const auto functional = Math::EffectiveReconstructionFunctional(settings.functional, settings.HQMWeights);
        const bool levelWeighted = functional.geomWeightScheme == Functional::GeometricWeight::SD_Power &&
                                   !(functional.dirWeightScheme == Functional::DirectionalWeight::TEST_OPT && settings.maxOrder == 3);
        // Unstructured MeanAACBB/CellMax use world-axis boxes for isotropic
        // inertia. These plan-wide factors do not change our root h/2 basis.
        real boxRMS = 0, boxMaximum = 0;
        for (int axis = 0; axis < dim; ++axis)
        {
            real span = 0;
            for (int rootAxis = 0; rootAxis < dim; ++rootAxis)
                span += std::abs(mesh.root.axes[axis][rootAxis]);
            boxRMS += span * span;
            boxMaximum = std::max(boxMaximum, span);
        }
        boxRMS = std::sqrt(boxRMS / dim);
        auto baseFunctional = functional;
        if (levelWeighted)
            baseFunctional.geomWeightScheme = Functional::GeometricWeight::GWNone;
        const bool needLevelRows = needSpectrum || (levelWeighted && capabilities.linearSystem);
        DNDS_check_throw_info(faceRule.GetDevice() == R::Device::Host() && faceRule.Layout().Kind() == R::RowLayoutKind::Table &&
                                  faceRule.Layout().Width() == 4,
                              "Cartesian bank requires the shared host face rule");
        const Geom::Elem::Quadrature reference(Geom::Elem::Element{dim == 2 ? Geom::Elem::Line2 : Geom::Elem::Quad4}, settings.intOrder);
        DNDS_check_throw_info(faceRule.RowCount() == reference.GetNumPoints(), "Cartesian bank rule differs from configured quadrature");
        const auto ruleRead = faceRule.Read();
        const auto inputRule = Geom::ReadGeometryRows<4>(ruleRead);
        for (index q = 0; q < inputRule.RowCount(); ++q)
        {
            const auto [point, weight] = reference.GetQuadraturePointInfo(int(q));
            for (int axis = 0; axis < 3; ++axis)
                DNDS_check_throw_info(inputRule(q, axis) == point[axis], "Cartesian bank requires the configured tensor-product reference rule");
            DNDS_check_throw_info(inputRule(q, 3) == weight && std::isfinite(weight), "Cartesian bank quadrature weight differs");
        }

        std::set<int32_t> zones;
        for (index cell = 0; needGeometry && cell < mesh.ownedCells; ++cell)
            if (topology.IsActive(cell))
            {
                const auto faces = topology.Faces(cell);
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                    if (topology.Other(cell, faces[slot], slot) == UnInitIndex)
                    {
                        const int32_t zone = topology.Zone(cell, faces[slot], slot);
                        const auto role = topology.Role(cell, faces[slot], slot);
                        using Kind = Geom::TreeOverset::ActiveFaceKind;
                        // Root label zero is a valid CFV packet label. Solver
                        // BC assignment is independent of this numerical plan.
                        DNDS_check_throw_info(((role == Kind::PhysicalBoundary && zone >= 0) ||
                                               ((role == Kind::PhysicalSolid || role == Kind::OversetHole) && zone > 0)) &&
                                                  !Geom::FaceIDIsPeriodic(zone),
                                              "Cartesian reconstruction requires nonnegative root labels and positive wall and interface labels");
                        zones.insert(zone);
                    }
            }
        std::map<std::pair<std::array<real, 4>, bool>, uint32_t> classes;
        std::vector<std::array<real, 4>> boundaryWeights;
        const bool defaultCompatibility = topology.implicitAllActive && settings.boundaryZoneWeights.empty() && mirrorZones.empty();
        R::Array<int32_t> zoneTable(R::RowLayout::Dense(defaultCompatibility ? 0 : zones.size(), 3));
        if (defaultCompatibility)
            boundaryWeights.push_back(settings.boundaryDerivativeWeights);
        else
        {
            auto write = zoneTable.Write();
            const auto entries = write.View<R::FixedRows<3, 3>>();
            index row = 0;
            for (const auto zone : zones)
            {
                const auto override = settings.boundaryZoneWeights.find(zone);
                const auto weights = override == settings.boundaryZoneWeights.end() ? settings.boundaryDerivativeWeights : override->second;
                const bool mirror = std::find(mirrorZones.begin(), mirrorZones.end(), zone) != mirrorZones.end();
                const auto inserted = classes.emplace(std::make_pair(weights, mirror), uint32_t(boundaryWeights.size() + 1));
                if (inserted.second)
                    boundaryWeights.push_back(weights);
                DNDS_check_throw_info(boundaryWeights.size() <= Signature::MaxBoundaryClasses, "Cartesian reconstruction exceeds the finite BC palette");
                entries(row, 0) = zone;
                entries(row, 1) = int32_t(inserted.first->second);
                entries(row, 2) = mirror;
                ++row;
            }
        }
        const auto zoneRead = zoneTable.Read();
        View encoder;
        encoder.boundaryZones = Geom::ReadGeometryRows<3>(zoneRead);
        encoder.activityIdentity = topology.implicitAllActive ? nullptr : topology.activeFaces.publicationIdentity;

        struct Requested
        {
            Signature signature;
            std::set<unsigned> levels;
            Math::CartesianAxisSymmetry<dim> symmetry;
            index canonical = -1;
        };
        std::map<Key, Requested> requested;
        for (index cell = 0; needGeometry && cell < mesh.ownedCells; ++cell)
        {
            if (!topology.IsActive(cell))
                continue;
            const auto key = mesh.CellKey(cell);
            const auto incidence = topology.Faces(cell);
            DNDS_check_throw_info(incidence.size() <= Signature::Capacity, "Cartesian cell exceeds bounded face count");
            std::array<Math::CartesianStencilFace, Signature::Capacity> faces;
            Key encoded{};
            encoded[0] = uint32_t(incidence.size());
            for (index slot = 0; slot < incidence.size(); ++slot)
            {
                const auto face = incidence[slot], other = topology.RawOther(cell, face, rowsize(slot));
                DNDS_check_throw_info(other == UnInitIndex || (other >= 0 && other < mesh.cellKeys.RowCount()), "Cartesian reconstruction lacks actual face closure");
                const bool rootBoundary = other == UnInitIndex;
                const bool boundary = topology.Other(cell, face, rowsize(slot)) == UnInitIndex;
                const auto role = rootBoundary ? Math::CartesianFaceRole::DomainBoundary : boundary ? Math::CartesianFaceRole::PhysicalSolid
                                                                                                    : Math::CartesianFaceRole::Interior;
                const std::optional<Geom::DyadicTree::DyadicNodeKey<dim>> neighbor = rootBoundary ? std::nullopt : std::make_optional(mesh.CellKey(other));
                const unsigned parent = topology.Back(cell, face, rowsize(slot)) ? 0 : 1;
                std::array<int, dim> faceImage{};
                if (parent == 0 && mesh.IsPeriodicFace(face))
                    faceImage[mesh.IntegrationFaceKey(face).axis] = 1;
                faces[size_t(slot)] = Signature::FaceFromImages(key, mesh.IntegrationFaceKey(face), neighbor,
                                                                role, boundary ? uint8_t(encoder.BoundaryClass(topology.Zone(cell, face, rowsize(slot)))) : 0, mesh.height,
                                                                mesh.NeighborImage(face, parent), faceImage, other == cell);
                encoded[size_t(slot + 1)] = EncodeFace<dim>(faces[size_t(slot)]);
                DNDS_check_throw_info(encoded[size_t(slot + 1)] == encoder.FaceToken(topology, cell, face, rowsize(slot)), "Cartesian runtime/setup key derivation differs");
            }
            const auto signature = Signature::FromFaces(faces.data(), size_t(incidence.size()), unsigned(boundaryWeights.size()));
            std::sort(encoded.begin() + 1, encoded.begin() + 1 + incidence.size());
            auto inserted = requested.emplace(encoded, Requested{signature, {}, {}, -1});
            DNDS_check_throw_info(inserted.first->second.signature == signature, "Cartesian face-token encoding is not injective");
            inserted.first->second.levels.insert(key.level);
        }

        std::vector<Signature> canonical;
        std::map<Signature, index> canonicalIds;
        std::set<std::pair<index, unsigned>> systemLevels;
        std::map<std::pair<index, unsigned>, index> levelIds;
        std::map<Math::CartesianStencilFace, index> interactionIds;
        for (auto &[key, entry] : requested)
        {
            const auto mapped = Math::CanonicalizeCartesianStencil(entry.signature, unsigned(boundaryWeights.size()));
            auto inserted = canonicalIds.emplace(mapped.signature, index(canonical.size()));
            if (inserted.second)
                canonical.push_back(mapped.signature);
            entry.canonical = inserted.first->second;
            entry.symmetry = mapped.toCanonical;
            if (needSystem)
                for (auto level : entry.levels)
                    systemLevels.emplace(entry.canonical, level);
            if (needLevelRows)
                for (auto level : entry.levels)
                    levelIds.emplace(std::make_pair(entry.canonical, level), -1);
        }
        for (const auto &signature : canonical)
            for (unsigned face = 0; face < signature.size; ++face)
                interactionIds.emplace(signature.faces[face], -1);
        index interactionIndex = 0;
        for (auto &entry : interactionIds)
            entry.second = interactionIndex++;
        index levelIndex = 0;
        for (auto &entry : levelIds)
            entry.second = levelIndex++;
        DNDS_check_throw_info(requested.size() < UINT32_MAX && canonical.size() < UINT32_MAX && levelIds.size() < UINT32_MAX &&
                                  interactionIds.size() < UINT32_MAX,
                              "Cartesian shared bank index exceeds uint32");
        auto state = std::make_shared<State>();
        state->height = mesh.height;
        state->rootSide = mesh.root.side;
        state->publicationIdentity = mesh.publicationIdentity;
        state->activityIdentity = encoder.activityIdentity;
        state->boundaryZones = std::move(zoneTable);
        const Math::TaylorBasis basis(dim, settings.maxOrder);
        state->basis = basis.KernelParameters();
        state->modes = basis.Size() - 1;
        state->degree = settings.maxOrder;
        state->hasMatrix = capabilities.linearSystem;
        state->hasInverse = needInverse;
        state->hasCoupling = needCoupling;
        state->hasSecondary = capabilities.wbap;
        state->hasDiagnostics = capabilities.inverseDiagnostics;
        state->levelWeighted = levelWeighted;
        state->canonicalCount = index(canonical.size());
        state->interactionCount = index(interactionIds.size());
        state->couplingCount = needCoupling ? state->interactionCount : 0;
        state->levelCount = index(levelIds.size());
        state->spectrumCount = needSpectrum ? state->levelCount : 0;
        const int modes = state->modes;
        Geom::tGPoint axes = Geom::tGPoint::Identity();
        for (int i = 0; i < dim; ++i)
            for (int j = 0; j < dim; ++j)
                axes(i, j) = mesh.root.axes[i][j];
        const auto parameters = Math::MakeCartesianTaylorBasis(dim, settings.maxOrder, axes);
        state->rootBasis = R::Array<Math::CartesianTaylorBasisParameters>(R::RowLayout::Dense(1, 1));
        {
            auto write = state->rootBasis.Write();
            write.template View<R::FixedRows<1, 1>>()(0, 0) = parameters;
        }
        state->rootBasis.SetName("CFV/Cartesian/rootBasis", DNDS_ALLOCATION_SITE());
        const auto tableLayout = R::RowLayout::Dense(View::FaceTemplates * faceRule.RowCount(), modes * (modes + 1));
        state->faceBasis = R::Array<real>(tableLayout);
        // Canonical signatures contract derivatives in normalized root axes.
        auto normalized = parameters;
        normalized.identityAxes = true;
        FillFaceTable<dim>(state->faceBasis, normalized, inputRule);
        View layout;
        layout.modes = modes;
        layout.hasInverse = needInverse;
        layout.hasDiagnostics = capabilities.inverseDiagnostics;
        state->lookup = R::Array<uint32_t>(R::RowLayout::Dense(requested.size(), layout.InverseColumn() + (needLevelRows ? mesh.height + 1 : 0)));
        state->matrix = R::Array<real>(R::RowLayout::Dense(state->hasMatrix ? (levelWeighted ? state->levelCount : state->canonicalCount) : 0, modes * modes));
        state->inverse = R::Array<real>(R::RowLayout::Dense(state->spectrumCount, layout.InverseWidth()));
        state->secondary = R::Array<real>(R::RowLayout::Dense(capabilities.wbap ? interactionIds.size() : 0, modes * modes));
        state->rule = R::Array<real>(R::RowLayout::Dense(needCoupling ? faceRule.RowCount() : 0, 4));
        state->levelFactors = R::Array<real>(R::RowLayout::Dense(0, mesh.height + 1));
        state->levelInteractions = R::Array<uint32_t>(R::RowLayout::Dense(0, mesh.height + 1));
        {
            auto write = state->rule.Write();
            const auto values = write.template View<R::FixedRows<4, 4>>();
            for (index q = 0; q < values.RowCount(); ++q)
                for (int column = 0; column < 4; ++column)
                    values(q, column) = inputRule(q, column);
        }
        {
            auto write = state->lookup.Write();
            const auto values = write.View();
            index row = 0;
            for (const auto &[key, entry] : requested)
            {
                std::fill(values[row].begin(), values[row].end(), 0);
                for (int column = 0; column < View::KeyWidth; ++column)
                    values(row, column) = key[column];
                values(row, View::CanonicalColumn) = uint32_t(entry.canonical);
                const auto modeMap = Math::MakeCartesianTaylorModeMap(entry.symmetry, settings.maxOrder);
                for (int mode = 0; mode < modes; ++mode)
                {
                    values(row, View::ModeColumn + mode) = uint32_t(modeMap.target[mode + 1] - 1);
                    values(row, layout.SignColumn() + mode) = modeMap.sign[mode + 1] > 0;
                }
                const auto &target = canonical[size_t(entry.canonical)];
                for (unsigned face = 0; face < entry.signature.size; ++face)
                {
                    const auto &source = entry.signature.faces[face];
                    const auto token = EncodeFace<dim>(source);
                    const auto ordinal = std::lower_bound(key.begin() + 1, key.begin() + 1 + key[0], token) - key.begin() - 1;
                    const auto transformed = TransformFace(source, entry.symmetry);
                    const auto canonicalFace = std::find(target.faces.begin(), target.faces.begin() + target.size, transformed) - target.faces.begin();
                    DNDS_check_throw_info(canonicalFace < target.size, "Cartesian canonical face map is incomplete");
                    values(row, layout.FaceColumn() + ordinal) = uint32_t(interactionIds.at(transformed));
                }
                if (needLevelRows)
                    for (auto level : entry.levels)
                        values(row, layout.InverseColumn() + level) = uint32_t(levelIds.at({entry.canonical, level}) + 1);
                ++row;
            }
        }
        // SD_Power with a bias is not homogeneous in h. Only the common
        // geometric scalar varies by level; derivative/face blocks stay shared.
        std::map<std::pair<index, unsigned>, real> levelFactors;
        bool directLevels = false;
        const real factorMinimum = std::sqrt(std::numeric_limits<real>::min());
        const real factorMaximum = std::sqrt(std::numeric_limits<real>::max());
        const auto needsJointEvaluation = [&](real value)
        {
            // Leave ample exponent headroom for finite-degree basis products
            // and quadrature sums. This selects a representation, not an
            // admission restriction on the jointly evaluated functional.
            return !std::isfinite(value) || (value != 0 && (std::abs(value) < factorMinimum || std::abs(value) > factorMaximum));
        };
        if (levelWeighted && needSystem)
            for (const auto &[canonicalRow, level] : systemLevels)
                for (unsigned ordinal = 0; ordinal < canonical[size_t(canonicalRow)].size; ++ordinal)
                {
                    const auto &face = canonical[size_t(canonicalRow)].faces[ordinal];
                    const index interaction = interactionIds.at(face);
                    const auto key = std::make_pair(interaction, level);
                    if (levelFactors.count(key))
                        continue;
                    const real side = std::ldexp(mesh.root.side, -int(level));
                    const real patchSide = std::ldexp(side, -int(face.patchLevel));
                    const real area = dim == 2 ? patchSide : patchSide * patchSide;
                    Geom::tPoint offset = Geom::tPoint::Zero();
                    for (int axis = 0; axis < dim; ++axis)
                        offset[axis] = .25 * face.neighborCenter[axis];
                    const real distance = side * (face.role == Math::CartesianFaceRole::Interior ? offset.norm() : 1.);
                    const auto joint = FaceDiagonal<dim>(face, settings, boundaryWeights, functional, boxRMS, boxMaximum, side);
                    const auto base = FaceDiagonal<dim>(face, settings, boundaryWeights, baseFunctional, boxRMS, boxMaximum, 1);
                    const real factor = Math::ReconstructionGeometricWeight(functional, dim, settings.maxOrder, area, distance);
                    const real measure = dim == 2 ? side : side * side;
                    directLevels |= needsJointEvaluation(factor * factor) || !std::isfinite(measure * (factor * factor));
                    for (int derivative = 0; derivative <= modes; ++derivative)
                    {
                        const real factored = base[size_t(derivative)] * (factor * factor);
                        // Joint weight evaluation is the baseline order. In
                        // particular g and manual weights may compensate by
                        // hundreds of decades before either is squared.
                        directLevels |= needsJointEvaluation(base[size_t(derivative)]) || !std::isfinite(factored) ||
                                        ((factored == 0) != (joint[size_t(derivative)] == 0)) ||
                                        (measure * (factor * factor) == 0 && measure * joint[size_t(derivative)] != 0);
                    }
                    levelFactors.emplace(key, factor * factor);
                }
        state->directLevels = directLevels;
        std::map<std::pair<index, unsigned>, index> directIds;
        if (directLevels)
        {
            for (const auto &[key, factor] : levelFactors)
                directIds.emplace(key, index(directIds.size()));
            DNDS_check_throw_info(directIds.size() < UINT32_MAX, "Cartesian direct level interaction index exceeds uint32");
            state->couplingCount = needCoupling ? index(directIds.size()) : 0;
            if (needCoupling)
            {
                state->levelInteractions = R::Array<uint32_t>(R::RowLayout::Dense(interactionIds.size(), mesh.height + 1));
                auto write = state->levelInteractions.Write();
                const auto values = write.View();
                for (index row = 0; row < values.RowCount(); ++row)
                    std::fill(values[row].begin(), values[row].end(), 0);
                for (const auto &[key, row] : directIds)
                    values(key.first, key.second) = uint32_t(row + 1);
            }
        }
        else if (levelWeighted && needCoupling)
        {
            state->levelFactors = R::Array<real>(R::RowLayout::Dense(interactionIds.size(), mesh.height + 1));
            auto write = state->levelFactors.Write();
            const auto values = write.View();
            for (index row = 0; row < values.RowCount(); ++row)
                std::fill(values[row].begin(), values[row].end(), 0);
            for (const auto &[key, factor] : levelFactors)
                values(key.first, key.second) = factor;
        }
        state->coupling = R::Array<real>(R::RowLayout::Dense(state->couplingCount, layout.CouplingWidth()));
        const auto faceFactor = [&](index face, unsigned level)
        { return levelWeighted && !directLevels ? levelFactors.at({face, level}) : real(1); };
        const auto interactionRow = [&](index face, unsigned level)
        { return directLevels ? directIds.at({face, level}) : face; };
        const auto matrixRow = [&](index canonicalRow, unsigned level)
        { return levelWeighted ? levelIds.at({canonicalRow, level}) : canonicalRow; };
        // Only finite-class setup scratch contains A when the published
        // capability does not use it. WBAP/sampling do not assemble systems.
        const index systemCount = needSystem ? (levelWeighted ? state->levelCount : state->canonicalCount) : 0;
        std::vector<Math::SmallMatrix> systems(size_t(systemCount), Math::SmallMatrix{});
        {
            const auto basisRead = state->faceBasis.Read();
            const auto rows = basisRead.View();
            auto matrixWrite = state->matrix.Write(), couplingWrite = state->coupling.Write(), secondaryWrite = state->secondary.Write();
            const auto matrices = matrixWrite.View(), couplings = couplingWrite.View(), secondaries = secondaryWrite.View();
            // Setup scratch scales with the finite oriented interaction catalog,
            // not local cell count. Fallback adds its represented level key.
            std::vector<Math::SmallMatrix> faceMatrices(needSystem ? (directLevels ? directIds.size() : interactionIds.size()) : 0);
            std::vector<Math::CartesianStencilFace> interactions(interactionIds.size());
            for (const auto &[face, row] : interactionIds)
            {
                interactions[size_t(row)] = face;
                if (needSystem && !directLevels)
                    faceMatrices[size_t(row)] = AssembleFace<dim>(face, settings, inputRule, rows, couplings, row, needCoupling,
                                                                  boundaryWeights, baseFunctional, boxRMS, boxMaximum);
                if (capabilities.wbap)
                    AssembleSecondary<dim>(face, state->basis, secondaries, row);
            }
            for (const auto &[key, row] : directIds)
                faceMatrices[size_t(row)] = AssembleFace<dim>(interactions[size_t(key.first)], settings, inputRule, rows, couplings, row, needCoupling,
                                                              boundaryWeights, functional, boxRMS, boxMaximum,
                                                              std::ldexp(mesh.root.side, -int(key.second)));
            const auto assemble = [&](index canonicalRow, unsigned level)
            {
                const index row = matrixRow(canonicalRow, level);
                Math::SmallMatrix A = Math::SmallMatrix::Zero(modes, modes);
                const auto &signature = canonical[size_t(canonicalRow)];
                for (unsigned face = 0; face < signature.size; ++face)
                {
                    const index interaction = interactionIds.at(signature.faces[face]);
                    A += faceFactor(interaction, level) * faceMatrices[size_t(interactionRow(interaction, level))];
                }
                systems[size_t(row)] = A;
                if (state->hasMatrix)
                    for (int j = 0; j < modes; ++j)
                        for (int i = 0; i < modes; ++i)
                            matrices(row, i + modes * j) = A(i, j);
            };
            if (levelWeighted)
                for (const auto &[key, row] : levelIds)
                    assemble(key.first, key.second);
            else
                for (index row = 0; needSystem && row < index(canonical.size()); ++row)
                    assemble(row, 0);
        }
        if (needSystem)
        {
            // This validation is independent of inverse preparation. Raw-only
            // plans must also reject unrepresentable physical operators. Visit
            // each requested class/level, not one numerical record per cell.
            const auto couplingRead = state->coupling.Read();
            const auto couplings = couplingRead.View();
            const auto basisRead = state->faceBasis.Read();
            const auto rows = basisRead.View();
            for (const auto &[canonicalRow, level] : systemLevels)
            {
                const real side = std::ldexp(mesh.root.side, -int(level));
                const real measure = dim == 2 ? side : side * side;
                DNDS_check_throw_info(std::isfinite(measure) && measure > 0,
                                      "Cartesian reconstruction face scale is not representable");
                DNDS_check_throw_info((measure * systems[size_t(matrixRow(canonicalRow, level))]).allFinite(),
                                      "Cartesian physical reconstruction system is not finite");
                if (!needCoupling)
                    continue;
                const auto &signature = canonical[size_t(canonicalRow)];
                for (unsigned faceOrdinal = 0; faceOrdinal < signature.size; ++faceOrdinal)
                {
                    const auto &face = signature.faces[faceOrdinal];
                    const index interaction = interactionIds.at(face);
                    const index row = interactionRow(interaction, level);
                    const real weightedMeasure = measure * faceFactor(interaction, level);
                    DNDS_check_throw_info(std::isfinite(weightedMeasure), "Cartesian physical face weight is not representable");
                    for (int column = 0; column < layout.CouplingWidth(); ++column)
                        DNDS_check_throw_info(std::isfinite(weightedMeasure * couplings(row, column)),
                                              "Cartesian physical face coupling is not finite");
                    if (face.role == Math::CartesianFaceRole::Interior)
                        continue;
                    const real factor = weightedMeasure * couplings(row, modes * modes + modes);
                    const index offset = View::FaceTemplate(EncodeFace<dim>(face)) * inputRule.RowCount();
                    for (index q = 0; q < inputRule.RowCount(); ++q)
                    {
                        for (int mode = 0; mode < modes; ++mode)
                        {
                            const real value = rows(offset + q, mode);
                            DNDS_check_throw_info(std::isfinite(factor * inputRule(q, 3) * value),
                                                  "Cartesian physical boundary injection is not finite");
                        }
                    }
                }
            }
        }
        if (needSpectrum)
        {
            auto inverseWrite = state->inverse.Write();
            const auto inverses = inverseWrite.View();
            for (const auto &[key, row] : levelIds)
            {
                const real side = std::ldexp(mesh.root.side, -int(key.second));
                const real measure = dim == 2 ? side : side * side;
                DNDS_check_throw_info(std::isfinite(measure) && measure > 0, "Cartesian reconstruction face scale is not representable");
                const Math::SmallMatrix A = measure * systems[size_t(matrixRow(key.first, key.second))];
                Math::SmallMatrix inverse;
                DNDS_check_throw_info(A.allFinite(), "Cartesian physical reconstruction system is not finite");
                const auto diagnostics = HardEigen::EigenSVDInverse(A, inverse, settings.svdTolerance, settings.svdAbsoluteTolerance);
                if (needInverse)
                    for (int j = 0; j < modes; ++j)
                        for (int i = 0; i < modes; ++i)
                            inverses(row, i + modes * j) = inverse(i, j);
                if (capabilities.inverseDiagnostics)
                {
                    const int column = layout.DiagnosticsColumn();
                    inverses(row, column) = real(diagnostics.rank);
                    inverses(row, column + 1) = diagnostics.rawCondition;
                    inverses(row, column + 2) = diagnostics.retainedCondition;
                    inverses(row, column + 3) = diagnostics.relativeCutoff;
                }
            }
        }
        if (needGeometry)
        {
            state->lookup.SetName("CFV/CartesianVR/rawLookup", DNDS_ALLOCATION_SITE());
            state->boundaryZones.SetName("CFV/CartesianVR/boundaryPalette", DNDS_ALLOCATION_SITE());
        }
        if (state->hasMatrix)
            state->matrix.SetName(levelWeighted ? "CFV/CartesianVR/levelA" : "CFV/CartesianVR/canonicalA", DNDS_ALLOCATION_SITE());
        if (needSpectrum)
            state->inverse.SetName(needInverse ? "CFV/CartesianVR/levelInverse" : "CFV/CartesianVR/levelSpectrum", DNDS_ALLOCATION_SITE());
        if (needCoupling)
        {
            state->coupling.SetName("CFV/CartesianVR/faceCoupling", DNDS_ALLOCATION_SITE());
            state->rule.SetName("CFV/CartesianVR/referenceRule", DNDS_ALLOCATION_SITE());
            if (directLevels)
                state->levelInteractions.SetName("CFV/CartesianVR/directLevelInteractions", DNDS_ALLOCATION_SITE());
            else if (levelWeighted)
                state->levelFactors.SetName("CFV/CartesianVR/levelFactors", DNDS_ALLOCATION_SITE());
        }
        if (capabilities.wbap)
            state->secondary.SetName("CFV/CartesianVR/faceSecondary", DNDS_ALLOCATION_SITE());
        // Injection uses only values, which agree in either frame. Radial
        // systems contract root-frame derivatives during each application.
        if (!parameters.identityAxes)
        {
            if (radial && needSystem)
            {
                state->radialRootBasis = std::move(state->faceBasis);
                state->radialRootBasis.SetName("CFV/Cartesian/radialRootBasis", DNDS_ALLOCATION_SITE());
                state->faceBasis = R::Array<real>(tableLayout);
            }
            FillFaceTable<dim>(state->faceBasis, parameters, inputRule);
        }
        state->faceBasis.SetName("CFV/Cartesian/referenceFaceBasis", DNDS_ALLOCATION_SITE());
        return CartesianReconstructionBank(std::move(state));
    }

    template <int dim>
    CartesianReconstructionBank<dim>::Read::Read(std::shared_ptr<const State> state, R::ExecutionContext context)
        : _state(std::move(state)), _lookup(_state->lookup.Read(context)), _levelInteractions(_state->levelInteractions.Read(context)),
          _boundaryZones(_state->boundaryZones.Read(context)), _matrix(_state->matrix.Read(context)),
          _inverse(_state->inverse.Read(context)), _coupling(_state->coupling.Read(context)), _rule(_state->rule.Read(context)),
          _secondary(_state->secondary.Read(context)), _levelFactors(_state->levelFactors.Read(context)),
          _faceBasis((_state->radialRootBasis.RowCount() ? _state->radialRootBasis : _state->faceBasis).Read(context))
    {
        _view.lookup = _lookup.View();
        _view.levelInteractions = _levelInteractions.View();
        _view.boundaryZones = Geom::ReadGeometryRows<3>(_boundaryZones);
        _view.matrix = _matrix.View();
        _view.inverse = _inverse.View();
        _view.coupling = _coupling.View();
        _view.rule = Geom::ReadGeometryRows<4>(_rule);
        _view.secondary = _secondary.View();
        _view.levelFactors = _levelFactors.View();
        _view.basis = _state->basis;
        _view.faceBasis = _faceBasis.View();
        _view.modes = _state->modes;
        _view.degree = _state->degree;
        _view.hasMatrix = _state->hasMatrix;
        _view.hasInverse = _state->hasInverse;
        _view.hasCoupling = _state->hasCoupling;
        _view.hasSecondary = _state->hasSecondary;
        _view.hasDiagnostics = _state->hasDiagnostics;
        _view.levelWeighted = _state->levelWeighted;
        _view.directLevels = _state->directLevels;
        _view.canonicalCount = _state->canonicalCount;
        _view.interactionCount = _state->interactionCount;
        _view.spectrumCount = _state->spectrumCount;
        _view.levelCount = _state->levelCount;
        _view.couplingCount = _state->couplingCount;
        _view.height = _state->height;
        _view.rootSide = _state->rootSide;
        _view.publicationIdentity = _state->publicationIdentity;
        _view.activityIdentity = _state->activityIdentity;
        _view.ValidateDevice(context.device);
    }
    template <int dim>
    typename CartesianReconstructionBank<dim>::Read CartesianReconstructionBank<dim>::AcquireRead(R::ExecutionContext context) const
    {
        DNDS_check_throw_info(_state, "Cartesian reconstruction bank was moved");
        return Read(_state, context);
    }
    template <int dim>
    CartesianReconstructionBank<dim> CartesianReconstructionBank<dim>::Placed(R::Device device, R::ExecutionContext context) const
    {
        DNDS_check_throw_info(_state && context.device == device, "Cartesian bank placement context differs");
        if (Device() == device)
            return *this;
        auto target = std::make_shared<State>();
        target->lookup = _state->lookup.To(device, context);
        target->levelInteractions = _state->levelInteractions.To(device, context);
        target->boundaryZones = _state->boundaryZones.To(device, context);
        target->matrix = _state->matrix.To(device, context);
        target->inverse = _state->inverse.To(device, context);
        target->coupling = _state->coupling.To(device, context);
        target->rule = _state->rule.To(device, context);
        target->secondary = _state->secondary.To(device, context);
        target->levelFactors = _state->levelFactors.To(device, context);
        target->basis = _state->basis;
        target->rootBasis = _state->rootBasis.To(device, context);
        target->faceBasis = _state->faceBasis.To(device, context);
        if (_state->radialRootBasis.RowCount())
            target->radialRootBasis = _state->radialRootBasis.To(device, context);
        target->modes = _state->modes;
        target->degree = _state->degree;
        target->hasMatrix = _state->hasMatrix;
        target->hasInverse = _state->hasInverse;
        target->hasCoupling = _state->hasCoupling;
        target->hasSecondary = _state->hasSecondary;
        target->hasDiagnostics = _state->hasDiagnostics;
        target->levelWeighted = _state->levelWeighted;
        target->directLevels = _state->directLevels;
        target->canonicalCount = _state->canonicalCount;
        target->interactionCount = _state->interactionCount;
        target->spectrumCount = _state->spectrumCount;
        target->levelCount = _state->levelCount;
        target->couplingCount = _state->couplingCount;
        target->height = _state->height;
        target->rootSide = _state->rootSide;
        target->publicationIdentity = _state->publicationIdentity;
        target->activityIdentity = _state->activityIdentity;
        return CartesianReconstructionBank(std::move(target));
    }
    template <int dim>
    void CartesianReconstructionBank<dim>::ValidateFor(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh) const
    {
        DNDS_check_throw_info(_state && mesh.publicationIdentity == _state->publicationIdentity && mesh.height == _state->height &&
                                  mesh.root.side == _state->rootSide,
                              "Cartesian reconstruction bank belongs to another mesh publication/root scale");
    }
    template <int dim>
    void CartesianReconstructionBank<dim>::ValidateFor(const CartesianNumericalTopologyView<dim> &topology) const
    {
        ValidateFor(topology.mesh);
        DNDS_check_throw_info((topology.implicitAllActive ? nullptr : topology.activeFaces.publicationIdentity) == _state->activityIdentity,
                              "Cartesian reconstruction bank belongs to another active-domain publication");
    }
    template <int dim>
    const R::Array<Math::CartesianTaylorBasisParameters> &CartesianReconstructionBank<dim>::RootBasis() const { return _state->rootBasis; }
    template <int dim>
    const R::Array<real> &CartesianReconstructionBank<dim>::ReferenceFaceBasis() const { return _state->faceBasis; }
    template <int dim>
    R::Device CartesianReconstructionBank<dim>::Device() const { return _state->lookup.GetDevice(); }
    template <int dim>
    index CartesianReconstructionBank<dim>::RawCount() const { return _state->lookup.RowCount(); }
    template <int dim>
    index CartesianReconstructionBank<dim>::CanonicalCount() const { return _state->canonicalCount; }
    template <int dim>
    index CartesianReconstructionBank<dim>::InverseCount() const { return _state->hasInverse ? _state->spectrumCount : 0; }
    template <int dim>
    index CartesianReconstructionBank<dim>::SpectrumCount() const { return _state->spectrumCount; }
    template <int dim>
    index CartesianReconstructionBank<dim>::InteractionCount() const { return _state->interactionCount; }
    template <int dim>
    ReconstructionStorageReport CartesianReconstructionBank<dim>::StorageReport() const
    {
        ReconstructionStorageReport result;
        std::set<uint64_t> identities;
        const auto add = [&](const char *name, const auto &array)
        {
            using Value = typename std::decay_t<decltype(array)>::value_type;
            const uint64_t payload = uint64_t(array.RowCount()) * array.Layout().Width() * sizeof(Value);
            uint64_t allocation = 0;
            std::set<uint64_t> tableIds;
            array.SharedStorage()->VisitAllocations([&](uint64_t identity, size_t bytes, auto)
                                                    {
                if (tableIds.insert(identity).second) allocation += bytes;
                if (identities.insert(identity).second) result.retainedAllocationBytes += bytes; });
            result.tables.push_back({name, true, payload, allocation});
            result.retainedPayloadBytes += payload;
        };
        add("Cartesian/rootBasis", _state->rootBasis);
        add("Cartesian/referenceFaceBasis", _state->faceBasis);
        if (_state->radialRootBasis.RowCount())
            add("Cartesian/radialRootBasis", _state->radialRootBasis);
        if (_state->hasMatrix || _state->hasInverse || _state->hasCoupling || _state->hasSecondary || _state->hasDiagnostics)
        {
            add("Cartesian/rawLookup", _state->lookup);
            if (_state->boundaryZones.RowCount())
                add("Cartesian/boundaryPalette", _state->boundaryZones);
        }
        if (_state->hasMatrix)
            add(_state->levelWeighted ? "Cartesian/levelA" : "Cartesian/canonicalA", _state->matrix);
        if (_state->hasInverse || _state->hasDiagnostics)
            add(_state->hasInverse ? "Cartesian/levelInverse" : "Cartesian/levelSpectrum", _state->inverse);
        if (_state->hasCoupling)
        {
            add("Cartesian/faceCoupling", _state->coupling);
            add("Cartesian/referenceRule", _state->rule);
            if (_state->directLevels)
                add("Cartesian/directLevelInteractions", _state->levelInteractions);
            else if (_state->levelWeighted)
                add("Cartesian/levelFactors", _state->levelFactors);
        }
        if (_state->hasSecondary)
            add("Cartesian/faceSecondary", _state->secondary);
        // Standard-library unique-class scratch is not a Runtime allocation.
        result.preparationRuntimePeakBytes = result.retainedAllocationBytes;
        return result;
    }
    template class CartesianReconstructionBank<2>;
    template class CartesianReconstructionBank<3>;
}
