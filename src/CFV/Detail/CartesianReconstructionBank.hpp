#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Math/CartesianStencilTemplate.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "Geom/Cartesian/CartesianMeshView.hpp"
#include "CFV/Plans/CartesianNumericalTopology.hpp"

namespace DNDS::CFV::Detail
{
    /// Launch-only projection. The enclosing retained FV read owns the full
    /// validated activity publication; selection/receiver arrays are unused.
    struct CartesianActiveFaceArguments
    {
        Runtime::ArrayView<const uint8_t> active;
        Runtime::ArrayView<const Geom::TreeOverset::ActiveFaceIncidence> faces;
        const void *identity;
        explicit CartesianActiveFaceArguments(const Geom::TreeOverset::ActiveCellFacesView &view)
            : active(view.active), faces(view.faces), identity(view.publicationIdentity) {}
        DNDS_DEVICE_CALLABLE Geom::TreeOverset::ActiveCellFacesView Expand() const
        {
            Geom::TreeOverset::ActiveCellFacesView view;
            view.active = active;
            view.faces = faces;
            view.ownedCells = faces.RowCount();
            view.localCells = active.RowCount();
            view.publicationIdentity = identity;
            return view;
        }
    };

    /// Transient geometric lookup result, never a per-cell publication.
    /// measure=h^(d-1); inverse=-1 when no class/level spectrum was requested.
    struct CartesianReconstructionCellTemplate
    {
        index raw = -1, canonical = -1, inverse = -1;
        real measure = 0;
        index levelRow = -1;
        unsigned level = 0;
    };

    template <int dim>
    struct CartesianReconstructionBankView
    {
        using Signature = Math::CartesianStencilSignature<dim>;
        static constexpr int Capacity = Signature::Capacity;
        static constexpr int KeyWidth = 1 + Capacity;
        static constexpr int CanonicalColumn = KeyWidth;
        static constexpr int ModeColumn = CanonicalColumn + 1;
        static constexpr int MaxModes = dim == 2 ? 9 : 19;
        Runtime::ArrayView<const uint32_t> lookup, levelInteractions;
        /// Sorted zone, finite class, mirror flag. Zone labels are not classes.
        Runtime::ArrayView<const int32_t> boundaryZones;
        Runtime::ArrayView<const real> matrix, inverse, coupling, rule, secondary, levelFactors;
        /// All patches in original side order. Injection reads the mean-free
        /// values. Radial contractions also use normalized root derivatives.
        Runtime::ArrayView<const real> faceBasis;
        Math::TaylorBasisParameters basis;
        static constexpr int Patches = 1 + (1 << (dim - 1));
        static constexpr int FaceTemplates = 2 * dim * Patches;
        int modes = 0, degree = 0; // Nonconstant modes; derivative ordinals are 0..modes.
        bool hasMatrix = false, hasInverse = false, hasCoupling = false, hasSecondary = false, hasDiagnostics = false;
        bool levelWeighted = false, directLevels = false;
        index canonicalCount = 0, interactionCount = 0, spectrumCount = 0, levelCount = 0, couplingCount = 0;
        unsigned height = 0;
        real rootSide = 0;
        const void *publicationIdentity = nullptr;
        const void *activityIdentity = nullptr;

        DNDS_DEVICE_CALLABLE int SignColumn() const { return ModeColumn + modes; }
        DNDS_DEVICE_CALLABLE int FaceColumn() const { return SignColumn() + modes; }
        DNDS_DEVICE_CALLABLE int InverseColumn() const { return FaceColumn() + Capacity; }
        DNDS_DEVICE_CALLABLE int CouplingWidth() const { return modes * modes + modes + 1; }
        DNDS_DEVICE_CALLABLE int DiagnosticsColumn() const { return hasInverse ? modes * modes : 0; }
        DNDS_DEVICE_CALLABLE int InverseWidth() const
        {
            return hasInverse || hasDiagnostics ? DiagnosticsColumn() + (hasDiagnostics ? 4 : 0) : modes * modes;
        }

        void ValidateDevice(Runtime::Device expected) const
        {
            Runtime::ValidateViewDevices(expected, lookup, levelInteractions, boundaryZones, matrix, inverse, coupling, rule, secondary, levelFactors, faceBasis);
            DNDS_check_throw_info(publicationIdentity && degree >= 1 && degree <= 3 &&
                                      modes > 0 && modes <= MaxModes && basis.dimension == dim &&
                                      basis.degree == degree && basis.size == modes + 1 &&
                                      lookup.Width() == InverseColumn() + (hasInverse || hasDiagnostics || (levelWeighted && hasMatrix) ? height + 1 : 0) &&
                                      boundaryZones.Width() == 3 &&
                                      matrix.Width() == modes * modes && inverse.Width() == InverseWidth() &&
                                      coupling.Width() == CouplingWidth() && rule.Width() == 4 &&
                                      faceBasis.Width() == modes * (modes + 1) && faceBasis.ElementStride() == 1 &&
                                      faceBasis.RowCount() > 0 && faceBasis.RowCount() % FaceTemplates == 0 &&
                                      (!hasCoupling || faceBasis.RowCount() == FaceTemplates * rule.RowCount()) &&
                                      secondary.Width() == modes * modes &&
                                      canonicalCount >= 0 && interactionCount >= 0 && spectrumCount >= 0 && levelCount >= 0 && couplingCount >= 0 &&
                                      (!directLevels || levelWeighted) &&
                                      matrix.RowCount() == (hasMatrix ? (levelWeighted ? levelCount : canonicalCount) : 0) &&
                                      inverse.RowCount() == (hasInverse || hasDiagnostics ? spectrumCount : 0) &&
                                      coupling.RowCount() == couplingCount && (hasCoupling || couplingCount == 0) &&
                                      secondary.RowCount() == (hasSecondary ? interactionCount : 0) &&
                                      levelFactors.Width() == height + 1 && levelFactors.RowCount() == (levelWeighted && !directLevels && hasCoupling ? interactionCount : 0) &&
                                      levelInteractions.Width() == height + 1 && levelInteractions.RowCount() == (directLevels && hasCoupling ? interactionCount : 0) &&
                                      (hasCoupling ? rule.RowCount() > 0 : rule.RowCount() == 0),
                                  "invalid Cartesian reconstruction bank views");
        }

        DNDS_DEVICE_CALLABLE uint32_t BoundaryClass(int32_t zone) const
        {
            // The direct-bank compatibility profile has one default class.
            if (!activityIdentity && boundaryZones.RowCount() == 0)
                return 1;
            index first = 0, end = boundaryZones.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                if (boundaryZones(middle, 0) < zone)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < boundaryZones.RowCount() && boundaryZones(first, 0) == zone);
            return uint32_t(boundaryZones(first, 1));
        }
        DNDS_DEVICE_CALLABLE bool Mirror(int32_t zone) const
        {
            index first = 0, end = boundaryZones.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                if (boundaryZones(middle, 0) < zone)
                    first = middle + 1;
                else
                    end = middle;
            }
            return first < boundaryZones.RowCount() && boundaryZones(first, 0) == zone && boundaryZones(first, 2);
        }

        /// Raw inactive-neighbor keys define patch geometry; the numerical
        /// incidence alone determines whether a face supplies a donor or BC.
        DNDS_DEVICE_CALLABLE uint32_t FaceToken(const CartesianNumericalTopologyView<dim> &topology,
                                                index cell, index face, rowsize slot) const
        {
            const auto &mesh = topology.mesh;
            const auto key = mesh.CellKey(cell);
            const auto patch = mesh.IntegrationFaceKey(face);
            const auto parent = mesh.FaceInParent(face, topology.Back(cell, face, slot) ? 0 : 1);
            const auto other = topology.RawOther(cell, face, slot);
            const bool rootBoundary = other == UnInitIndex;
            const bool boundary = topology.Other(cell, face, slot) == UnInitIndex;
            const auto role = rootBoundary ? Math::CartesianFaceRole::DomainBoundary : boundary ? Math::CartesianFaceRole::PhysicalSolid
                                                                                                : Math::CartesianFaceRole::Interior;
            const auto neighbor = rootBoundary ? key : mesh.CellKey(other);
            const int difference = int(neighbor.level) - int(key.level);
            const uint32_t relation = rootBoundary ? 3u : uint32_t(difference + 1);
            uint32_t mask = 0;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != patch.axis)
                {
                    bool positive = false;
                    if (!rootBoundary && difference == 1)
                        positive = patch.anchor[axis] > key.anchor[axis];
                    if (!rootBoundary && difference == -1)
                    {
                        const int64_t a = 2 * int64_t(key.anchor[axis]) + (int64_t(1) << (mesh.height - key.level));
                        const int64_t b = 2 * int64_t(neighbor.anchor[axis]) + (int64_t(1) << (mesh.height - neighbor.level));
                        positive = b > a;
                    }
                    if (positive)
                        mask |= 1u << tangent;
                    ++tangent;
                }
            return uint32_t(patch.axis) | (uint32_t(parent.boxSide % 2) << 2) | (relation << 3) | (mask << 5) |
                   (uint32_t(role) << 7) | (boundary ? BoundaryClass(topology.Zone(cell, face, slot)) << 9 : 0) |
                   (other == cell ? 1u << 17 : 0);
        }

        DNDS_DEVICE_CALLABLE static uint32_t FaceToken(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                                                       index cell, index face)
        {
            CartesianReconstructionBankView compatibility;
            // A face-only query has no unique answer for a self-periodic
            // material row. Use the topology/slot overload for that case.
            DNDS_HD_assert(mesh.FaceCells(face)[0] != mesh.FaceCells(face)[1]);
            const auto faces = mesh.CellFaces(cell);
            rowsize slot = 0;
            while (slot < faces.size() && faces[slot] != face)
                ++slot;
            DNDS_HD_assert(slot < faces.size());
            return compatibility.FaceToken(CartesianNumericalTopologyView<dim>::AllActiveGeometry(mesh), cell, face, slot);
        }

        DNDS_DEVICE_CALLABLE CartesianReconstructionCellTemplate Select(
            const CartesianNumericalTopologyView<dim> &topology, index cell, uint8_t *ordinalBySlot = nullptr) const
        {
            const auto &mesh = topology.mesh;
            DNDS_HD_assert(mesh.publicationIdentity == publicationIdentity && cell >= 0 && cell < mesh.ownedCells);
            DNDS_HD_assert(topology.IsActive(cell) && (topology.implicitAllActive ? activityIdentity == nullptr : topology.activeFaces.publicationIdentity == activityIdentity));
            std::array<uint32_t, KeyWidth> key{};
            uint8_t sortedSlots[Capacity];
            const auto faces = topology.Faces(cell);
            DNDS_HD_assert(faces.size() <= Capacity);
            key[0] = uint32_t(faces.size());
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                const uint32_t token = FaceToken(topology, cell, faces[slot], rowsize(slot));
                index position = slot;
                while (position > 0 && key[size_t(position)] > token)
                {
                    key[size_t(position + 1)] = key[size_t(position)];
                    if (ordinalBySlot)
                        sortedSlots[position] = sortedSlots[position - 1];
                    --position;
                }
                key[size_t(position + 1)] = token;
                if (ordinalBySlot)
                    sortedSlots[position] = uint8_t(slot);
            }
            if (ordinalBySlot)
                for (int ordinal = 0; ordinal < faces.size(); ++ordinal)
                    ordinalBySlot[sortedSlots[ordinal]] = uint8_t(ordinal);
            index first = 0, end = lookup.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                int comparison = 0;
                for (int column = 0; column < KeyWidth && comparison == 0; ++column)
                    comparison = lookup(middle, column) < key[column] ? -1 : lookup(middle, column) > key[column] ? 1
                                                                                                                  : 0;
                if (comparison < 0)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < lookup.RowCount());
            for (int column = 0; column < KeyWidth; ++column)
                DNDS_HD_assert(lookup(first, column) == key[column]);
            const auto level = mesh.CellKey(cell).level;
            DNDS_HD_assert(level <= height);
            // The level-row suffix addresses spectra and, for SD_Power, raw
            // systems. Geometry/WBAP alone still need neither suffix nor SVD.
            index levelRow = -1;
            if (lookup.Width() > InverseColumn())
            {
                DNDS_HD_assert(lookup(first, InverseColumn() + level) > 0);
                levelRow = index(lookup(first, InverseColumn() + level)) - 1;
            }
            const real side = mesh.CellSide(cell);
            return {first, index(lookup(first, CanonicalColumn)), hasInverse || hasDiagnostics ? levelRow : -1,
                    dim == 2 ? side : side * side, levelRow, unsigned(level)};
        }

        DNDS_DEVICE_CALLABLE CartesianReconstructionCellTemplate Select(
            const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh, index cell) const
        {
            return Select(CartesianNumericalTopologyView<dim>::AllActiveGeometry(mesh), cell);
        }

        /// Sorted raw-key ordinal, not the mesh incidence slot or global face.
        DNDS_DEVICE_CALLABLE index RawFaceOrdinal(const CartesianReconstructionCellTemplate &selected,
                                                  const CartesianNumericalTopologyView<dim> &topology,
                                                  index cell, index face, rowsize slot) const
        {
            const uint32_t token = FaceToken(topology, cell, face, slot);
            index first = 0, end = lookup(selected.raw, 0);
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                if (lookup(selected.raw, 1 + middle) < token)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < lookup(selected.raw, 0) && lookup(selected.raw, 1 + first) == token);
            return first;
        }
        DNDS_DEVICE_CALLABLE index RawFaceOrdinal(const CartesianReconstructionCellTemplate &selected,
                                                  const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                                                  index cell, index face) const
        {
            DNDS_HD_assert(mesh.FaceCells(face)[0] != mesh.FaceCells(face)[1]);
            const auto faces = mesh.CellFaces(cell);
            rowsize slot = 0;
            while (slot < faces.size() && faces[slot] != face)
                ++slot;
            DNDS_HD_assert(slot < faces.size());
            return RawFaceOrdinal(selected, CartesianNumericalTopologyView<dim>::AllActiveGeometry(mesh), cell, face, slot);
        }
        DNDS_DEVICE_CALLABLE real ModeSign(const CartesianReconstructionCellTemplate &selected, int mode) const
        {
            return lookup(selected.raw, SignColumn() + mode) ? 1 : -1;
        }
        DNDS_DEVICE_CALLABLE int CanonicalMode(const CartesianReconstructionCellTemplate &selected, int mode) const
        {
            return int(lookup(selected.raw, ModeColumn + mode));
        }
        DNDS_DEVICE_CALLABLE index CanonicalFace(const CartesianReconstructionCellTemplate &selected, index ordinal) const
        {
            // Oriented interaction rows are interned across entire stencils.
            return lookup(selected.raw, FaceColumn() + ordinal);
        }
        DNDS_DEVICE_CALLABLE index CouplingRow(const CartesianReconstructionCellTemplate &selected, index ordinal) const
        {
            const index interaction = CanonicalFace(selected, ordinal);
            if (!directLevels)
                return interaction;
            const auto row = levelInteractions(interaction, selected.level);
            DNDS_HD_assert(row > 0);
            return index(row) - 1;
        }
        DNDS_DEVICE_CALLABLE real Matrix(const CartesianReconstructionCellTemplate &selected, int row, int column) const
        {
            DNDS_HD_assert(hasMatrix);
            return selected.measure * ModeSign(selected, row) * ModeSign(selected, column) *
                   matrix(levelWeighted ? selected.levelRow : selected.canonical, CanonicalMode(selected, row) + modes * CanonicalMode(selected, column));
        }
        DNDS_DEVICE_CALLABLE real Inverse(const CartesianReconstructionCellTemplate &selected, int row, int column) const
        {
            DNDS_HD_assert(hasInverse && selected.inverse >= 0);
            return ModeSign(selected, row) * ModeSign(selected, column) *
                   inverse(selected.inverse, CanonicalMode(selected, row) + modes * CanonicalMode(selected, column));
        }
        DNDS_DEVICE_CALLABLE real Coupling(const CartesianReconstructionCellTemplate &selected, index ordinal, int row, int column) const
        {
            return Coupling(selected, ordinal, row, column, FaceMeasure(selected, ordinal));
        }
        /// Transient per-face factor: callers cache it across component/mode
        /// loops. The table is shared by interaction and logical level only.
        DNDS_DEVICE_CALLABLE real FaceMeasure(const CartesianReconstructionCellTemplate &selected, index ordinal) const
        {
            return selected.measure * (levelWeighted && !directLevels ? levelFactors(CanonicalFace(selected, ordinal), selected.level) : real(1));
        }
        DNDS_DEVICE_CALLABLE real Coupling(const CartesianReconstructionCellTemplate &selected, index ordinal, int row, int column, real faceMeasure) const
        {
            DNDS_HD_assert(hasCoupling);
            return faceMeasure * ModeSign(selected, row) * ModeSign(selected, column) *
                   coupling(CouplingRow(selected, ordinal), CanonicalMode(selected, row) + modes * CanonicalMode(selected, column));
        }
        DNDS_DEVICE_CALLABLE real Mean(const CartesianReconstructionCellTemplate &selected, index ordinal, int row) const
        {
            return Mean(selected, ordinal, row, FaceMeasure(selected, ordinal));
        }
        DNDS_DEVICE_CALLABLE real Mean(const CartesianReconstructionCellTemplate &selected, index ordinal, int row, real faceMeasure) const
        {
            DNDS_HD_assert(hasCoupling);
            return faceMeasure * ModeSign(selected, row) * coupling(CouplingRow(selected, ordinal), modes * modes + CanonicalMode(selected, row));
        }
        /// Nonconstant Taylor coefficients of the donor polynomial in the
        /// receiver's root frame. All donor modes participate before selecting
        /// the receiver order. No physical solution-vector reflection is done.
        /// A root boundary uses xi'_normal=2*side-xi_normal, i.e. the reflected
        /// self polynomial; the limiter independently chooses mirrored zones.
        DNDS_DEVICE_CALLABLE real Secondary(const CartesianReconstructionCellTemplate &selected, index ordinal, int row, int column) const
        {
            DNDS_HD_assert(hasSecondary && row >= 0 && row < modes && column >= 0 && column < modes);
            return ModeSign(selected, row) * ModeSign(selected, column) *
                   secondary(CanonicalFace(selected, ordinal), CanonicalMode(selected, row) + modes * CanonicalMode(selected, column));
        }
        /// A negative level difference encodes the coarse donor's center
        /// relative to the receiver. Its subface bits point the opposite way.
        DNDS_DEVICE_CALLABLE static unsigned FaceTemplate(uint32_t token, bool donor = false)
        {
            const unsigned side = 2 * (token & 3u) + (((token >> 2) & 1u) ^ unsigned(donor));
            const unsigned relation = (token >> 3) & 3u;
            constexpr unsigned mask = (1u << (dim - 1)) - 1;
            const unsigned patch = ((token >> 5) & mask) ^ (donor ? mask : 0u);
            return side * Patches + (relation == (donor ? 0u : 2u) ? patch + 1 : 0u);
        }
        DNDS_DEVICE_CALLABLE real Injection(const CartesianReconstructionCellTemplate &selected, index ordinal, index q, int row) const
        {
            return Injection(selected, ordinal, q, row, FaceMeasure(selected, ordinal));
        }
        DNDS_DEVICE_CALLABLE real Injection(const CartesianReconstructionCellTemplate &selected, index ordinal, index q, int row, real faceMeasure) const
        {
            DNDS_HD_assert(hasCoupling);
            const auto token = lookup(selected.raw, 1 + ordinal);
            DNDS_HD_assert(((token >> 7) & 3u) != uint32_t(Math::CartesianFaceRole::Interior) && q >= 0 && q < rule.RowCount());
            const real value = faceBasis(FaceTemplate(token) * rule.RowCount() + q, row);
            return faceMeasure * coupling(CouplingRow(selected, ordinal), modes * modes + modes) * rule(q, 3) * value;
        }
        DNDS_DEVICE_CALLABLE int Rank(const CartesianReconstructionCellTemplate &selected) const
        {
            DNDS_HD_assert(hasDiagnostics && selected.inverse >= 0);
            return int(inverse(selected.inverse, DiagnosticsColumn()));
        }
        /// The same class/level SVD diagnostics used to filter the inverse.
        /// Diagnostics-only banks retain four values per class/level, not n*n.
        DNDS_DEVICE_CALLABLE HardEigen::SVDInverseDiagnostics Diagnostics(const CartesianReconstructionCellTemplate &selected) const
        {
            DNDS_HD_assert(hasDiagnostics && selected.inverse >= 0);
            const auto column = DiagnosticsColumn();
            return {modes, Eigen::Index(inverse(selected.inverse, column)), inverse(selected.inverse, column + 3),
                    inverse(selected.inverse, column + 1), inverse(selected.inverse, column + 2)};
        }
    };

    /// Immutable per-rank requested-class bank. No collectives or global mesh
    /// replicas; the caller coordinates setup validation across ranks. The
    /// enclosing reconstruction owner retains the source mesh publication.
    /// Degrees 1..3 use analytic Euclidean cube means and Frobenius derivative
    /// contractions for the shared isotropic functional and finite BC palette.
    /// SD_Power adds shared interaction/level factors and class/level systems;
    /// no per-cell matrix, metric, weight or cached template ID is retained.
    /// If separate factors lose representability, direct shared face/level
    /// blocks preserve jointly evaluated weights before squaring them.
    /// Optional secondary tables share oriented interactions across signatures;
    /// they contain no boundary value/vector policy. Other profiles are separate.
    template <int dim>
    class CartesianReconstructionBank
    {
        struct State;
        std::shared_ptr<const State> _state;
        explicit CartesianReconstructionBank(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        class Read
        {
            friend class CartesianReconstructionBank;
            std::shared_ptr<const State> _state;
            Runtime::Array<uint32_t>::ReadLease _lookup, _levelInteractions;
            Runtime::Array<int32_t>::ReadLease _boundaryZones;
            Runtime::Array<real>::ReadLease _matrix, _inverse, _coupling, _rule, _secondary, _levelFactors, _faceBasis;
            CartesianReconstructionBankView<dim> _view;
            Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context);

        public:
            Read(const Read &) = delete;
            Read(Read &&) noexcept = default;
            const CartesianReconstructionBankView<dim> &View() const DNDS_LIFETIME_BOUND { return _view; }
            void Complete(const Runtime::Completion &completion)
            {
                _lookup.Complete(completion);
                _levelInteractions.Complete(completion);
                _boundaryZones.Complete(completion);
                _matrix.Complete(completion);
                _inverse.Complete(completion);
                _coupling.Complete(completion);
                _rule.Complete(completion);
                _faceBasis.Complete(completion);
                _secondary.Complete(completion);
                _levelFactors.Complete(completion);
            }
        };
        /// Compatibility profile retaining raw A, inverse, coupling, rule and
        /// spectral diagnostics, plus optional secondary transforms. Production
        /// owners use the explicit capability overload to omit unused tables.
        static CartesianReconstructionBank Build(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                                                 const ReconstructionSettings &settings, const Runtime::Array<real> &faceRule,
                                                 bool secondary = false);
        static CartesianReconstructionBank Build(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                                                 const ReconstructionSettings &settings, const Runtime::Array<real> &faceRule,
                                                 const ReconstructionCapabilities &capabilities);
        static CartesianReconstructionBank Build(const CartesianNumericalTopologyView<dim> &topology,
                                                 const ReconstructionSettings &settings, const Runtime::Array<real> &faceRule,
                                                 const ReconstructionCapabilities &capabilities,
                                                 const std::vector<int> &mirrorZones = {}, bool radial = false);
        const Runtime::Array<Math::CartesianTaylorBasisParameters> &RootBasis() const;
        const Runtime::Array<real> &ReferenceFaceBasis() const;
        CartesianReconstructionBank Placed(Runtime::Device device, Runtime::ExecutionContext context) const;
        Read AcquireRead(Runtime::ExecutionContext context = {}) const;
        void ValidateFor(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh) const;
        void ValidateFor(const CartesianNumericalTopologyView<dim> &topology) const;
        void ValidateFor(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                         const Geom::TreeOverset::ActiveCellFacesView &activeFaces) const
        {
            ValidateFor(CartesianNumericalTopologyView<dim>{mesh, activeFaces});
        }
        Runtime::Device Device() const;
        index RawCount() const;
        index CanonicalCount() const;
        index InverseCount() const;
        /// Requested class/level rows serving inverse and/or diagnostics.
        index SpectrumCount() const;
        index InteractionCount() const;
        ReconstructionStorageReport StorageReport() const;
    };

    extern template class CartesianReconstructionBank<2>;
    extern template class CartesianReconstructionBank<3>;
}
