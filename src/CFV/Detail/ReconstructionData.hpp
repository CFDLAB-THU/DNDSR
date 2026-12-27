#pragma once
#include "DNDS/Runtime/Array/RowSelection.hpp"

#include "DNDS/Core/RowRanges.hpp"

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "CFV/Math/PolynomialReconstruction.hpp"
#include "CFV/Math/TaylorBasis.hpp"
#include "CFV/Math/PeriodicFrame.hpp"
#include "Geom/Access/EntityWorkPartition.hpp"
#include "Geom/Access/CellFaceIncidence.hpp"
#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include "Geom/Cartesian/CartesianActiveSpace.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/TreeOverset/ActiveCellFaces.hpp"
#include "Geom/Quadratures/QuadratureBase.hpp"
#include "DNDS/Core/OMP.hpp"
#include <mutex>

namespace DNDS::CFV::Detail
{
    /// Stable logical plan identity independent of host/device payload lifetime.
    struct ReconstructionIdentity
    {
    };
    /// Array-backed geometry payload. Only the unstructured alternative owns these arrays.
    struct UnstructuredFiniteVolumeData
    {
        ssp<Geom::UnstructuredMesh> mesh;
        Runtime::VersionStamp stamp;
        int faceIntOrder;
        // Separate semantic cell geometry arrays (no raw column packing).
        Runtime::Array<real> cellVolume;
        Runtime::Array<real> cellCent;
        Runtime::Array<real> cellBary;
        // Isotropic half-box scale for Taylor polynomial basis normalization.
        Runtime::Array<real> cellScale;
        // Principal-axis inertia maximum extent (used by DES and VR CellMax).
        Runtime::Array<real> cellMaxLenScale;
        Runtime::Array<real> cellSmoothScaleFactors; // owned cells only
        mutable std::once_flag cellFaceOffsetsOnce;
        mutable std::optional<Runtime::Array<LocalIndex>> cellFaceOffsets;
        std::optional<WallDistanceSamples> wallDistance;
        std::map<int, CellQuadrature> cellQuadratures;
        Runtime::Array<real> facePenaltyDistances{Runtime::RowLayout::Dense(0, 1)};
        // Integral (x-bary_r)*dA divided by radial volume, used by the weighted
        // divergence identity in axisymmetric Green-Gauss. Zero rows otherwise.
        Runtime::Array<real> radialMoment;
        // Face quadrature table: position[3], unit normal[3], weighted measure.
        Runtime::Array<real> faceQuadrature;
        // Separate semantic face-mean geometry arrays (independent of RHS quadrature).
        Runtime::Array<real> faceCent;
        Runtime::Array<real> faceMeanNorm;
        Runtime::Array<real> faceArea;
        QuadratureLayout faceOffsets;
        Runtime::Array<uint8_t> facePeriodicCodes;
        Runtime::Array<FacePeriodicParameters> periodicParameters;
        struct BoundaryFlags
        {
            std::vector<int> zones;
            Runtime::Array<std::uint8_t> flags;
            Runtime::Array<LocalIndex> cellStarts;
            Runtime::Array<std::uint8_t>::ReadLease flagsRead;
            Runtime::Array<LocalIndex>::ReadLease startsRead;
            Runtime::Array<real>::ReadLease normalsRead;

            BoundaryFlags(std::vector<int> selectedZones, Runtime::Array<std::uint8_t> values, Runtime::Array<LocalIndex> starts,
                          const Runtime::Array<real> &normals, Runtime::ExecutionContext context)
                : zones(std::move(selectedZones)), flags(std::move(values)), cellStarts(std::move(starts)), flagsRead(flags.Read(context)),
                  startsRead(cellStarts.Read(context)), normalsRead(normals.Read(context))
            {
                flags.SetName("CFV/boundary/flags", DNDS_ALLOCATION_SITE());
                cellStarts.SetName("CFV/boundary/cellStarts", DNDS_ALLOCATION_SITE());
            }
            BoundaryFaceFlagsView View() const
            {
                return {flagsRead.View<Runtime::FixedRows<1>>().data, startsRead.View<Runtime::FixedRows<1>>().data,
                        normalsRead.View<Runtime::FixedRows<3>>().data};
            }
        };
        std::shared_ptr<const BoundaryFlags> boundaryFlags;
        /// Canonical incidence-only placement. It shares host native arrays
        /// and copies only the requested topology when placed on a device.
        /// Operator read scopes pin the source generation through queued use.
        std::optional<Geom::CellFaceIncidenceStorage> topology;
        UnstructuredFiniteVolumeData(ssp<Geom::UnstructuredMesh> m, int faceOrder)
            : mesh(std::move(m)), stamp(mesh->versions.Stamp(Runtime::Change::Topology | Runtime::Change::Geometry |
                                                             Runtime::Change::Distribution | Runtime::Change::Layout)),
              faceIntOrder(faceOrder)
        {
            topology.emplace(Geom::CellFaceIncidenceStorage::Capture(mesh));
        }
        // A new optional-attribute publication shares unchanged semantic
        // attributes. It never relabels or copies their numerical payloads.
        UnstructuredFiniteVolumeData(const UnstructuredFiniteVolumeData &source)
            : mesh(source.mesh), stamp(source.stamp), faceIntOrder(source.faceIntOrder), cellVolume(source.cellVolume), cellCent(source.cellCent),
              cellBary(source.cellBary), cellScale(source.cellScale), cellMaxLenScale(source.cellMaxLenScale),
              cellSmoothScaleFactors(source.cellSmoothScaleFactors), cellFaceOffsets(source.cellFaceOffsets),
              wallDistance(source.wallDistance), cellQuadratures(source.cellQuadratures), facePenaltyDistances(source.facePenaltyDistances),
              radialMoment(source.radialMoment), faceQuadrature(source.faceQuadrature), faceCent(source.faceCent),
              faceMeanNorm(source.faceMeanNorm), faceArea(source.faceArea), faceOffsets(source.faceOffsets),
              facePeriodicCodes(source.facePeriodicCodes), periodicParameters(source.periodicParameters),
              boundaryFlags(source.boundaryFlags), topology(source.topology) {}
        UnstructuredFiniteVolumeData(const UnstructuredFiniteVolumeData &source, Runtime::Device device, Runtime::ExecutionContext context)
            : mesh(source.mesh), stamp(source.stamp), faceIntOrder(source.faceIntOrder),
              cellVolume(source.cellVolume.To(device, context)),
              cellCent(source.cellCent.To(device, context)),
              cellBary(source.cellBary.To(device, context)),
              cellScale(source.cellScale.To(device, context)),
              cellMaxLenScale(source.cellMaxLenScale.To(device, context)),
              cellSmoothScaleFactors(source.cellSmoothScaleFactors.To(device, context)),
              radialMoment(source.radialMoment.To(device, context)),
              faceQuadrature(source.faceQuadrature.To(device, context)),
              faceCent(source.faceCent.To(device, context)),
              faceMeanNorm(source.faceMeanNorm.To(device, context)),
              faceArea(source.faceArea.To(device, context)),
              faceOffsets(source.faceOffsets.To(device, context)),
              facePeriodicCodes(source.facePeriodicCodes.To(device, context)),
              periodicParameters(source.periodicParameters.To(device, context)),
              topology(source.topology ? std::make_optional(source.topology->Placed(device, context)) : std::nullopt)
        {
            if (source.boundaryFlags)
                boundaryFlags = std::make_shared<BoundaryFlags>(source.boundaryFlags->zones, source.boundaryFlags->flags.To(device, context),
                                                                source.boundaryFlags->cellStarts.To(device, context), faceMeanNorm, context);
            if (source.cellFaceOffsets)
            {
                cellFaceOffsets.emplace(source.cellFaceOffsets->To(device, context));
                cellFaceOffsets->SetName("CFV/metrics/cellFaceOffsets", DNDS_ALLOCATION_SITE());
            }
            for (const auto &[order, rule] : source.cellQuadratures)
                cellQuadratures.emplace(order, rule.Placed(device, context));
            if (source.wallDistance)
                wallDistance = source.wallDistance->Placed(device, context,
                                                           &cellQuadratures.at(source.wallDistance->IntegrationOrder()).PointLayout(),
                                                           source.wallDistance->IntegrationOrder() == faceIntOrder ? &faceOffsets : nullptr);
            facePenaltyDistances = source.facePenaltyDistances.To(device, context);
            facePenaltyDistances.SetName("CFV/metrics/facePenaltyDistances", DNDS_ALLOCATION_SITE());
            cellVolume.SetName("CFV/metrics/cellVolume", DNDS_ALLOCATION_SITE());
            cellCent.SetName("CFV/metrics/cellCent", DNDS_ALLOCATION_SITE());
            cellBary.SetName("CFV/metrics/cellBary", DNDS_ALLOCATION_SITE());
            cellScale.SetName("CFV/metrics/cellScale", DNDS_ALLOCATION_SITE());
            cellMaxLenScale.SetName("CFV/metrics/cellMaxLenScale", DNDS_ALLOCATION_SITE());
            cellSmoothScaleFactors.SetName("CFV/metrics/cellSmoothScaleFactors", DNDS_ALLOCATION_SITE());
            radialMoment.SetName("CFV/metrics/radialMoment", DNDS_ALLOCATION_SITE());
            faceQuadrature.SetName("CFV/metrics/faceQuadrature", DNDS_ALLOCATION_SITE());
            faceCent.SetName("CFV/metrics/faceCent", DNDS_ALLOCATION_SITE());
            faceMeanNorm.SetName("CFV/metrics/faceMeanNorm", DNDS_ALLOCATION_SITE());
            faceArea.SetName("CFV/metrics/faceArea", DNDS_ALLOCATION_SITE());
            faceOffsets.SetName("CFV/metrics/faceOffsets", DNDS_ALLOCATION_SITE());
            facePeriodicCodes.SetName("CFV/metrics/facePeriodicCodes", DNDS_ALLOCATION_SITE());
            periodicParameters.SetName("CFV/metrics/periodicParameters", DNDS_ALLOCATION_SITE());
        }
    };
    /// Compact Cartesian payload. Reference rules are shared by every cell and
    /// face, and never expand to a per-entity metric or quadrature table.
    template <int dim>
    struct CartesianFiniteVolumeData
    {
        Geom::Cartesian::CartesianActiveSpace<dim> projected;
        Geom::Cartesian::CartesianSolidMask<dim> solid;
        Geom::TreeOverset::ActiveCellFaces numericalFaces;
        Runtime::Array<Geom::Cartesian::SolidCellRecord> records;
        Runtime::Array<real> faceRule, cellRule;
        std::map<int, CellQuadrature> cellQuadratures;
        std::optional<WallDistanceSamples> wallDistance;
        bool hasFacePenaltyDistances = false, axisymmetric = false;
        // Rank-local extrema validate later optional rules without scanning or
        // downloading placed keys. This is constant-size setup metadata.
        std::array<real, 2> cellJacobianRange{};
        index faces;
        UniformQuadratureView<LocalIndex> facePoints, cellPoints;

        void SetSolid(Geom::Cartesian::CartesianSolidMask<dim> material, Geom::TreeOverset::ActiveCellFaces projectedFaces)
        {
            solid = std::move(material);
            numericalFaces = std::move(projectedFaces);
            const auto &numbering = projected.Numbering();
            const auto read = solid.AcquireRead();
            const auto source = read.View().records;
            records = Runtime::BuildArrayRows<Geom::Cartesian::SolidCellRecord>(
                size_t(numbering.Cells().NumLocal()), [](size_t)
                { return size_t(1); },
                [&](size_t row, auto out)
                { out[0] = source(numbering.CellToLeaf(index(row)), 0); }, 1);
            records.SetName("CFV/Cartesian/solidRecords", DNDS_ALLOCATION_SITE());
        }
        CartesianFiniteVolumeData(Geom::Cartesian::CartesianActiveSpace<dim> source,
                                  Geom::Cartesian::CartesianSolidMask<dim> activity,
                                  Geom::TreeOverset::ActiveCellFaces projectedFaces,
                                  Runtime::Array<real> face, Runtime::Array<real> cell, index faceCount)
            : projected(std::move(source)), solid(activity), numericalFaces(projectedFaces),
              faceRule(std::move(face)), cellRule(std::move(cell)), faces(faceCount),
              facePoints(UniformQuadratureView<LocalIndex>::Create(faces, faceRule.RowCount(), projected.GetDevice())),
              cellPoints(UniformQuadratureView<LocalIndex>::Create(projected.Numbering().Cells().NumLocal(), cellRule.RowCount(), projected.GetDevice()))
        {
            SetSolid(std::move(activity), std::move(projectedFaces));
        }
        CartesianFiniteVolumeData(const CartesianFiniteVolumeData &source, Runtime::Device device, Runtime::ExecutionContext context)
            : projected(source.projected.Placed(device, context)), solid(source.solid),
              numericalFaces(source.numericalFaces.Placed(device, context)), records(source.records.To(device, context)), faceRule(source.faceRule.To(device, context)),
              cellRule(source.cellRule.To(device, context)), faces(source.faces),
              facePoints(UniformQuadratureView<LocalIndex>::Create(faces, faceRule.RowCount(), device)),
              cellPoints(UniformQuadratureView<LocalIndex>::Create(projected.Numbering().Cells().NumLocal(), cellRule.RowCount(), device))
        {
            hasFacePenaltyDistances = source.hasFacePenaltyDistances;
            axisymmetric = source.axisymmetric;
            cellJacobianRange = source.cellJacobianRange;
            for (const auto &[order, rule] : source.cellQuadratures)
                cellQuadratures.emplace(order, rule.Placed(device, context));
            if (source.wallDistance)
                wallDistance.emplace(source.wallDistance->Placed(device, context));
        }
    };

    /// One immutable FV publication and one numerical field/halo identity.
    /// Backend dispatch remains below the public FiniteVolumePlan facade.
    struct FiniteVolumeData
    {
        using Payload = std::variant<UnstructuredFiniteVolumeData, CartesianFiniteVolumeData<2>, CartesianFiniteVolumeData<3>>;
        using BoundaryFlags = UnstructuredFiniteVolumeData::BoundaryFlags;
        Payload payload;
        Geom::EntitySpace cells;
        std::shared_ptr<Runtime::CommunicationContext> communication;
        Algebra::DofSpace dofs;
        std::optional<Runtime::RowTransferPlan> halo;
        mutable std::once_flag partitionOnce;
        mutable std::optional<Geom::EntityWorkPartition> workPartition;
        mutable std::optional<OversetCellRows> oversetRows;
        int dim, intOrder, faceIntOrder, geometryOrder;
        bool axisymmetric;
        FiniteVolumeMetricOptions options;
        // Keep the host publication for setup identity and partition
        // construction. Numerical reads borrow only the placed view.
        std::shared_ptr<const Geom::TreeOverset::ActiveCellFaces> placedActivity;

        FiniteVolumeData(ssp<Geom::UnstructuredMesh> mesh, int order, int faceOrder, int geomOrder, bool axis,
                         std::shared_ptr<Runtime::CommunicationContext> context)
            : payload(std::in_place_type<UnstructuredFiniteVolumeData>, mesh, faceOrder),
              cells(mesh->Entities(Geom::EntityKind::Cell)), communication(std::move(context)),
              dofs(communication, cells.NumOwned(), cells.NumGhost(), "FV cells"), dim(mesh->getDim()),
              intOrder(order), faceIntOrder(faceOrder), geometryOrder(geomOrder), axisymmetric(axis) {}
        template <int dimension>
        FiniteVolumeData(Geom::Cartesian::CartesianActiveSpace<dimension> space,
                         Geom::TreeOverset::ActiveCellFaces numericalFaces,
                         Geom::Cartesian::CartesianSolidMask<dimension> solid, FiniteVolumeMetricOptions settings,
                         Runtime::Array<real> faceRule, Runtime::Array<real> cellRule, index faces,
                         std::shared_ptr<Runtime::CommunicationContext> context)
            : payload(std::in_place_type<CartesianFiniteVolumeData<dimension>>, space, std::move(solid), std::move(numericalFaces), std::move(faceRule), std::move(cellRule), faces),
              cells(space.Numbering().Cells()), communication(std::move(context)),
              dofs(communication, cells.NumOwned(), cells.NumGhost(), "FV cells"), dim(dimension),
              intOrder(settings.integrationOrder), faceIntOrder(settings.faceIntegrationOrder ? settings.faceIntegrationOrder : settings.integrationOrder),
              geometryOrder(settings.geometryOrder ? settings.geometryOrder : Geom::Elem::INT_ORDER_MAX),
              axisymmetric(settings.axisymmetric), options(std::move(settings)) {}
        FiniteVolumeData(const FiniteVolumeData &source)
            : payload(source.payload), cells(source.cells), communication(source.communication), dofs(source.dofs), halo(source.halo),
              workPartition(source.workPartition), dim(source.dim), intOrder(source.intOrder), faceIntOrder(source.faceIntOrder),
              geometryOrder(source.geometryOrder), axisymmetric(source.axisymmetric), options(source.options), placedActivity(source.placedActivity) {}
        FiniteVolumeData(const FiniteVolumeData &source, Runtime::Device device, Runtime::ExecutionContext context)
            : payload(std::visit([&](const auto &value) -> Payload
                                 { return Payload(std::in_place_type<std::decay_t<decltype(value)>>, value, device, context); }, source.payload)),
              cells(source.cells), communication(source.communication), dofs(source.dofs), halo(source.halo),
              workPartition(source.workPartition), dim(source.dim), intOrder(source.intOrder), faceIntOrder(source.faceIntOrder),
              geometryOrder(source.geometryOrder), axisymmetric(source.axisymmetric), options(source.options)
        {
            if (options.activity && device != Runtime::Device::Host())
                std::visit([&](const auto &value)
                           {
                    if constexpr (std::is_same_v<std::decay_t<decltype(value)>, UnstructuredFiniteVolumeData>)
                        placedActivity = std::make_shared<Geom::TreeOverset::ActiveCellFaces>(options.activity->Placed(device, context));
                    else
                        placedActivity = std::make_shared<Geom::TreeOverset::ActiveCellFaces>(value.numericalFaces); }, payload);
        }
        bool IsUnstructured() const { return std::holds_alternative<UnstructuredFiniteVolumeData>(payload); }
        UnstructuredFiniteVolumeData &Unstructured()
        {
            DNDS_check_throw_info(IsUnstructured(), "array-backed FV geometry requires an unstructured mesh; use the typed metric read");
            return std::get<UnstructuredFiniteVolumeData>(payload);
        }
        const UnstructuredFiniteVolumeData &Unstructured() const
        {
            DNDS_check_throw_info(IsUnstructured(), "array-backed FV geometry requires an unstructured mesh; use the typed metric read");
            return std::get<UnstructuredFiniteVolumeData>(payload);
        }
        void Validate() const
        {
            cells.Validate();
            if (options.activity)
            {
                options.activity->Validate();
                const auto &active = placedActivity ? placedActivity : options.activity;
                DNDS_check_throw_info(active->Cells().SameOrder(cells) && active->GetDevice() == Device(),
                                      "overset metric activity changed cell order or placement");
            }
            std::visit([](const auto &value)
                       {
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>, UnstructuredFiniteVolumeData>)
                    value.stamp.Validate();
                else
                {
                    const auto &leaves = value.projected.LeafSpace();
                    leaves.ValidateFor(leaves.Mesh());
                    value.solid.ValidateFor(leaves);
                    DNDS_check_throw_info(value.numericalFaces.GetDevice() == value.projected.GetDevice() &&
                                              value.numericalFaces.Cells().SameOrder(value.projected.Numbering().Cells()),
                                          "Cartesian FV activity order or placement differs");
                } }, payload);
        }
        Runtime::Device Device() const
        {
            return std::visit([](const auto &value)
                              {
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>, UnstructuredFiniteVolumeData>)
                    return value.cellVolume.GetDevice();
                else
                    return value.projected.GetDevice(); }, payload);
        }
        index NumFaces() const
        {
            return std::visit([](const auto &value) -> index
                              {
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>, UnstructuredFiniteVolumeData>)
                    return value.faceOffsets.RowCount() - 1;
                else
                    return value.faces; }, payload);
        }
    };
    /// Existing per-cell/incidence tables, owned only by the unstructured
    /// reconstruction backend. Cartesian publications select another payload
    /// directly and never instantiate these placeholder Runtime arrays.
    struct UnstructuredReconstructionData
    {
        std::optional<Runtime::Array<real>> inverseConditions;
        Runtime::Array<real> moments;
        Runtime::Array<real> faceBasis;
        // One row per owned cell-face incidence, preallocated from cell2face.
        Runtime::Array<LocalIndex> faces, boundaryOffsets;
        Runtime::Array<index> neighbors; // Uses the mesh incidence index representation.
        std::optional<Runtime::Array<real>> matrixAInvB, vectorAInvB, secondary;
        std::optional<Runtime::Array<real>> localMatrix, localInverse;
        // Unscaled blocks retain the original assembled operator even when
        // the truncated local inverse projects out small, nonzero modes.
        std::optional<Runtime::Array<real>> rawMatrixB, rawVectorB, rawBoundaryInjection;
        std::optional<Runtime::Array<float>> rawMatrixB32, localInverse32;
        /// Raw face representation reuses faces as its row mapping. This byte
        /// records the canonical parent side; side one reads B transposed.
        std::optional<Runtime::Array<uint8_t>> rawFaceSide;
        Runtime::Array<real> neighborRotation;
        /// Setup-time incidence classification. A byte avoids hot-loop matrix
        /// comparisons and distinguishes ordinary/translated faces in a mesh
        /// that also contains genuinely rotated periodic incidences.
        Runtime::Array<uint8_t> neighborRotationActive;
        // Dirichlet injection already multiplied by A^{-1} and quadrature weight.
        std::optional<Runtime::Array<real>> boundaryInjection;
        Runtime::Array<LocalIndex> boundaryPoints;
    };
    struct CartesianReconstructionData;
    /// Common publication identity, settings and execution-control metadata.
    /// Numerical storage belongs to exactly one concrete backend payload.
    struct ReconstructionData
    {
        using Payload = std::variant<UnstructuredReconstructionData, std::shared_ptr<const CartesianReconstructionData>>;
        Payload payload;
        std::shared_ptr<const ReconstructionIdentity> identity;
        FiniteVolumePlan metrics;
        ReconstructionSettings settings;
        ReconstructionCapabilities capabilities;
        uint64_t preparationRuntimeScratchBytes = 0;
        ReconstructionInverseDiagnostics inverseDiagnostics;
        std::optional<Geom::EntityWorkPartition> workPartition;
        Runtime::RowSelectionShape coreRows, dependentRows;
        // Inverse logical order for split SOR. Independent of physical row order.
        std::vector<LocalIndex> coreFirstPosition;
        /// Immutable logical ranges: explicit original-row chunks when
        /// sorBlockCells>0, otherwise legacy subpartitions from the mesh.
        /// Block SOR reads changing output only within its own range; neighbors
        /// in other ranges always use the frozen input, independent of timing.
        Runtime::MetadataBuffer<WorkerRowRanges> hostWorkers;
        int hostThreads = 1;
        int n, cachedDerivatives;
        bool hasRotatedPeriodicity = false;

        ReconstructionData(FiniteVolumePlan m, ReconstructionSettings s, ReconstructionCapabilities c,
                           std::shared_ptr<const CartesianReconstructionData> cartesian = {})
            : payload(cartesian ? Payload(std::in_place_type<std::shared_ptr<const CartesianReconstructionData>>, std::move(cartesian))
                                : Payload(std::in_place_type<UnstructuredReconstructionData>)),
              identity(std::make_shared<const ReconstructionIdentity>()), metrics(std::move(m)), settings(s), capabilities(c), n(Math::PolynomialSize(metrics.Dimension(), s.maxOrder) - 1),
              cachedDerivatives(metrics.IsCartesian() ? n + 1 : s.cacheDiffBase ? Math::TaylorBasis(metrics.Dimension(), s.maxOrder).DerivativeNumber(s.cacheDiffBaseOrder)
                                                                                : 0)
        {
            hostThreads = OMP::DistributedThreads();
        }
        bool IsCartesian() const { return std::holds_alternative<std::shared_ptr<const CartesianReconstructionData>>(payload); }
        UnstructuredReconstructionData &Unstructured()
        {
            DNDS_check_throw_info(!IsCartesian(), "stored reconstruction tables require the unstructured backend");
            return std::get<UnstructuredReconstructionData>(payload);
        }
        const UnstructuredReconstructionData &Unstructured() const
        {
            DNDS_check_throw_info(!IsCartesian(), "stored reconstruction tables require the unstructured backend");
            return std::get<UnstructuredReconstructionData>(payload);
        }
        const std::shared_ptr<const CartesianReconstructionData> &Cartesian() const
        {
            DNDS_check_throw_info(IsCartesian(), "Cartesian reconstruction payload requires the Cartesian backend");
            return std::get<std::shared_ptr<const CartesianReconstructionData>>(payload);
        }
        const Runtime::Array<real> &SweepMatrices() const
        {
            const auto &stored = Unstructured();
            return settings.storage.Raw() ? *stored.rawMatrixB : *stored.matrixAInvB;
        }
        const Runtime::Array<real> &SweepVectors() const
        {
            const auto &stored = Unstructured();
            return settings.storage.Raw() ? *stored.rawVectorB : *stored.vectorAInvB;
        }
        const Runtime::Array<real> &SweepInjection() const
        {
            const auto &stored = Unstructured();
            return settings.storage.Raw() ? *stored.rawBoundaryInjection : *stored.boundaryInjection;
        }
    };
    /// Prepare the immutable hot-path face cache independently of VR matrix
    /// assembly, after moments and geometry setup writers have been released.
    void PrepareFaceBasis(ReconstructionData &data, const FiniteVolumeData &geometry);

    inline void Zero(FVField &field)
    {
        for (Runtime::Array<real> &array : {std::ref(field.Owned()), std::ref(field.Ghost())})
        {
            auto write = array.Write();
            const auto view = write.View<Runtime::UniformTableRows>();
            OMP::ForRows(0, view.RowCount(), [&](index iRow)
                         { std::fill(view[iRow].begin(), view[iRow].end(), 0.); });
        }
    }
}
