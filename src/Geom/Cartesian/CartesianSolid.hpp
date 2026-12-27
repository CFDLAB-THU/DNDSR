#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "CartesianSolidTypes.hpp"
#include "CartesianCellSpace.hpp"
#include "RootQueryGeometry.hpp"
#include "Geom/TreeOverset/ActiveCellFaces.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    class CartesianSolidSnapshot;
    /// Plain borrowed static-solid metadata; material cell order is unchanged.
    /// records/faces.active include ghosts, activity.flags contains owned rows.
    /// No geometry, classifiers, callbacks or implicit host transfers occur here.
    struct CartesianSolidMaskView
    {
        GeometryRows<SolidCellRecord, 1> records;
        CellActivityView activity;
        TreeOverset::ActiveCellFacesView faces;
        uint64_t generation = 0;
        const void *publicationIdentity = nullptr;
        DNDS_DEVICE_CALLABLE SolidCellRecord Record(index cell) const { return records(cell, 0); }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const { return Record(cell).IsActive(); }
        DNDS_DEVICE_CALLABLE real Chi(index cell) const { return Record(cell).Chi(); }
        void ValidateDevice(Runtime::Device device) const
        {
            records.ValidateDevice(device);
            activity.ValidateDevice(device);
            faces.ValidateDevice(device);
            DNDS_check_throw_info(publicationIdentity && records.Width() == 1 && records.RowCount() == faces.localCells &&
                                      activity.flags.RowCount() == faces.ownedCells,
                                  "invalid solid metadata read view");
        }
    };

    namespace SolidDetail
    {
        inline uint64_t Bits(real value)
        {
            if (value == 0)
                value = 0;
            uint64_t bits = 0;
            static_assert(sizeof(bits) == sizeof(value));
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }
        inline std::array<uint64_t, 6> BoxControl(const ElementsGeometry::QueryBox &box)
        {
            return {Bits(box.lower[0]), Bits(box.lower[1]), Bits(box.lower[2]),
                    Bits(box.upper[0]), Bits(box.upper[1]), Bits(box.upper[2])};
        }
        inline bool Contained(const ElementsGeometry::QueryBox &inner, const ElementsGeometry::QueryBox &outer)
        {
            return (inner.lower.array() >= outer.lower.array()).all() && (inner.upper.array() <= outer.upper.array()).all();
        }
        inline RegionBoxRelation Query(const SolidBodyCertificate &body, const ElementsGeometry::QueryBox &box)
        {
            if ((box.upper.array() < body.support.lower.array()).any() || (body.support.upper.array() < box.lower.array()).any())
                return RegionBoxRelation::Outside;
            const auto result = body.classify(box);
            DNDS_check_throw_info(result == RegionBoxRelation::Inside || result == RegionBoxRelation::Outside ||
                                      result == RegionBoxRelation::Uncertain,
                                  "solid certificate returned an invalid relation");
            DNDS_check_throw_info(result != RegionBoxRelation::Inside || Contained(box, body.support),
                                  "solid certificate for body " + std::to_string(body.id) + " extends outside its declared support");
            return result;
        }
        inline std::string DescribeBodies(const std::vector<SolidBodyCertificate> &bodies)
        {
            std::string result = "; selected bodies (id:zone)";
            for (size_t i = 0; i < std::min(size_t(8), bodies.size()); ++i)
                result += " " + std::to_string(bodies[i].id) + ":" + std::to_string(bodies[i].zone);
            if (bodies.size() > 8)
                result += " ... of " + std::to_string(bodies.size());
            return result;
        }
    }

    /// Detached immutable static-solid preparation. No FG or donor domain is
    /// needed. The returned publication exists only after collective guards and
    /// ordinary cell-halo preparation succeed. Failed setup leaves prior masks
    /// untouched. This service is CPU geometry setup, not a solver controller.
    template <int dim>
    class CartesianSolidMask
    {
        friend class CartesianSolidSnapshotBatch;
        friend class CartesianSolidBatch;
        struct Masks
        {
            std::shared_ptr<const uint8_t> identity = std::make_shared<const uint8_t>(0);
            CartesianCellSpace<dim> space;
            CellActivity activity;
            Runtime::Array<SolidCellRecord> records;
            std::vector<SolidBodyCertificate> bodies;
            SolidMaskSummary summary;
            uint64_t generation;
            Masks(CartesianCellSpace<dim> cells, const std::vector<uint8_t> &flags,
                  Runtime::Array<SolidCellRecord> values, std::vector<SolidBodyCertificate> sources,
                  SolidMaskSummary totals, uint64_t epoch)
                : space(std::move(cells)), activity(space.Cells(), flags), records(std::move(values)),
                  bodies(std::move(sources)), summary(totals), generation(epoch) {}
            Masks(const Masks &source, Runtime::Device device, Runtime::ExecutionContext context)
                : identity(source.identity), space(source.space), activity(source.activity.Placed(device, context)),
                  records(source.records.To(device, context)), bodies(source.bodies), summary(source.summary), generation(source.generation) {}
            void Validate() const
            {
                space.ValidateFor(space.Mesh());
                activity.ValidateFor(space.Cells());
                for (const auto &body : bodies)
                    body.validate();
            }
        };
        struct State
        {
            std::shared_ptr<const Masks> masks;
            TreeOverset::ActiveCellFaces faces;
            State(std::shared_ptr<const Masks> source, TreeOverset::ActiveCellFaces active)
                : masks(std::move(source)), faces(std::move(active)) {}
        };
        std::shared_ptr<const State> _state;
        explicit CartesianSolidMask(std::shared_ptr<const State> state) : _state(std::move(state)) {}

        static TreeOverset::ActiveCellFaces ClassifyRecords(const CartesianCellSpace<dim> &space,
                                                            std::shared_ptr<const Masks> masks,
                                                            const std::vector<uint8_t> &active)
        {
            const auto &mesh = space.Mesh();
            const auto &tree = mesh.Topology();
            const auto recordRead = masks->records.Read();
            const auto recordView = ReadGeometryRows<1>(recordRead);
            const auto meshRead = mesh.AcquireRead();
            const auto meshView = meshRead.HostView();
            const RootQueryGeometry<dim> geometry(mesh.Root(), tree.Topology().Height());
            TreeOverset::InactiveBoundaryPolicy policy;
            policy.kind = TreeOverset::InactiveBoundaryPolicy::Kind::PhysicalSolid;
            policy.identity = masks->generation;
            policy.physicalZone = [recordView, masks, meshView, geometry](index cell, index face, index other)
            {
                const auto &record = recordView(other, 0);
                DNDS_check_throw_info(record.kind == SolidCellKind::Hole && record.body >= 0 && record.zone > 0,
                                      "physical-solid neighbor lacks its body/BC identity");
                // For center masks the halo record already carries the
                // material body's zone. There is no whole-box certificate.
                if (masks->bodies.empty())
                    return record.zone;
                const auto body = std::lower_bound(masks->bodies.begin(), masks->bodies.end(), record.body,
                                                   [](const auto &source, index id)
                                                   { return source.id < id; });
                DNDS_check_throw_info(body != masks->bodies.end() && body->id == record.body, "physical-solid body is unavailable");
                if (!body->faceZone)
                    return record.zone;
                // Zone labels belong to the inactive body's material geometry.
                // At a seam this differs from the active frame used by the FV
                // boundary sample. A solid incidence cannot be a self pair.
                const auto parents = meshView.FaceCells(face);
                DNDS_check_throw_info(parents[0] != parents[1] && (parents[0] == cell || parents[1] == cell),
                                      "physical-solid face has no unique active material parent");
                const auto key = meshView.IntegrationFaceKeyInParent(face, parents[0] == other ? 0u : 1u);
                const auto center = geometry.ExactFacePoint(key, tPoint::Zero());
                auto bounds = center.Bounds();
                for (unsigned corner = 0; corner < (1u << (dim - 1)); ++corner)
                {
                    tPoint reference = tPoint::Zero();
                    for (int axis = 0; axis < dim - 1; ++axis)
                        reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                    const auto vertex = geometry.ExactFacePoint(key, reference).Bounds();
                    bounds.lower = bounds.lower.cwiseMin(vertex.lower);
                    bounds.upper = bounds.upper.cwiseMax(vertex.upper);
                }
                return body->faceZone(record.body, bounds, center);
            };
            // This is local classification with an already completed record halo.
            // The retained cell space owns its domain. No new route is built.
            TreeOverset::ActiveCellFaces::Input input{MPI_COMM_NULL, space.Cells(), meshView.Incidence(), {}, mesh.Publication(), masks->identity, [masks]
                                                      { masks->Validate(); }};
            return TreeOverset::ActiveCellFaces::Classify(input, {}, active, policy);
        }

    public:
        class Read
        {
            friend class CartesianSolidMask;
            std::shared_ptr<const State> _state;
            std::unique_ptr<EntitySpace::NumberingRead> _numbering;
            Runtime::Array<SolidCellRecord>::ReadLease _records;
            CellActivity::Read _activity;
            TreeOverset::ActiveCellFaces::Read _faces;
            Runtime::ExecutionContext _context;
            Runtime::Completion _completion;
            bool _completed = false;
            Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context)
                : _state(std::move(state)), _numbering(std::make_unique<EntitySpace::NumberingRead>(_state->masks->space.Cells().ReadNumbering())),
                  _records(_state->masks->records.Read(context)), _activity(_state->masks->activity.AcquireRead(context)),
                  _faces(_state->faces.AcquireRead(context)), _context(context)
            {
                View().ValidateDevice(context.device);
            }

        public:
            Read(const Read &) = delete;
            Read(Read &&) noexcept = default;
            ~Read()
            {
                try
                {
                    Wait();
                }
                catch (...)
                {
                }
            }
            CartesianSolidMaskView View() const DNDS_LIFETIME_BOUND
            {
                DNDS_check_throw_info(_state && !_completed, "solid read was moved or sealed");
                return {ReadGeometryRows<1>(_records), _activity.View(), _faces.View(), _state->masks->generation, _state->masks->identity.get()};
            }
            CartesianSolidMaskView HostView() const DNDS_LIFETIME_BOUND
            {
                DNDS_check_throw_info(_context.device == Runtime::Device::Host(), "solid HostView requires CPU placement");
                return View();
            }
            void Complete(Runtime::Completion completion)
            {
                DNDS_check_throw_info(_state && !_completed && completion.Matches(_context), "solid completion context mismatch or already attached");
                _completion = std::move(completion);
                _completed = true;
                _records.Complete(_completion);
                _activity.Complete(_completion);
                _faces.Complete(_completion);
            }
            void Wait()
            {
                if (!_state)
                    return;
                if (!_completed)
                    Complete(Runtime::Completion::Record(_context));
                _completion.Wait();
            }
        };

        /// No represented solid. All owned and ghost records are known,
        /// and the validated space supplies the exact global leaf count.
        /// This local path supplies the material mask beneath an overset
        /// activity projection. Configured bodies and guards use Prepare.
        static CartesianSolidMask AllFluidLocal(const CartesianCellSpace<dim> &space)
        {
            const auto &mesh = space.Mesh();
            space.ValidateFor(mesh);
            const auto &tree = mesh.Topology();
            const auto &cells = space.Cells();
            SolidMaskSummary summary;
            summary.cells[0] = uint64_t(cells.NumGlobal());
            summary.volumeUnits[0] = summary.rootVolumeUnits = uint64_t(1) << (dim * tree.Topology().Height());
            const RootQueryGeometry<dim> geometry(mesh.Root(), tree.Topology().Height());
            (void)geometry.CellBounds(tree.Topology().Root());
            summary.rootVolume = 1;
            for (int axis = 0; axis < dim; ++axis)
                summary.rootVolume *= mesh.Root().side;
            (void)ElementsGeometry::NonnegativeSumUpper(summary.rootVolume, 0);
            DNDS_check_throw_info(summary.rootVolume > 0, "Cartesian root measure is unrepresentable");

            auto records = Runtime::BuildArrayRows<SolidCellRecord>(size_t(cells.NumLocal()), [](size_t)
                                                                    { return size_t(1); }, [](size_t, auto out)
                                                                    { out[0] = SolidCellRecord{}; }, 1);
            records.SetName("Geom/Cartesian/SolidMask/localCellRecords", DNDS_ALLOCATION_SITE());
            std::vector<uint8_t> active(size_t(cells.NumOwned()), 1);
            auto masks = std::make_shared<const Masks>(space, active, std::move(records), std::vector<SolidBodyCertificate>{},
                                                       summary, SolidGuardSettings{}.generation);
            active.resize(size_t(cells.NumLocal()), 1);
            const auto read = mesh.AcquireRead();
            TreeOverset::ActiveCellFaces::Input input{tree.Context()->Communicator(), cells, read.HostView().Incidence(), {}, mesh.Publication(), masks->identity, [masks]
                                                      { masks->Validate(); }};
            auto faces = TreeOverset::ActiveCellFaces::Classify(input, {}, active, {});
            return CartesianSolidMask(std::make_shared<const State>(std::move(masks), std::move(faces)));
        }

        static CartesianSolidMask Prepare(CartesianCellSpace<dim> space, std::vector<SolidBodyCertificate> bodies,
                                          SolidGuardSettings settings = {})
        {
            return PrepareImpl(std::move(space), std::move(bodies), std::move(settings), {});
        }

        /// Center-based numerical holes for one immersed body. These flags
        /// carry no whole-box exclusion guarantee. Use the ordinary physical
        /// zone routing, dyadic volume guards and owned-to-ghost publication.
        static CartesianSolidMask PrepareImmersed(CartesianCellSpace<dim> space, const std::vector<uint8_t> &fluid,
                                                  index body, int32_t zone, SolidGuardSettings settings = {})
        {
            const auto context = space.Mesh().Topology().Context();
            Setup::AgreeControl(context, std::array<uint64_t, 2>{uint64_t(body), uint64_t(zone)});
            std::vector<SolidCellRecord> centers;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(body >= 0 && zone > 0, "invalid immersed body or zone");
                centers.resize(fluid.size());
                for (size_t i = 0; i < fluid.size(); ++i)
                {
                    DNDS_check_throw_info(fluid[i] <= 1, "invalid immersed center flag");
                    if (!fluid[i]) centers[i] = {body, zone, SolidCellKind::Hole};
                } });
            return PrepareImmersed(std::move(space), centers, std::move(settings));
        }

        /// Multiple material bodies. The caller resolves the center owner
        /// before publication. Each inactive neighbor supplies its own zone.
        static CartesianSolidMask PrepareImmersed(CartesianCellSpace<dim> space,
                                                  const std::vector<SolidCellRecord> &centers,
                                                  SolidGuardSettings settings = {})
        {
            return PrepareImpl(std::move(space), {}, std::move(settings), std::cref(centers));
        }

        /// Publish existing whole-box certificates, including uncertain wall
        /// bands. Inactive records supply the boundary zone on their faces.
        static CartesianSolidMask PrepareCertified(CartesianCellSpace<dim> space,
                                                   const std::vector<SolidCellRecord> &records,
                                                   SolidGuardSettings settings = {})
        {
            return PrepareImpl(std::move(space), {}, std::move(settings), std::cref(records), true);
        }

    private:
        struct LocalPreparation
        {
            std::vector<SolidCellRecord> records;
            std::vector<uint8_t> active;
            SolidMaskSummary summary;
        };
        static LocalPreparation PrepareLocal(const CartesianCellSpace<dim> &space, std::vector<SolidBodyCertificate> &bodies,
                                             const SolidGuardSettings &settings,
                                             OptionalRef<const std::vector<SolidCellRecord>> centers, bool certifiedRows)
        {
            const auto &mesh = space.Mesh();
            const auto &tree = mesh.Topology();
            LocalPreparation result;
            std::vector<ElementsGeometry::GeometryPoint> probes;
            auto &records = result.records;
            auto &active = result.active;
            auto &summary = result.summary;
            summary.rootVolumeUnits = uint64_t(1) << (dim * tree.Topology().Height());
            space.ValidateFor(mesh);
            if (centers)
                DNDS_check_throw_info(centers->size() == size_t(space.Cells().NumOwned()), "invalid immersed center count");
            DNDS_check_throw_info(mesh.GetDevice() == Runtime::Device::Host(), "solid setup requires host Cartesian geometry");
            // Validation is in the strict arithmetic kernel even when a
            // numerical caller includes this template with fast-math.
            (void)ElementsGeometry::NonnegativeSumUpper(settings.maximumHoleVolumeFraction, 0);
            (void)ElementsGeometry::NonnegativeSumUpper(settings.minimumActiveVolumeFraction, 0);
            DNDS_check_throw_info(settings.maximumHoleVolumeFraction <= 1 && settings.minimumActiveVolumeFraction <= 1,
                                  "solid volume guards must be fractions in [0,1]");
            std::sort(bodies.begin(), bodies.end(), [](const auto &a, const auto &b)
                      { return a.id < b.id; });
            for (size_t i = 0; i < bodies.size(); ++i)
            {
                const auto &body = bodies[i];
                DNDS_check_throw_info(body.id >= 0 && body.zone > 0 && body.classify && body.validate && !body.definition.empty(),
                                      "solid body needs identity, positive BC zone and a complete local certificate source");
                DNDS_check_throw_info(i == 0 || bodies[i - 1].id != body.id, "duplicate solid body identity");
                DNDS_check_throw_info(bool(body.faceZone) == !body.faceZoneDefinition.empty(),
                                      "solid face-zone resolver needs an explicit control definition");
                DNDS_check_throw_info(!body.preparedGeometry || body.preparedGeometry == mesh.Publication(),
                                      "solid certificate support belongs to another geometry publication");
                body.support.Validate();
                if constexpr (dim == 2)
                    DNDS_check_throw_info(body.support.lower[2] == 0 && body.support.upper[2] == 0, "2D solid support must stay in XY");
                body.validate();
            }
            const RootQueryGeometry<dim> geometry(mesh.Root(), tree.Topology().Height());
            ElementsGeometry::QueryBox rootBox;
            for (int axis = 0; axis < dim; ++axis)
                rootBox.upper[axis] = 1;
            for (const auto &point : settings.requiredFluidProbes)
            {
                ElementsGeometry::QueryBox{point, point}.Validate();
                if constexpr (dim == 2)
                    DNDS_check_throw_info(point[2] == 0, "2D fluid probe must stay in XY");
                probes.push_back(geometry.NormalizedPoint(ElementsGeometry::GeometryPoint::FromCoordinates(point)));
                DNDS_check_throw_info(probes.back().InBox(rootBox), "required fluid probe is outside the tree root");
            }
            summary.rootVolume = 1;
            if (bodies.empty())
                (void)geometry.CellBounds(tree.Topology().Root());
            for (int axis = 0; axis < dim; ++axis)
                summary.rootVolume *= mesh.Root().side;
            (void)ElementsGeometry::NonnegativeSumUpper(summary.rootVolume, 0);
            DNDS_check_throw_info(summary.rootVolume > 0, "Cartesian root measure is unrepresentable");
            for (const auto &point : settings.requiredFluidProbes)
                for (const auto &body : bodies)
                    DNDS_check_throw_info(SolidDetail::Query(body, {point, point}) == RegionBoxRelation::Outside,
                                          "required fluid probe is not certified outside body " + std::to_string(body.id));
            records.resize(size_t(space.Cells().NumOwned()));
            active.resize(records.size(), 1);
            for (index row = 0; row < space.Cells().NumOwned(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                auto &record = records[size_t(row)];
                // Lowest ID wins within each certificate class; any whole
                // Inside certificate wins over a lower-ID Uncertain one.
                if (centers)
                {
                    record = (*centers)[size_t(row)];
                    const bool assigned = record.kind == SolidCellKind::Hole ||
                                          (certifiedRows && record.kind == SolidCellKind::ForcingBand);
                    DNDS_check_throw_info((record.kind == SolidCellKind::Fluid && record.zone == 0 && record.body == UnInitIndex) ||
                                              (assigned && record.body >= 0 && record.zone > 0),
                                          "invalid prescribed solid record");
                }
                else if (!bodies.empty())
                {
                    const auto box = geometry.CellBounds(key);
                    for (const auto &body : bodies)
                    {
                        const auto relation = SolidDetail::Query(body, box);
                        if (relation == RegionBoxRelation::Inside)
                        {
                            record = {body.id, body.zone, SolidCellKind::Hole};
                            break;
                        }
                        if (relation == RegionBoxRelation::Uncertain && record.kind == SolidCellKind::Fluid)
                            record = {body.id, body.zone, SolidCellKind::ForcingBand};
                    }
                }
                active[size_t(row)] = record.IsActive();
                if (!record.IsActive())
                    for (const auto &probe : probes)
                        DNDS_check_throw_info(!probe.InBox(geometry.NormalizedCellBounds(key)), "solid hole contains a required fluid probe");
                const auto slot = size_t(record.kind);
                ++summary.cells[slot];
                summary.volumeUnits[slot] += uint64_t(1) << (dim * (tree.Topology().Height() - key.level));
            }
            return result;
        }
        static void CheckSummary(const CartesianCellSpace<dim> &space, const std::vector<SolidBodyCertificate> &bodies,
                                 const SolidGuardSettings &settings, const SolidMaskSummary &summary)
        {
            const auto volumeExponent = dim * space.Mesh().Topology().Topology().Height();
            const uint64_t rootUnits = uint64_t(1) << volumeExponent;
            DNDS_check_throw_info(summary.volumeUnits[0] + summary.volumeUnits[1] + summary.volumeUnits[2] == rootUnits,
                                  "solid classification did not account for the complete tree");
            // Multiplication by 2^volumeExponent is exact for admitted
            // binary fractions. Integer comparisons avoid partition/order
            // dependent rounding of a summed volume fraction at the guard.
            const auto maximumHole = uint64_t(std::floor(std::ldexp(settings.maximumHoleVolumeFraction, int(volumeExponent))));
            const auto minimumActive = uint64_t(std::ceil(std::ldexp(settings.minimumActiveVolumeFraction, int(volumeExponent))));
            DNDS_check_throw_info(summary.volumeUnits[2] <= maximumHole,
                                  "solid hole units " + std::to_string(summary.volumeUnits[2]) + "/" + std::to_string(rootUnits) +
                                      " exceed configured maximum " + std::to_string(maximumHole) + SolidDetail::DescribeBodies(bodies));
            DNDS_check_throw_info(rootUnits - summary.volumeUnits[2] >= minimumActive,
                                  "active units " + std::to_string(rootUnits - summary.volumeUnits[2]) + "/" + std::to_string(rootUnits) +
                                      " are below configured minimum " + std::to_string(minimumActive) + SolidDetail::DescribeBodies(bodies));
            for (const auto &body : bodies)
                body.validate();
        }

        static CartesianSolidMask PrepareImpl(CartesianCellSpace<dim> space, std::vector<SolidBodyCertificate> bodies,
                                              SolidGuardSettings settings, OptionalRef<const std::vector<SolidCellRecord>> centers,
                                              bool certifiedRows = false);

    public:
        void Validate() const
        {
            DNDS_check_throw_info(_state, "solid mask was moved");
            _state->masks->Validate();
            _state->faces.Validate();
        }
        void ValidateFor(const CartesianCellSpace<dim> &space) const
        {
            Validate();
            DNDS_check_throw_info(_state->masks->space.Cells().SameOrder(space.Cells()) &&
                                      _state->masks->space.Mesh().Publication() == space.Mesh().Publication(),
                                  "solid mask belongs to another Cartesian geometry/order");
        }
        const CellActivity &Activity() const { return _state->masks->activity; }
        const TreeOverset::ActiveCellFaces &Faces() const { return _state->faces; }
        const SolidMaskSummary &Summary() const { return _state->masks->summary; }
        const EntitySpace &Cells() const { return _state->masks->space.Cells(); }
        uint64_t Generation() const { return _state->masks->generation; }
        Runtime::Device GetDevice() const { return _state->masks->records.GetDevice(); }
        CartesianSolidMask Placed(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            Validate();
            DNDS_check_throw_info(device.IsValid() && context.device == (device == Runtime::Device::Host() ? GetDevice() : device),
                                  "solid placement requires the transfer device context");
            if (device == GetDevice())
                return *this;
            auto masks = std::make_shared<const Masks>(*_state->masks, device, context);
            auto faces = _state->faces.Placed(device, context);
            return CartesianSolidMask(std::make_shared<const State>(std::move(masks), std::move(faces)));
        }
        Read AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            Validate();
            DNDS_check_throw_info(context.device == GetDevice(), "solid read requires a matching placement");
            return Read(_state, context);
        }
        auto ReadRecords(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            Validate();
            DNDS_check_throw_info(context.device == GetDevice(), "solid records require a matching placement");
            return _state->masks->records.Read(context);
        }
        std::shared_ptr<const void> Publication() const { return _state->masks->identity; }
    };
}
