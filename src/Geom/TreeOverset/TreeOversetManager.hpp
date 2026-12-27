#pragma once

#include "UnifiedMigration.hpp"
#include "MotionInterval.hpp"
#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <mutex>
#include <variant>

namespace DNDS::Geom::TreeOverset
{
    template <int dim>
    class ActiveAssembly;

    struct NativeForeground
    {
        std::shared_ptr<UnstructuredMesh> mesh;
        NativeFieldBundle fields;
        std::string distanceField = "distance", interpolationErrorField = "error";
        uint64_t fieldVersion = 1;
    };

    struct OversetSettings
    {
        AssemblyMargins margins;
        PartitionPolicy partition;
        PartitionWeights weights;
        int ghostLayers = 1;
        ElementsGeometry::P1VolumePreparationSettings geometry;
        /// Empty selects unconfigured root sides for geometry-only runs.
        std::vector<int32_t> backgroundZones;
        std::array<bool, 3> backgroundPeriodic{};
        DyadicTree::CutRule cutRule = DyadicTree::CutRule::NearestPrefix;
        /// Reference path for comparing candidate costs on retained updates.
        bool eagerPartition = false;
        /// Request weighted cuts at initial setup even when current loads meet the targets.
        bool forceInitialPartition = false;
        /// Independently request weighted cuts at every accepted successor.
        bool forceIntervalPartition = false;
    };

    struct ForegroundSizing
    {
        real multiplier = 1, extraPadding = 0;
        /// Optional scalar companion registered on the native FG cell space.
        std::string cellField;
    };

    /// Simultaneous upper bounds at a stationary update.
    struct BackgroundSizeUpdate
    {
        std::vector<Cartesian::SizeContribution> owned;
        real backgroundCap = 1;
        uint64_t version = 0;
        Cartesian::SizeUpdateSettings settings;
        /// Bind to the current epoch's Publication() and BackgroundCells().
        std::optional<Cartesian::AdaptationRequests> requests;
        /// Analytical sizing exclusions affect only this channel.
        std::variant<std::monostate, Cartesian::SizeField<2>, Cartesian::SizeField<3>> field;
        /// Empty disables native sizing. Otherwise one policy per FG, even
        /// on ranks which own none of its cells.
        std::vector<ForegroundSizing> foreground;
    };

    struct OversetUpdateCounters
    {
        uint64_t assemblies = 0, migratedForegroundCells = 0;
        bool forced = false, changedCuts = false, adapted = false;
        std::vector<OverlayCounters> overlays;
        std::vector<AssemblyCounters> assemblyPasses;
        std::vector<PartitionCounters> partitionPasses;
        Cartesian::DistributedSizeUpdateCounters size;
        Setup::ExchangeCounters solidMigration, backgroundMigration;
    };

    /// Serialized CPU epoch owner. Native mesh/field candidates and consumer
    /// state become visible through one shared epoch pointer. This does not
    /// publish independently held external solver handles. Consumers obtain
    /// their state from the committed epoch and must drain writes before setup.
    template <int dim>
    class TreeOversetManager
    {
        using Tree = DyadicTree::DistributedDyadicTree<dim>;
        using Root = Cartesian::CartesianRoot<dim>;
        enum class Action : uint64_t
        {
            PrepareInitial,
            PrepareNext,
            BuildActive,
            AttachConsumer,
            Commit,
            Discard
        };

        struct PreparationIdentity
        {
            // Several preparations may share both source and target epoch IDs.
            uint64_t managerId = 0;
            uint64_t serial;
            uint64_t sourceId;

            void Agree(const std::shared_ptr<Runtime::CommunicationContext> &context,
                       Action action, uint64_t argument = 0) const
            {
                Setup::AgreeControl(context, std::array<uint64_t, 6>{
                                                 dim, managerId, serial, sourceId, uint64_t(action), argument});
            }
        };

        struct EpochState
        {
            PreparationIdentity preparation;
            uint64_t id;
            OversetSettings settings;
            std::vector<NativeForeground> foreground;
            std::vector<std::optional<ForegroundSnapshot>> snapshots;
            bool foregroundIdsVerified = false;
            Assembly<dim> assembly;
            MotionInterval<dim> interval;
            Cartesian::CartesianTreeMesh<dim> cartesian;
            Cartesian::CartesianCellSpace<dim> backgroundCells;
            PlacementMetrics before, accepted;
            PartitionDecision decision;
            MigrationEstimate migration;
            std::optional<uint64_t> lastMigration;
            std::optional<Runtime::RowTransferPlan> backgroundMigration;
            std::optional<Tree> repartitionSource;
            OversetUpdateCounters counters;
            EpochState(PreparationIdentity identity, uint64_t epochId, OversetSettings config, std::vector<NativeForeground> fg,
                       std::vector<std::optional<ForegroundSnapshot>> capture, Assembly<dim> masks,
                       MotionInterval<dim> motion, Cartesian::CartesianCellSpace<dim> mesh)
                : preparation(std::move(identity)), id(epochId), settings(std::move(config)), foreground(std::move(fg)),
                  snapshots(std::move(capture)), assembly(std::move(masks)), interval(std::move(motion)),
                  cartesian(mesh.Mesh()), backgroundCells(std::move(mesh)) {}
            void Validate() const
            {
                interval.ValidateFor(assembly);
                for (size_t body = 0; body < foreground.size(); ++body)
                    if (foreground[body].mesh)
                        DNDS_check_throw_info(snapshots[body] && foreground[body].mesh->CurrentNativeState() == snapshots[body]->source,
                                              "native FG publication changed outside its overset epoch");
            }
        };
        // Geometry never owns its consumers: a consumer may retain geometry
        // views and time plans without forming a reference cycle. This outer
        // immutable bundle is the single publication swapped by Commit.
        struct PublishedEpoch
        {
            std::shared_ptr<const EpochState> geometry;
            std::shared_ptr<const void> consumer;
        };
        struct Slot
        {
            std::shared_ptr<Runtime::CommunicationContext> context;
            uint64_t managerId = 0;
            uint64_t nextPreparation = 0;
            std::shared_ptr<const PublishedEpoch> current;
            mutable std::mutex mutex;
            explicit Slot(std::shared_ptr<Runtime::CommunicationContext> communication) : context(std::move(communication)) {}
        };
        std::shared_ptr<Slot> _slot;

    public:
        class PreparedOversetUpdate;
        class AssemblyEpoch
        {
            friend class TreeOversetManager;
            friend class PreparedOversetUpdate;
            friend class ActiveAssembly<dim>;
            std::shared_ptr<const EpochState> _state;
            std::shared_ptr<const void> _consumer;
            explicit AssemblyEpoch(std::shared_ptr<const EpochState> state, std::shared_ptr<const void> consumer = {})
                : _state(std::move(state)), _consumer(std::move(consumer)) {}
            void AgreeActiveBuild(size_t bodies) const
            {
                _state->preparation.Agree(_state->assembly.Overlay().Tree().Context(), Action::BuildActive, bodies);
            }

        public:
            uint64_t Id() const { return _state->id; }
            void Validate() const { _state->Validate(); }
            const Assembly<dim> &Masks() const { return _state->assembly; }
            const MotionInterval<dim> &Motion() const { return _state->interval; }
            const Cartesian::CartesianTreeMesh<dim> &Background() const { return _state->cartesian; }
            const Cartesian::CartesianCellSpace<dim> &BackgroundCells() const { return _state->backgroundCells; }
            const auto &Foreground() const { return _state->foreground; }
            const auto &Snapshots() const { return _state->snapshots; }
            const auto &LastMigration() const { return _state->lastMigration; }
            const PartitionPolicy &Policy() const { return _state->settings.partition; }
            const PlacementMetrics &BeforePlacement() const { return _state->before; }
            const PlacementMetrics &Placement() const { return _state->accepted; }
            const PartitionDecision &Decision() const { return _state->decision; }
            const MigrationEstimate &Migration() const { return _state->migration; }
            /// Optional route from the sized tree just before SFC repartition
            /// to the final tree. It does not include AMR prolongation/restriction.
            const auto &BackgroundRepartitionRoute() const { return _state->backgroundMigration; }
            const auto &BackgroundRepartitionSource() const { return _state->repartitionSource; }
            const OversetUpdateCounters &Counters() const { return _state->counters; }
            std::shared_ptr<const void> Consumer() const { return _consumer; }
            /// A dependency view retains geometry but does not retain its
            /// numerical/geometry consumers or chains of previous consumers.
            AssemblyEpoch GeometryOnly() const { return AssemblyEpoch(_state); }
            std::shared_ptr<const void> Publication() const { return _state; }
        };

        class PreparedOversetUpdate
        {
            friend class TreeOversetManager;
            std::weak_ptr<Slot> _destination;
            std::shared_ptr<Runtime::CommunicationContext> _context;
            PreparationIdentity _identity;
            std::shared_ptr<const EpochState> _source;
            std::shared_ptr<const void> _sourceConsumer, _consumer;
            std::shared_ptr<EpochState> _candidate;
            std::vector<Runtime::RowTransferPlan> _foregroundMigration;
            std::vector<std::function<void()>> _sourceGuards, _candidateGuards;
            std::function<void()> _consumerValidation;
            bool _terminal = false;
            PreparedOversetUpdate(const std::shared_ptr<Slot> &slot, PreparationIdentity identity,
                                  const std::optional<AssemblyEpoch> &source)
                : _destination(slot), _context(slot->context), _identity(std::move(identity)),
                  _source(source ? source->_state : nullptr), _sourceConsumer(source ? source->_consumer : nullptr) {}

        public:
            PreparedOversetUpdate(const PreparedOversetUpdate &) = delete;
            PreparedOversetUpdate &operator=(const PreparedOversetUpdate &) = delete;
            /// Only destruction is supported on the moved-from handle.
            PreparedOversetUpdate(PreparedOversetUpdate &&) noexcept = default;
            PreparedOversetUpdate &operator=(PreparedOversetUpdate &&) = delete;
            /// Empty for retained ownership. The candidate's recut routes
            /// are needed only until the consumer finishes preparing remap.
            const std::vector<Runtime::RowTransferPlan> &ForegroundMigration() const
            {
                DNDS_check_throw_info(!_terminal && _candidate, "overset update is not pending");
                return _foregroundMigration;
            }
            AssemblyEpoch Candidate() const
            {
                DNDS_check_throw_info(!_terminal && _candidate, "overset update is not pending");
                return AssemblyEpoch(_candidate);
            }
            std::optional<AssemblyEpoch> Source() const
            {
                if (!_source)
                    return {};
                return AssemblyEpoch(_source, _sourceConsumer);
            }
            /// The token owns every prepared consumer Array/plan. Validation is
            /// local, read-only and may call Current(). Complete all consumer
            /// communication before attaching this token. Serialize writers.
            /// No throwing publication callback runs after the collective vote.
            void AttachConsumer(std::shared_ptr<const void> state, std::function<void()> validate)
            {
                _identity.Agree(_context, Action::AttachConsumer);
                _context->LocalStage([&]
                                     {
                    DNDS_check_throw_info(!_terminal && _candidate && !_destination.expired() && state && validate && !_consumer,
                                          "invalid or duplicate prepared overset consumer");
                    validate(); });
                _consumer = std::move(state);
                _consumerValidation = std::move(validate);
            }
            /// Geometry-only applications explicitly omit consumer state.
            /// PDE applications use requireConsumer=true (the default).
            AssemblyEpoch Commit(bool requireConsumer = true)
            {
                _identity.Agree(_context, Action::Commit, requireConsumer);
                const auto destination = _destination.lock();
                std::unique_lock<std::mutex> lock;
                std::shared_ptr<const PublishedEpoch> publication;
                // Publication readiness is a protocol vote even when the
                // optional transport preflight is disabled.
                MPI::LocalStage(MPIInfo(_context->Communicator()), [&]
                                {
                    DNDS_check_throw_info(!_terminal && _candidate && destination, "overset destination expired or update is terminal");
                    DNDS_check_throw_info(!requireConsumer || _consumer, "consumer state is required before overset publication");
                    // User code may read the current epoch. Guard its inputs
                    // after the callback and hold the lock through publication.
                    if (_consumerValidation)
                        _consumerValidation();
                    lock = std::unique_lock<std::mutex>(destination->mutex);
                    DNDS_check_throw_info((destination->current ? destination->current->geometry : nullptr) == _source, "overset update predates the current epoch");
                    if (_source)
                        _source->Validate();
                    _candidate->Validate();
                    for (const auto &guard : _sourceGuards)
                        guard();
                    for (const auto &guard : _candidateGuards)
                        guard();
                    publication = std::make_shared<const PublishedEpoch>(PublishedEpoch{_candidate, _consumer}); });
                // Shared-pointer assignment cannot throw. All preparation,
                // schema/field checks and cross-rank readiness precede it.
                destination->current = std::move(publication);
                _terminal = true;
                _foregroundMigration.clear();
                return AssemblyEpoch(_candidate, _consumer);
            }
            void Discard()
            {
                _identity.Agree(_context, Action::Discard);
                _context->LocalStage([&]
                                     { DNDS_check_throw_info(!_terminal, "overset update is already terminal"); });
                _terminal = true;
                _candidate.reset();
                _foregroundMigration.clear();
                _consumer.reset();
                _consumerValidation = {};
                _sourceGuards.clear();
                _candidateGuards.clear();
            }
        };

        /// Collective construction reserves one identity on the coupling
        /// context. All ranks construct managers in the same order.
        explicit TreeOversetManager(std::shared_ptr<Runtime::CommunicationContext> context)
        {
            DNDS_check_throw_info(context, "overset manager needs a coupling context");
            const MPIInfo mpi(context->Communicator());
            context->LocalStage([&]
                                {
                _slot = std::make_shared<Slot>(context);
                if (mpi.rank == 0)
                {
                    // Only the coupling root allocates identities. Other ranks
                    // may have participated in different subgroups. Transport
                    // tags remain available to concurrent mesh transition rows.
                    static std::mutex allocation;
                    static uint64_t serial = 0;
                    std::lock_guard<std::mutex> lock(allocation);
                    DNDS_check_throw_info(serial < UINT64_MAX, "overset manager identity exhausted");
                    _slot->managerId = ++serial;
                } });
            MPI::Bcast(&_slot->managerId, 1, MPI_UINT64_T, 0, mpi.comm);
        }
        TreeOversetManager(const TreeOversetManager &) = delete;
        TreeOversetManager &operator=(const TreeOversetManager &) = delete;
        TreeOversetManager(TreeOversetManager &&) noexcept = default;
        TreeOversetManager &operator=(TreeOversetManager &&) noexcept = default;
        std::optional<AssemblyEpoch> Current() const
        {
            std::lock_guard<std::mutex> lock(_slot->mutex);
            if (!_slot->current)
                return {};
            return AssemblyEpoch(_slot->current->geometry, _slot->current->consumer);
        }
        /// Resume one published interval on a fresh manager. Mesh ownership
        /// may change. Rebuilding it is not a physical migration event.
        struct AcceptedInterval
        {
            uint64_t epoch = 0;
            std::optional<uint64_t> lastMigration;
            typename Assembly<dim>::RestoreMask masks;
        };
        PreparedOversetUpdate PrepareInitial(Tree tree, Root root, std::vector<NativeForeground> foreground,
                                             std::vector<MaterialCell> solid, OversetSettings settings, std::vector<BodyMotion> motion,
                                             uint64_t beginTime, uint64_t endTime, std::vector<ElementsGeometry::RigidPose> poses = {},
                                             const std::optional<BackgroundSizeUpdate> &size = {}, const std::function<void(const char *)> &checkpoint = {},
                                             const std::optional<AcceptedInterval> &resume = {})
        {
            return Prepare(Begin(Action::PrepareInitial), std::move(tree), root, std::move(foreground), std::move(solid), std::move(settings),
                           std::move(motion), beginTime, endTime, std::move(poses), size, checkpoint, resume);
        }
        PreparedOversetUpdate PrepareNext(std::vector<BodyMotion> motion, uint64_t endTime,
                                          const std::optional<BackgroundSizeUpdate> &size = {}, const std::optional<PartitionPolicy> &policy = {},
                                          const std::function<void(const char *)> &checkpoint = {})
        {
            auto prepared = Begin(Action::PrepareNext);
            const auto source = prepared._source;
            auto settings = source->settings;
            if (policy)
                settings.partition = *policy;
            std::vector<MaterialCell> solid;
            for (const auto &cell : source->assembly.Overlay().Owned())
                if (cell.role == MaterialRole::Solid)
                    solid.push_back(cell);
            return Prepare(std::move(prepared), source->assembly.Overlay().Tree(), source->assembly.Overlay().Root(), source->foreground,
                           std::move(solid), std::move(settings), std::move(motion), source->interval.EndTimeId(), endTime,
                           source->interval.Poses(1), size, checkpoint);
        }

    private:
        PreparedOversetUpdate Begin(Action action)
        {
            const auto current = Current();
            PreparationIdentity identity{_slot->managerId, _slot->nextPreparation, current ? current->Id() : UINT64_MAX};
            identity.Agree(_slot->context, action);
            DNDS_check_throw_info(identity.serial != UINT64_MAX, "overset preparation serial exhausted");
            if (action == Action::PrepareInitial)
                DNDS_check_throw_info(!current, "overset manager already has an initial epoch");
            else
                DNDS_check_throw_info(current, "overset manager has no source interval");
            ++_slot->nextPreparation;
            return PreparedOversetUpdate(_slot, std::move(identity), current);
        }

        static std::vector<std::function<void()>> Guards(const std::vector<NativeForeground> &foreground)
        {
            std::vector<std::function<void()>> result;
            for (const auto &body : foreground)
                if (body.mesh)
                {
                    const auto mesh = body.mesh;
                    const auto state = mesh->CurrentNativeState();
                    const auto fields = body.fields.PublicationGuard(*mesh);
                    result.push_back([mesh, state, fields]
                                     {
                        DNDS_check_throw_info(mesh->CurrentNativeState() == state, "native mesh changed during overset preparation");
                        fields(); });
                }
            return result;
        }
        PreparedOversetUpdate Prepare(PreparedOversetUpdate prepared, Tree tree, Root root,
                                      std::vector<NativeForeground> foreground, std::vector<MaterialCell> solid, OversetSettings settings,
                                      std::vector<BodyMotion> motion, uint64_t beginTime, uint64_t endTime,
                                      std::vector<ElementsGeometry::RigidPose> poses, const std::optional<BackgroundSizeUpdate> &size,
                                      const std::function<void(const char *)> &checkpoint, const std::optional<AcceptedInterval> &resume = {})
        {
            const auto context = _slot->context;
            const auto &source = prepared._source;
            const uint64_t id = source ? source->id + 1 : (resume ? resume->epoch : 0);
            const auto last = source ? source->lastMigration : (resume ? resume->lastMigration : std::optional<uint64_t>{});
            Setup::AgreeControl(context, std::array<uint64_t, 2>{bool(resume), last.value_or(UINT64_MAX)});
            context->LocalStage([&]
                                { DNDS_check_throw_info(!resume || (!source && !size && resume->masks && id < UINT64_MAX - 1 &&
                                                                    (!last || *last <= id)),
                                                        "invalid restored overset interval"); });
            std::array<int32_t, 2 * dim> zones{};
            Cartesian::PeriodicAxes<dim> periodic;
            std::copy_n(settings.backgroundPeriodic.begin(), dim, periodic.enabled.begin());
            context->LocalStage([&]
                                {
                if (!settings.backgroundZones.empty())
                {
                    DNDS_check_throw_info(settings.backgroundZones.size() == zones.size(), "expected one zone per BG root side");
                    std::copy(settings.backgroundZones.begin(), settings.backgroundZones.end(), zones.begin());
                } });
            Setup::AgreeControl(context, std::array<uint64_t, 13>{id, periodic.Mask(), beginTime, endTime, foreground.size(), size.has_value(),
                                                                  size ? size->foreground.size() : 0, size && size->requests.has_value(),
                                                                  size ? size->field.index() : 0,
                                                                  uint64_t(settings.ghostLayers), bool(checkpoint), uint64_t(settings.margins.foregroundPolicy),
                                                                  size ? uint64_t(size->settings.balanceMode) : 0});
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(!source || source->id < UINT64_MAX - 1, "overset epoch overflow");
                DNDS_check_throw_info(tree.Context()->SharesResource(*context), "overset tree uses another communication context");
                DNDS_check_throw_info(foreground.size() == settings.margins.displacement.size() && settings.ghostLayers > 0,
                                      "overset domain/margin/ghost contract mismatch");
                if (source) source->Validate();
                if (size && size->field.index())
                    DNDS_check_throw_info(std::holds_alternative<Cartesian::SizeField<dim>>(size->field) &&
                                              bool(std::get<Cartesian::SizeField<dim>>(size->field)),
                                          "analytic sizing requires matching dimension");
                if (size && !size->foreground.empty())
                    DNDS_check_throw_info(size->foreground.size() == foreground.size(), "expected one size policy per foreground");
                if (size && size->requests)
                {
                    DNDS_check_throw_info(source, "owned BG requests require a committed source epoch");
                    size->requests->ValidateFor(source->backgroundCells, source);
                }
                settings.margins.Validate();
                prepared._sourceGuards = Guards(foreground);
                for (const auto &cell : solid) DNDS_check_throw_info(cell.role == MaterialRole::Solid, "solid input contains FG records");
                if (poses.empty()) poses.resize(foreground.size());
                DNDS_check_throw_info(poses.size() == foreground.size(), "expected one initial pose per foreground"); });
            auto check = [&](const char *phase)
            {
                context->LocalStage([&]
                                    { if (checkpoint) checkpoint(phase); });
            };
            auto capture = [&]
            {
                std::vector<ForegroundSnapshot::Input> slots;
                context->LocalStage([&]
                                    {
                    slots.reserve(foreground.size());
                    for(size_t body=0;body<foreground.size();++body)
                    {
                        const auto &fg = foreground[body];
                        ForegroundSnapshot::Input slot{fg.mesh.get(), uint32_t(body), nullptr, nullptr, fg.fieldVersion,
                                                        fg.distanceField, fg.interpolationErrorField};
                        if(fg.mesh)
                        {
                            // The registered bundle retains both fields through the batch.
                            slot.distance = fg.fields.Get<real>(*fg.mesh,fg.distanceField).get();
                            slot.error = fg.fields.Get<real>(*fg.mesh,fg.interpolationErrorField).get();
                        }
                        else DNDS_check_throw_info(fg.fields.Size() == 0, "absent FG domain supplied fields");
                        slots.push_back(std::move(slot));
                    } });
                return ForegroundSnapshot::CaptureBatch(context, slots);
            };
            auto snapshots = capture();
            check("captured");
            // Native publication may only have checked ghost IDs. Do the
            // global check once for an advancing group, including on resume.
            if (source && !source->foregroundIdsVerified && !foreground.empty())
                HandoffDetail::ValidateIdentities(context, source->assembly.Overlay().Owned());
            OversetUpdateCounters counters;
            const bool needsEdgeBalance = dim == 3 && settings.margins.foregroundPolicy != ForegroundPolicy::Staircase;
            if (size)
            {
                const auto generation = tree.Generation();
                const auto start = std::chrono::steady_clock::now();
                auto sizing = size->settings;
                if (needsEdgeBalance && sizing.balanceMode == DyadicTree::BalanceMode::Face)
                    sizing.balanceMode = DyadicTree::BalanceMode::FaceEdge;
                const auto *field = std::get_if<Cartesian::SizeField<dim>>(&size->field);
                const bool onlyAnalytic = field && size->foreground.empty() && !size->requests &&
                                          !MPI::AllreduceValue<MPI::Reduction::Max>(int(!size->owned.empty()), context->Communicator());
                if (onlyAnalytic)
                {
                    tree = Cartesian::PrepareSizeUpdate<dim>(tree, root, *field, size->version, sizing, {}, &counters.size.tree,
                                                             {}, {}, nullptr, periodic);
                }
                else
                {
                    std::vector<Cartesian::SizeContribution> owned;
                    std::string descriptor;
                    context->LocalStage([&]
                                        {
                        owned = size->owned;
                        for (size_t body = 0; body < size->foreground.size(); ++body)
                        {
                            const auto &policy = size->foreground[body];
                            descriptor += std::to_string(policy.cellField.size()) + "/" + policy.cellField;
                            for (auto bits : {Cartesian::SizeDetail::Bits(policy.multiplier),
                                              Cartesian::SizeDetail::Bits(policy.extraPadding),
                                              Cartesian::SizeDetail::Bits(settings.margins.displacement[body])})
                                descriptor += "/" + std::to_string(bits);
                            descriptor += ";";
                        } });
                    Setup::AgreeControl(context, descriptor);
                    context->LocalStage([&]
                                        {
                        for (size_t body = 0; body < size->foreground.size(); ++body)
                        {
                            const auto &policy = size->foreground[body];
                            DNDS_check_throw_info(std::isfinite(policy.multiplier) && policy.multiplier > 0 &&
                                                  std::isfinite(policy.extraPadding) && policy.extraPadding >= 0, "invalid FG sizing policy");
                            if (!snapshots[body]) continue;
                            const auto &snapshot = *snapshots[body];
                            const auto &fg = foreground[body];
                            const auto field = policy.cellField.empty() ? nullptr : fg.fields.Get<real>(*fg.mesh, policy.cellField);
                            const auto values = field ? std::make_optional(field->Read(snapshot.cellSpace)) : std::nullopt;
                            const auto padding = ElementsGeometry::NonnegativeSumUpper(policy.extraPadding, settings.margins.displacement[body]);
                            const Cartesian::MeshSizeSource spec{poses[body], policy.multiplier, padding};
                            owned.reserve(owned.size() + snapshot.cells.size());
                            for (size_t row = 0; row < snapshot.cells.size(); ++row)
                            {
                                std::optional<real> cap;
                                if (values)
                                {
                                    const auto entry = values->BorrowRow(row);
                                    DNDS_check_throw_info(entry.size() == 1, "expected one scalar FG cell size");
                                    cap = entry[0];
                                }
                                auto sourceCap=Cartesian::P1SizeContribution(snapshot.cells[row].Geometry(), spec, cap);
                                sourceCap.requireContained=true;
                                sourceCap.persistentCell=snapshot.cells[row].persistentId;
                                sourceCap.source=int(body);
                                owned.push_back(std::move(sourceCap));
                            }
                        } });
                    tree = Cartesian::PrepareDistributedSizeUpdate<dim>(tree, root, owned, size->backgroundCap,
                                                                        size->version, sizing, &counters.size, {},
                                                                        size->requests ? &*size->requests : nullptr, source, periodic,
                                                                        field ? *field : Cartesian::SizeField<dim>{}, false);
                }
                counters.adapted = tree.Generation() != generation;
                counters.size.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            // A retained publication already passed admission. Check initial
            // and adapted octrees before building material support or traces.
            if (needsEdgeBalance && (!source || size))
                context->Preflight(tree.IsBalanced(DyadicTree::BalanceMode::FaceEdge),
                                   "shared Q1 overset requires actual face-edge 2:1 balance in 3D");
            check("sized");
            auto assemble = [&]
            {
                std::vector<MaterialCell> material;
                std::vector<real> padding;
                context->LocalStage([&]
                                    {
                    material = solid;
                    for (size_t body = 0; body < foreground.size(); ++body)
                    {
                        if (snapshots[body]) material.insert(material.end(), snapshots[body]->cells.begin(), snapshots[body]->cells.end());
                        padding.push_back(settings.margins.SupportRadius(body));
                    } });
                ++counters.assemblies;
                auto overlay = SpatialOverlay<dim>::Build(tree, root, std::move(material), padding, id + 1, poses, settings.geometry);
                check("overlay");
                auto result = Assembly<dim>::Prepare(std::move(overlay), settings.margins, checkpoint, source ? &source->assembly : nullptr, true,
                                                     resume ? resume->masks : typename Assembly<dim>::RestoreMask{},
                                                     prepared._foregroundMigration);
                counters.overlays.push_back(result.Overlay().Counters());
                counters.assemblyPasses.push_back(result.Counters());
                return result;
            };
            auto assembly = assemble();
            auto interval = MotionInterval<dim>::Admit(assembly, motion, beginTime, endTime);
            check("motion-admitted");
            settings.partition.Agree(context);
            const bool force = !resume && (source ? settings.forceIntervalPartition : settings.forceInitialPartition);
            counters.forced = force;
            Setup::AgreeControl(context, std::array<uint64_t, 3>{uint64_t(settings.cutRule), settings.eagerPartition, force});
            const auto proposal = UnifiedPartition<dim>::Prepare(assembly, settings.weights, true, settings.cutRule,
                                                                 [&](const PlacementMetrics &current)
                                                                 {
                                                                     return !resume && (force || settings.eagerPartition ||
                                                                                        settings.partition.AssessCurrent(current, id, last).reason == PartitionReason::Requested);
                                                                 });
            counters.partitionPasses.push_back(proposal.Counters());
            const auto decision = resume ? PartitionDecision{} : proposal.Decide(settings.partition, id, last, force);
            check("placement-evaluated");
            context->Preflight(decision.action != PartitionAction::Reject, "overset proposal rejected by the configured placement policy");
            check("selected");
            auto metrics = proposal.Current();
            std::optional<Runtime::RowTransferPlan> backgroundRoute;
            const auto beforeRepartition = tree;
            if (decision.action == PartitionAction::Repartition)
            {
                counters.changedCuts = tree.Directory().Cuts() != proposal.Cuts();
                std::vector<std::vector<int>> targets(foreground.size());
                std::vector<NativeMigrationInput> requests;
                context->LocalStage([&]
                                    {
                    for(size_t body=0;body<foreground.size();++body)
                    {
                        if(snapshots[body]) targets[body]=NativeForegroundTargets(proposal,*snapshots[body]);
                        requests.push_back({body,foreground[body].mesh,foreground[body].fields,targets[body]});
                    } });
                auto migrated = UnifiedMigration<dim>::Prepare(context, proposal, requests, settings.ghostLayers, bool(source));
                for (size_t body = 0; body < foreground.size(); ++body)
                {
                    auto &moved = migrated.foreground[body];
                    foreground[body].mesh = std::move(moved.mesh);
                    foreground[body].fields = std::move(moved.fields);
                    counters.migratedForegroundCells += moved.movedCells;
                }
                prepared._foregroundMigration = std::move(migrated.cells);
                solid = std::move(migrated.solid);
                tree = std::move(migrated.tree);
                backgroundRoute = std::move(migrated.leaves);
                counters.solidMigration += migrated.solidMigration;
                counters.backgroundMigration += migrated.backgroundMigration;
                snapshots = capture();
                assembly = assemble();
                interval = MotionInterval<dim>::Admit(assembly, motion, beginTime, endTime);
                check("motion-admitted");
                const auto measured = UnifiedPartition<dim>::Prepare(assembly, settings.weights, false, settings.cutRule,
                                                                     [](const PlacementMetrics &)
                                                                     { return false; });
                check("placement-evaluated");
                metrics = measured.Current();
                counters.partitionPasses.push_back(measured.Counters());
                context->LocalStage([&]
                                    {
                    DNDS_check_throw_info(!settings.partition.loadEnabled || !settings.partition.hardLoad || metrics.imbalance <= settings.partition.loadTolerance,
                                          "actual migrated work violates hard load target");
                    DNDS_check_throw_info(!settings.partition.localityEnabled || !settings.partition.hardLocality || metrics.rho <= settings.partition.localityTolerance,
                                          "actual migrated incidence violates hard locality target"); });
            }
            check("migrated");
            const bool reuseBackground = source && source->cartesian.BoundaryZones() == zones && source->cartesian.Periodic().Mask() == periodic.Mask() &&
                                         tree.PublicationIdentity() == source->assembly.Overlay().Tree().PublicationIdentity();
            Setup::AgreeControl(context, std::array<uint64_t, 1>{reuseBackground});
            const auto background = reuseBackground ? source->backgroundCells : Cartesian::CartesianCellSpace<dim>::Build(Cartesian::CartesianTreeMesh<dim>::Build(tree, root, nullptr, zones, periodic));
            context->LocalStage([&]
                                {
                prepared._candidateGuards = Guards(foreground);
                prepared._candidate = std::make_shared<EpochState>(prepared._identity, id, std::move(settings), std::move(foreground),
                                                                 std::move(snapshots), std::move(assembly), std::move(interval), background);
                auto &next = *prepared._candidate;
                next.foregroundIdsVerified = bool(source);
                next.before = proposal.Current(); next.accepted = std::move(metrics); next.decision = decision;
                next.migration = decision.action == PartitionAction::Repartition ? proposal.Migration() : MigrationEstimate{};
                next.lastMigration = !resume && decision.action == PartitionAction::Repartition ? std::optional<uint64_t>(id) : last;
                next.backgroundMigration = std::move(backgroundRoute); next.counters = counters;
                if (next.backgroundMigration) next.repartitionSource = beforeRepartition;
                for (const auto &guard : prepared._sourceGuards) guard(); });
            check("prepared");
            return prepared;
        }
    };
}
