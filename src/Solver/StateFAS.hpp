#pragma once

#include "DNDS/Algebra/ComponentSelection.hpp"
#include <algorithm>
#include <functional>
#include <cstring>
#include <memory>
#include <optional>

namespace DNDS::Multigrid
{
    template <class TState>
    struct StateFASLevel
    {
        /// Shallow retained state owner. Storage is distinct between levels;
        /// callbacks may bind its allocation before constructing the hierarchy.
        TState state;
        /// F(U), including physical mass when present. Own communication here;
        /// input ghosts may be refreshed but owned inputs remain unchanged.
        std::function<void(TState &, TState &)> apply;
        /// Relax F(U)=source, at most the requested number of corrections.
        /// Return actual corrections; throw on an unusable numerical result.
        std::function<index(TState &, const TState &, index)> smooth;
        /// Optional physical update policy (e.g. flow PP). Default is U+=delta.
        std::function<void(TState &, const TState &)> update;
        /// Required for a proper subset cycle. Solve only the selected
        /// equations with all remaining owned components frozen. Selection is
        /// normalized, nonempty and identical across levels. This is a
        /// principal-system smoother, not a full solve followed by masking.
        std::function<index(TState &, const TState &, index, const std::vector<index> &)> smoothSelected;
        /// Optional operator with a common linear term removed analytically.
        /// Used only by an identity-state edge declaring matching cancellation.
        /// The full apply/smoother still describes the actual level equation.
        std::function<void(TState &, TState &)> applyForIdentityTau;
    };
    template <class TState>
    struct StateFASTransfer
    {
        /// State and residual restriction are different operators in general.
        std::function<void(const TState &, TState &)> restrictState, restrictResidual;
        std::function<void(const TState &, TState &)> prolongCorrection;
        /// Caller proves restriction is identity in physical state and the
        /// removed linear term is identical on both levels. Both level tau
        /// operators must exist. This avoids subtracting large common U/dt.
        bool cancelIdentityLinearTerm = false;
    };
    struct FASCycleSettings
    {
        index preSmooth = 1, postSmooth = 1, coarseSmooth = 8;
        /// Empty selects the full state. Otherwise select distinct component
        /// indices, common to all levels; restriction still transfers the full
        /// background state and residual for nonlinear tau construction.
        std::vector<index> updateComponents;
        /// Optional counts indexed from the finest level, excluding the
        /// coarsest (which uses coarseSmooth). Empty retains the scalar policy.
        /// This expresses e.g. one fine and four intermediate corrections
        /// without multiplying the work on every upper level.
        std::vector<index> preSmoothByLevel, postSmoothByLevel;
    };
    /// One operation on the current level. Restrict moves the cursor to its child after
    /// forming the FAS source. Prolong applies the correction and returns to the parent.
    enum class FASOperation
    {
        PreSmooth,
        Restrict,
        CoarseSmooth,
        Prolong,
        PostSmooth
    };

    struct FASCycleReport
    {
        index cycles = 0, operatorEvaluations = 0;
        std::vector<index> corrections;
    };
    /// Full Approximation Scheme V-cycle over explicit levels and transfers.
    /// The hierarchy does not own mesh construction, equation physics, stopping
    /// criteria, time history or communicator policy. Operations supplies owned
    /// algebra, allocation/layout checks, binding/version checks and selected
    /// component access; it must reject unsupported backends. New mesh/coarsening families
    /// provide level operators and three transfer maps, not a new recursion.
    ///
    /// Callbacks complete synchronously and coordinate distributed errors before
    /// communication. All ranks use the same hierarchy/cycle order. LocalStage
    /// optionally coordinates local algebra failures. Caller serializes access,
    /// retains callback resources and releases conflicting views before Apply.
    /// The Operations contract is NewVector, Binding::Check, CheckCompatible,
    /// RequireDistinct, ComponentNumber, Copy/LinearCombination/Axpy, CheckFrozen,
    /// ProjectCorrection and AddSelected. It performs no hidden communication.
    /// Write provided allocations without rebinding outputs. A failed cycle may
    /// leave partial level states; restore the trial and rebuild before retry.
    template <class TState, class Operations>
    class StateFASCycle
    {
    public:
        using Field = TState;
        using LevelDefinition = StateFASLevel<Field>;
        using TransferDefinition = StateFASTransfer<Field>;
        using LocalStage = std::function<void(const std::function<void()> &)>;
        enum class ScratchKind
        {
            Value,
            Residual,
            Correction
        };
        struct Scratch
        {
            Field field;
            /// Keeps a reserved borrow alive through all consumers. Synchronous
            /// callbacks must release numerical views before this scope ends.
            std::shared_ptr<void> retention;
        };
        /// Optional prepared workspace adapter. Lane 0 is the current level,
        /// lane 1 its child. Acquisitions never span recursive descent.
        using AcquireScratch = std::function<Scratch(index, ScratchKind, index)>;

    private:
        Operations _operations;
        struct Level
        {
            LevelDefinition operation;
            Field source, reference;
            std::optional<Field> value, residual, correction;
            std::optional<Field> frozen;
            typename Operations::Binding binding;
            explicit Level(LevelDefinition input, bool pooled)
                : operation(std::move(input)), source(Operations::NewVector(operation.state)), reference(Operations::NewVector(operation.state)),
                  binding(operation.state)
            {
                if (!pooled)
                {
                    value.emplace(Operations::NewVector(operation.state));
                    residual.emplace(Operations::NewVector(operation.state));
                    correction.emplace(Operations::NewVector(operation.state));
                }
            }
        };
        std::vector<std::unique_ptr<Level>> _levels;
        std::vector<TransferDefinition> _transfers;
        FASCycleSettings _settings;
        LocalStage _local;
        AcquireScratch _acquireScratch;
        Scratch Acquire(index level, ScratchKind kind, index lane)
        {
            if (_acquireScratch)
            {
                auto result = _acquireScratch(level, kind, lane);
                Operations::CheckCompatible(result.field, _levels[level]->operation.state);
                for (const auto &other : _levels)
                {
                    Operations::RequireDistinct(result.field, other->operation.state);
                    Operations::RequireDistinct(result.field, other->source);
                    Operations::RequireDistinct(result.field, other->reference);
                    if (other->frozen)
                        Operations::RequireDistinct(result.field, *other->frozen);
                }
                return result;
            }
            auto &data = *_levels[level];
            return {*(kind == ScratchKind::Value ? data.value : kind == ScratchKind::Residual ? data.residual
                                                                                              : data.correction),
                    {}};
        }
        bool _failed = false;
        bool Selected() const { return !_settings.updateComponents.empty(); }
        void SaveFrozen(Level &level)
        {
            if (Selected())
                _operations.Copy(*level.frozen, level.operation.state);
        }
        void CheckFrozen(const Level &level) const
        {
            if (!Selected())
                return;
            _operations.CheckFrozen(level.operation.state, *level.frozen, _settings.updateComponents);
        }
        void ProjectCorrection(Field &correction) const
        {
            if (Selected())
                _operations.ProjectCorrection(correction, _settings.updateComponents);
        }
        template <class F>
        void RunLocal(F &&run) const
        {
            if (_local)
                _local(std::forward<F>(run));
            else
                run();
        }
        static void CheckBinding(const Level &level)
        {
            level.binding.Check(level.operation.state);
        }
        index PreCount(index level) const
        {
            return _settings.preSmoothByLevel.empty() ? _settings.preSmooth : _settings.preSmoothByLevel[level];
        }
        index PostCount(index level) const
        {
            return _settings.postSmoothByLevel.empty() ? _settings.postSmooth : _settings.postSmoothByLevel[level];
        }
        bool _busy = false;
        void ValidateSchedule(const std::vector<FASOperation> &steps) const
        {
            const index last = index(_levels.size()) - 1;
            RunLocal([&]
                     {
                index level = 0;
                bool smoothedCoarse = false;
                for (auto op : steps)
                {
                    switch (op)
                    {
                    case FASOperation::PreSmooth:
                    case FASOperation::PostSmooth:
                        DNDS_check_throw_info(level < last, "FAS pre/post smoother requires a finer level");
                        break;
                    case FASOperation::CoarseSmooth:
                        DNDS_check_throw_info(level == last, "FAS coarse smoother requires the coarsest level");
                        smoothedCoarse = true;
                        break;
                    case FASOperation::Restrict:
                        DNDS_check_throw_info(level < last, "FAS restriction has no child level");
                        ++level;
                        break;
                    case FASOperation::Prolong:
                        DNDS_check_throw_info(level > 0, "FAS prolongation has no parent level");
                        --level;
                        break;
                    default:
                        DNDS_check_throw_info(false, "unknown FAS operation");
                    }
                }
                DNDS_check_throw_info(level == 0 && smoothedCoarse, "FAS traversal must smooth the coarsest level and return to the finest"); });
        }
        void Enter(const Field &source, index cycles)
        {
            RunLocal([&]
                     {
                Operations::CheckCompatible(State(), source);
                DNDS_check_throw_info(!_failed && !_busy, "FAS callback failed; rebuild the hierarchy before reuse");
                DNDS_check_throw_info(cycles > 0, "invalid FAS cycle count");
                for (const auto &level : _levels)
                {
                    CheckBinding(*level);
                    Operations::RequireDistinct(source, level->operation.state);
                }
                _operations.Copy(_levels.front()->source, source); });
        }

    public:
        StateFASCycle(std::vector<LevelDefinition> levels, std::vector<TransferDefinition> transfers, FASCycleSettings settings = {}, LocalStage local = {}, AcquireScratch acquireScratch = {}, Operations operations = {})
            : _operations(std::move(operations)), _transfers(std::move(transfers)), _settings(settings), _local(std::move(local)), _acquireScratch(std::move(acquireScratch))
        {
            RunLocal([&]
                     {
                DNDS_check_throw_info(!levels.empty() && _transfers.size() + 1 == levels.size() && settings.preSmooth >= 0 && settings.postSmooth >= 0 && settings.coarseSmooth > 0,
                                      "invalid FAS hierarchy or sweep controls");
                for (const auto *counts : {&settings.preSmoothByLevel, &settings.postSmoothByLevel})
                    DNDS_check_throw_info(counts->empty() ||
                                              (counts->size() == _transfers.size() &&
                                               std::all_of(counts->begin(), counts->end(), [](index count) { return count >= 0; })),
                                          "FAS per-level smoothing needs one nonnegative count per noncoarsest level");
                const index width = Operations::ComponentNumber(levels.front().state);
                _settings.updateComponents = Algebra::ComponentSelection(width, settings.updateComponents).Indices();
                _levels.reserve(levels.size());
                for (auto &level : levels)
                {
                    DNDS_check_throw_info(level.apply && level.smooth, "FAS level is missing an operator or smoother");
                    DNDS_check_throw_info(!Selected() || (Operations::ComponentNumber(level.state) == width && level.smoothSelected),
                                          "selected FAS needs equal level widths and principal-system smoothers");
                    Operations::CheckCompatible(level.state, level.state);
                    for (const auto &existing : _levels)
                        Operations::RequireDistinct(level.state, existing->operation.state);
                    _levels.push_back(std::make_unique<Level>(std::move(level), bool(_acquireScratch)));
                    if (Selected())
                        _levels.back()->frozen.emplace(Operations::NewVector(_levels.back()->operation.state));
                }
                for (const auto &transfer : _transfers)
                    DNDS_check_throw_info(transfer.restrictState && transfer.restrictResidual && transfer.prolongCorrection, "FAS edge is missing a transfer"); });
            RunLocal([&]
                     {
                for (index edge = 0; edge < index(_transfers.size()); ++edge)
                    DNDS_check_throw_info(!_transfers[edge].cancelIdentityLinearTerm ||
                                              (_levels[edge]->operation.applyForIdentityTau && _levels[edge + 1]->operation.applyForIdentityTau),
                                          "identity FAS cancellation requires both reduced operators"); });
        }
        StateFASCycle(const StateFASCycle &) = delete;
        StateFASCycle &operator=(const StateFASCycle &) = delete;
        const Field &State(index level = 0) const { return _levels.at(level)->operation.state; }

        /// One local dependency at a time. Scratch and binding stamps stay
        /// live through both evaluations on a restriction edge. There is no
        /// pending transfer or collective in a request. The controller supplies
        /// its result by writing the borrowed fields, then advances the visit.
        enum class Request
        {
            Smooth,
            FineValue,
            CoarseValue,
            Update,
            Complete
        };
        class Visit final
        {
            friend class StateFASCycle;
            StateFASCycle &owner;
            std::vector<FASOperation> steps;
            index cycles, level = 0, count = 0;
            size_t at = 0;
            Request next = Request::Complete;
            FASCycleReport report;
            using Stamp = typename Operations::Binding;
            std::optional<Stamp> input, output, sourceBinding, differenceBinding;
            std::optional<Scratch> fineValue, fineResidual, coarseValue, coarseResidual;
            std::optional<Scratch> fineCorrection, coarseCorrection;
            Visit(StateFASCycle &owner, const Field &source, std::vector<FASOperation> steps, index cycles)
                : owner(owner), steps(std::move(steps)), cycles(cycles)
            {
                owner.Enter(source, cycles);
                report.corrections.assign(owner._levels.size(), 0);
                owner._busy = true;
                try
                {
                    Select();
                }
                catch (...)
                {
                    owner._busy = false;
                    owner._failed = true;
                    throw;
                }
            }
            void StampEvaluation()
            {
                owner.RunLocal([&]
                               {
                    CheckBinding(*owner._levels[LevelIndex()]);
                    input.emplace(State());
                    output.emplace(Value()); });
            }
            void CompleteEvaluation()
            {
                owner.RunLocal([&]
                               {input->Check(State(),true);output->Check(Value()); });
                input.reset();
                output.reset();
                ++report.operatorEvaluations;
            }
            void Coarse()
            {
                auto &fine = *owner._levels[level];
                auto &coarse = *owner._levels[level + 1];
                auto &transfer = owner._transfers[level];
                if (!transfer.cancelIdentityLinearTerm)
                    owner.RunLocal([&]
                                   { owner._operations.LinearCombination(fineResidual->field, real(1), fine.source, real(-1), fineValue->field); });
                transfer.restrictState(fine.operation.state, coarse.operation.state);
                owner.RunLocal([&]
                               { CheckBinding(coarse); });
                owner.RunLocal([&]
                               {
                owner._operations.Copy(coarse.reference, coarse.operation.state);
                sourceBinding.emplace(coarse.source);
                if (transfer.cancelIdentityLinearTerm) differenceBinding.emplace(coarseResidual->field); });

                next = Request::CoarseValue;
                StampEvaluation();
            }
            void Restrict()
            {
                auto &fine = *owner._levels[level];
                auto &coarse = *owner._levels[level + 1];
                auto &transfer = owner._transfers[level];
                if (transfer.cancelIdentityLinearTerm)
                {
                    transfer.restrictResidual(fineValue->field, coarseResidual->field);
                    owner.RunLocal([&]
                                   {
                    differenceBinding->Check(coarseResidual->field);
                    owner._operations.Axpy(coarseResidual->field, real(-1), coarseValue->field); });
                    transfer.restrictResidual(fine.source, coarse.source);
                    owner.RunLocal([&]
                                   {
                    sourceBinding->Check(coarse.source);
                    // Form the small spatial difference first, then add the
                    // history source once. Two separate additions to a large
                    // resOther can lose a representable net tau correction.
                    owner._operations.Axpy(coarse.source, real(-1), coarseResidual->field); });
                }
                else
                {
                    transfer.restrictResidual(fineResidual->field, coarse.source);
                    owner.RunLocal([&]
                                   {
                    sourceBinding->Check(coarse.source);
                    owner._operations.Axpy(coarse.source, real(1), coarseValue->field); });
                }

                sourceBinding.reset();
                differenceBinding.reset();
                coarseResidual.reset();
                coarseValue.reset();
                fineResidual.reset();
                fineValue.reset();
                ++level;
            }
            void Prolong()
            {
                auto &fine = *owner._levels[level];
                auto &coarse = *owner._levels[level + 1];
                auto &transfer = owner._transfers[level];
                coarseCorrection.emplace(owner.Acquire(level + 1, ScratchKind::Correction, 1));
                fineCorrection.emplace(owner.Acquire(level, ScratchKind::Correction, 0));
                std::optional<typename Operations::Binding> correctionBinding;
                owner.RunLocal([&]
                               {
                owner._operations.LinearCombination(coarseCorrection->field, real(1), coarse.operation.state, real(-1), coarse.reference);
                correctionBinding.emplace(fineCorrection->field); });
                transfer.prolongCorrection(coarseCorrection->field, fineCorrection->field);
                owner.RunLocal([&]
                               {
                correctionBinding->Check(fineCorrection->field);
                owner.ProjectCorrection(fineCorrection->field); owner.SaveFrozen(fine); });

                next = Request::Update;
            }
            void Select()
            {
                if (at == steps.size())
                {
                    if (++report.cycles == cycles)
                    {
                        next = Request::Complete;
                        return;
                    }
                    at = 0;
                }
                const auto op = steps.at(at++);
                switch (op)
                {
                case FASOperation::Restrict:
                    fineValue.emplace(owner.Acquire(level, ScratchKind::Value, 0));
                    fineResidual.emplace(owner.Acquire(level, ScratchKind::Residual, 0));
                    coarseValue.emplace(owner.Acquire(level + 1, ScratchKind::Value, 1));
                    coarseResidual.emplace(owner.Acquire(level + 1, ScratchKind::Residual, 1));
                    next = Request::FineValue;
                    StampEvaluation();
                    return;
                case FASOperation::Prolong:
                    --level;
                    return Prolong();
                case FASOperation::PreSmooth:
                    count = owner.PreCount(level);
                    break;
                case FASOperation::CoarseSmooth:
                    count = owner._settings.coarseSmooth;
                    break;
                case FASOperation::PostSmooth:
                    count = owner.PostCount(level);
                    break;
                }
                if (count && owner.Selected())
                    owner.RunLocal([&]
                                   { owner.SaveFrozen(*owner._levels[level]); });
                next = Request::Smooth;
            }

        public:
            Visit(const Visit &) = delete;
            Visit &operator=(const Visit &) = delete;
            ~Visit()
            {
                owner._busy = false;
                if (next != Request::Complete)
                    owner._failed = true;
            }
            Request Next() const { return next; }
            index LevelIndex() const { return level + index(next == Request::CoarseValue); }
            Field &State() const { return owner._levels.at(LevelIndex())->operation.state; }
            const Field &Source() const { return owner._levels.at(LevelIndex())->source; }
            index Count() const
            {
                DNDS_check_throw_info(next == Request::Smooth, "no FAS smoother requested");
                return count;
            }
            bool IdentityTau() const
            {
                DNDS_check_throw_info(next == Request::FineValue || next == Request::CoarseValue, "no FAS evaluation requested");
                return owner._transfers.at(level).cancelIdentityLinearTerm;
            }
            Field &Value()
            {
                DNDS_check_throw_info(next == Request::FineValue || next == Request::CoarseValue, "no FAS output requested");
                return next == Request::FineValue ? fineValue->field : coarseValue->field;
            }
            const Field &Correction() const
            {
                DNDS_check_throw_info(next == Request::Update, "no FAS correction requested");
                return fineCorrection->field;
            }
            const FASCycleReport &Report() const
            {
                DNDS_check_throw_info(next == Request::Complete, "FAS visit incomplete");
                return report;
            }
            void Advance(index actual = 0)
            {
                DNDS_check_throw_info(next != Request::Complete && (next == Request::Smooth || !actual),
                                      "invalid FAS request completion");
                switch (next)
                {
                case Request::Smooth:
                    owner.RunLocal([&]
                                   {
                        DNDS_check_throw_info(actual>=0 && actual<=count,"invalid FAS smoother count");
                        if(count)
                        {
                            auto &entry=*owner._levels[level];
                            CheckBinding(entry);owner.CheckFrozen(entry);
                        } });
                    report.corrections[level] += actual;
                    break;
                case Request::FineValue:
                    CompleteEvaluation();
                    return Coarse();
                case Request::CoarseValue:
                    CompleteEvaluation();
                    Restrict();
                    break;
                case Request::Update:
                    owner.RunLocal([&]
                                   {auto &entry=*owner._levels[level]; CheckBinding(entry); owner.CheckFrozen(entry); });
                    fineCorrection.reset();
                    coarseCorrection.reset();
                    break;
                case Request::Complete:
                    break;
                }
                Select();
            }
        };
        std::unique_ptr<Visit> Begin(const Field &source, index cycles = 1)
        {
            std::vector<FASOperation> steps;
            const auto last = _transfers.size();
            for (size_t i = 0; i < last; ++i)
            {
                steps.push_back(FASOperation::PreSmooth);
                steps.push_back(FASOperation::Restrict);
            }
            steps.push_back(FASOperation::CoarseSmooth);
            for (size_t i = 0; i < last; ++i)
            {
                steps.push_back(FASOperation::Prolong);
                steps.push_back(FASOperation::PostSmooth);
            }
            return std::unique_ptr<Visit>(new Visit(*this, source, std::move(steps), cycles));
        }
        FASCycleReport Apply(const Field &source, index cycles = 1)
        {
            return Drive(Begin(source, cycles));
        }
        /// Validate an externally supplied walk before mutating level fields.
        FASCycleReport ApplySchedule(const Field &source, const std::vector<FASOperation> &steps)
        {
            ValidateSchedule(steps);
            return Drive(std::unique_ptr<Visit>(new Visit(*this, source, steps, 1)));
        }

    private:
        FASCycleReport Drive(std::unique_ptr<Visit> visit)
        {
            while (visit->Next() != Request::Complete)
            {
                auto &operation = _levels.at(visit->LevelIndex())->operation;
                auto &state = visit->State();
                if (visit->Next() == Request::Smooth)
                {
                    const auto count = visit->Count();
                    const auto actual = !count ? 0 : Selected() ? operation.smoothSelected(state, visit->Source(), count, _settings.updateComponents)
                                                                : operation.smooth(state, visit->Source(), count);
                    visit->Advance(actual);
                    continue;
                }
                if (visit->Next() == Request::Update)
                {
                    if (operation.update)
                        operation.update(state, visit->Correction());
                    else
                        RunLocal([&]
                                 { _operations.AddSelected(state, visit->Correction(), _settings.updateComponents); });
                }
                else
                {
                    const auto &apply = visit->IdentityTau() ? operation.applyForIdentityTau : operation.apply;
                    apply(state, visit->Value());
                }
                visit->Advance();
            }
            return visit->Report();
        }
    };
}
