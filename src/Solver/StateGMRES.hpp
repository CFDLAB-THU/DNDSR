#pragma once

#include "DNDS/Core/Defines.hpp"
#include <Eigen/QR>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace DNDS::Linear
{
    enum class LinearStop
    {
        Converged,
        IterationLimit,
        ArnoldiBreakdown,
        PreconditionerBreakdown,
        NonFinite,
        /// Requested stationary corrections completed; no convergence norm
        /// was evaluated. Only the returned update's finiteness is certified.
        FixedCount
    };
    struct KrylovSettings
    {
        index maxIterations = 40;
        real relativeTolerance = 1e-8, absoluteTolerance = 1e-12;
        /// Gate convergence-triggered cycle exits. Restart, final iteration and
        /// breakdown still observe the true residual. Arnoldi products cannot
        /// be skipped: they define the Krylov basis, not just stopping policy.
        index residualCheckInterval = 1;
    };
    struct LinearIterationReport
    {
        LinearStop stop = LinearStop::IterationLimit;
        bool converged = false, usable = false;
        index iterations = 0, restarts = 0, operatorApplications = 0, preconditionerApplications = 0, innerProductBatches = 0;
        /// Stationary Jacobi work only; diagnostic residual exchanges are
        /// accounted by operatorApplications, not by jacobiInputExchanges.
        index jacobiSweeps = 0, jacobiInputExchanges = 0;
        /// NaN means that diagnostic was not evaluated before the stop.
        real initialTrueResidual = std::numeric_limits<real>::quiet_NaN();
        real trueResidual = std::numeric_limits<real>::quiet_NaN(), preconditionedResidual = std::numeric_limits<real>::quiet_NaN();
    };

    /// Restarted left-GMRES on an explicit state/algebra protocol. Operator/preconditioner and
    /// global inner products are supplied by the caller; no mesh, halo or
    /// physical-time policy is hidden in the mathematical iteration. Callbacks
    /// complete synchronously and coordinate distributed failures themselves.
    /// The per-instance operations adapter resolves placement and rejects unavailable backends.
    /// It may enqueue algebra on an explicit common lane; operator/product callbacks
    /// must order after those submissions and observe results before host decisions.
    /// The owner drains pending algebra before exposing Solve results. Default
    /// static-method adapters remain valid and preserve synchronous CPU semantics.
    template <class State, class Operations>
    class StateGMRES
    {
    public:
        using Field = State;
        using Operator = std::function<void(Field &, Field &)>;
        using Preconditioner = std::function<void(const Field &, Field &)>;
        /// Batched products <x,probe[k]>. Supply one fixed positive-definite
        /// inner product throughout a solve. The caller owns its communicator.
        using Products = std::function<std::vector<real>(const Field &, const std::vector<const Field *> &)>;

    private:
        Operations _operations;
        int _subspace;
        bool _busy = false;
        Field _solution, _action, _residual, _preconditioned, _work;
        std::vector<Field> _basis;
        MatrixXR _h;
        VectorXR _g, _cosine, _sine;
        static int Subspace(int count)
        {
            DNDS_check_throw_info(count > 0 && count < INT_MAX, "invalid GMRES subspace size");
            return count;
        }
        Field NewVector(const Field &prototype) const { return _operations.NewVector(prototype); }
        void Check(const Field &field) const { _operations.CheckCompatible(_solution, field); }
        void CheckSource(const Field &source, bool allowSolution) const
        {
            const auto check = [&](const Field &workspace)
            {
                if (allowSolution && &workspace == &_solution)
                    return;
                _operations.RequireDistinct(source, workspace);
            };
            for (const auto *field : {&_solution, &_action, &_residual, &_preconditioned, &_work})
                check(*field);
            for (const auto &field : _basis)
                check(field);
        }

    public:
        StateGMRES(const Field &prototype, int subspace, Operations operations = {})
            : _operations(std::move(operations)), _subspace(Subspace(subspace)), _solution(NewVector(prototype)), _action(NewVector(prototype)),
              _residual(NewVector(prototype)), _preconditioned(NewVector(prototype)), _work(NewVector(prototype)),
              _h(subspace + 1, subspace), _g(subspace + 1), _cosine(subspace), _sine(subspace)
        {
            _basis.reserve(size_t(subspace) + 1);
            for (int i = 0; i <= subspace; ++i)
                _basis.push_back(NewVector(prototype));
        }
        StateGMRES(const StateGMRES &) = delete;
        StateGMRES &operator=(const StateGMRES &) = delete;
        /// Preparation hook: bind persistent halos for exactly these mutable
        /// operator inputs. Their object addresses/storage stay fixed. Do not
        /// change layouts, retain conflicting views or mutate them during Solve.
        void VisitOperatorInputs(const std::function<void(Field &)> &visit)
        {
            DNDS_check_throw_info(!_busy, "cannot rebind a live GMRES iteration");
            visit(_solution);
            for (auto &field : _basis)
                visit(field);
        }
        /// Borrowed result; the next Solve overwrites it. Inspect the returned
        /// report: convergence requires a true-residual check, and usable also
        /// permits a finite iteration-limited inexact solve. Other stop reasons
        /// must not be applied as an accepted nonlinear correction.
        const Field &Solution() const { return _solution; }
        /// A pending dependency describes borrowed fields. No communication
        /// is started by the iteration. Controllers may collect the same kind
        /// of request across independent systems before satisfying any one.
        enum class Operation
        {
            Apply,
            Precondition,
            Products,
            Complete
        };

        /// One live cursor per workspace. Inputs and owner outlive the cursor.
        /// Complete the requested operation, then call Advance once. Advancing
        /// a product request supplies its globally agreed values in probe order.
        class Iteration
        {
            friend class StateGMRES;
            enum class Phase
            {
                RightNorm,
                InitialAction,
                InitialNorm,
                InitialPrecondition,
                InitialLeft,
                ScalePrecondition,
                ScaleNorm,
                ColumnAction,
                ColumnPrecondition,
                FirstPass,
                SecondPass,
                DirectionNorm,
                CheckAction,
                CheckNorm,
                CheckPrecondition,
                CheckLeft,
                SolutionNorm,
                Complete
            };
            StateGMRES &owner;
            const Field &rhs;
            const bool guess;
            const KrylovSettings settings;
            LinearIterationReport report;
            Operation pending = Operation::Complete;
            Phase phase = Phase::Complete;
            const Field *input = nullptr;
            Field *mutableInput = nullptr, *output = nullptr;
            std::vector<const Field *> probes;
            real normB = 0, target = 0, leftTarget = 0, beforeNorm = 0;
            int j = 0;
            bool closed = false;

            Iteration(StateGMRES &workspace, const Field &b, KrylovSettings controls, const Field *initial)
                : owner(workspace), rhs(b), guess(bool(initial)), settings(controls)
            {
                owner.Check(rhs);
                owner.CheckSource(rhs, false);
                if (initial)
                {
                    owner.Check(*initial);
                    owner.CheckSource(*initial, true);
                }
                DNDS_check_throw_info(!owner._busy && settings.maxIterations >= 0 && settings.residualCheckInterval > 0 &&
                                          std::isfinite(settings.relativeTolerance) && settings.relativeTolerance >= 0 &&
                                          std::isfinite(settings.absoluteTolerance) && settings.absoluteTolerance >= 0,
                                      "busy GMRES workspace or invalid controls");
                probes.reserve(size_t(owner._subspace) + 1);
                if (initial)
                    owner._operations.CopyGuess(owner._solution, *initial);
                else
                    owner._operations.Fill(owner._solution, real(0));
                Norm(rhs, Phase::RightNorm);
                owner._busy = true;
            }
            void Action(Field &x, Phase next)
            {
                pending = Operation::Apply;
                phase = next;
                mutableInput = &x;
                output = &owner._action;
                ++report.operatorApplications;
            }
            void PC(const Field &x, Field &y, Phase next)
            {
                pending = Operation::Precondition;
                phase = next;
                input = &x;
                output = &y;
                ++report.preconditionerApplications;
            }
            void Product(const Field &field, Phase next)
            {
                pending = Operation::Products;
                phase = next;
                input = &field;
                ++report.innerProductBatches;
            }
            void Norm(const Field &field, Phase next)
            {
                probes.assign(1, &field);
                Product(field, next);
            }
            void Complete(LinearStop stop)
            {
                report.stop = stop;
                report.converged = stop == LinearStop::Converged;
                report.usable = report.converged || stop == LinearStop::IterationLimit;
                pending = Operation::Complete;
                phase = Phase::Complete;
            }
            void Finish(LinearStop stop)
            {
                // A callback can annihilate a bad direction. Always check a
                // potentially usable nonzero iterate, even at the iteration cap.
                if ((stop == LinearStop::Converged || stop == LinearStop::IterationLimit) && (guess || report.iterations > 0))
                {
                    report.stop = stop;
                    return Norm(owner._solution, Phase::SolutionNorm);
                }
                Complete(stop);
            }
            void Cycle()
            {
                const real beta = report.preconditionedResidual;
                if (!std::isfinite(beta))
                    return Finish(LinearStop::NonFinite);
                if (beta == 0)
                    return Finish(LinearStop::PreconditionerBreakdown);
                owner._operations.Copy(owner._basis[0], owner._preconditioned);
                owner._operations.Scale(owner._basis[0], 1 / beta);
                owner._h.setZero();
                owner._g.setZero();
                owner._g[0] = beta;
                j = 0;
                Action(owner._basis[0], Phase::ColumnAction);
            }
            void FirstCycle(real preconditionedB)
            {
                leftTarget = std::max(settings.relativeTolerance * preconditionedB,
                                      normB > 0 ? settings.absoluteTolerance * (preconditionedB / normB) : real(0));
                if (!std::isfinite(preconditionedB) || !std::isfinite(leftTarget))
                    return Finish(LinearStop::NonFinite);
                Cycle();
            }
            void Projection(const std::vector<real> &values)
            {
                for (auto value : values)
                    if (!std::isfinite(value))
                        return Finish(LinearStop::NonFinite);
                if (phase == Phase::FirstPass)
                {
                    if (values.back() < 0)
                        return Finish(LinearStop::NonFinite);
                    beforeNorm = std::sqrt(values.back());
                    probes.pop_back();
                }
                for (int i = 0; i <= j; ++i)
                {
                    owner._h(i, j) += values[i];
                    owner._operations.Axpy(owner._work, -values[i], owner._basis[i]);
                }
                if (phase == Phase::FirstPass)
                    return Product(owner._work, Phase::SecondPass);
                Norm(owner._work, Phase::DirectionNorm);
            }
            void Column(real next)
            {
                if (!std::isfinite(next))
                    return Finish(LinearStop::NonFinite);
                owner._h(j + 1, j) = next;
                closed = next <= 32 * std::numeric_limits<real>::epsilon() * beforeNorm;
                if (!closed)
                {
                    owner._operations.Copy(owner._basis[j + 1], owner._work);
                    owner._operations.Scale(owner._basis[j + 1], 1 / next);
                }
                for (int i = 0; i < j; ++i)
                {
                    const real first = owner._h(i, j), second = owner._h(i + 1, j);
                    owner._h(i, j) = owner._cosine[i] * first + owner._sine[i] * second;
                    owner._h(i + 1, j) = -owner._sine[i] * first + owner._cosine[i] * second;
                }
                const real radius = std::hypot(owner._h(j, j), owner._h(j + 1, j));
                owner._cosine[j] = radius > 0 ? owner._h(j, j) / radius : 1;
                owner._sine[j] = radius > 0 ? owner._h(j + 1, j) / radius : 0;
                owner._h(j, j) = radius;
                owner._h(j + 1, j) = 0;
                owner._g[j + 1] = -owner._sine[j] * owner._g[j];
                owner._g[j] *= owner._cosine[j];
                ++report.iterations;

                const int used = j + 1;
                const bool observe = report.iterations % settings.residualCheckInterval == 0;
                if (!closed && !(observe && std::abs(owner._g[used]) <= leftTarget) &&
                    used < owner._subspace && report.iterations < settings.maxIterations)
                {
                    ++j;
                    return Action(owner._basis[j], Phase::ColumnAction);
                }
                const auto leastSquares = owner._h.topLeftCorner(used + 1, used).colPivHouseholderQr();
                // A zero operator produces a rank-zero projected system. It
                // is an algebraic breakdown, not a nonfinite update direction.
                if (!leastSquares.rank())
                    return Finish(LinearStop::ArnoldiBreakdown);
                const VectorXR coefficients = leastSquares.solve(owner._g.head(used + 1));
                if (!coefficients.allFinite())
                    return Finish(LinearStop::NonFinite);
                for (int i = 0; i < used; ++i)
                    owner._operations.Axpy(owner._solution, coefficients[i], owner._basis[i]);

                Action(owner._solution, Phase::CheckAction);
            }

        public:
            Iteration(const Iteration &) = delete;
            Iteration &operator=(const Iteration &) = delete;
            ~Iteration() { owner._busy = false; }
            Operation Next() const { return pending; }
            Field &OperatorInput() const
            {
                DNDS_check_throw_info(pending == Operation::Apply, "expected GMRES matrix action");
                return *mutableInput;
            }
            const Field &Input() const
            {
                DNDS_check_throw_info(pending == Operation::Products || pending == Operation::Precondition, "expected GMRES read input");
                return *input;
            }
            Field &Output() const
            {
                DNDS_check_throw_info(pending == Operation::Apply || pending == Operation::Precondition, "expected GMRES output");
                return *output;
            }
            const std::vector<const Field *> &Probes() const
            {
                DNDS_check_throw_info(pending == Operation::Products, "expected GMRES product request");
                return probes;
            }
            const LinearIterationReport &Report() const
            {
                DNDS_check_throw_info(pending == Operation::Complete, "GMRES iteration still has a pending operation");
                return report;
            }
            void Advance(const std::vector<real> &values = {})
            {
                DNDS_check_throw_info(pending != Operation::Complete &&
                                          values.size() == (pending == Operation::Products ? probes.size() : size_t(0)),
                                      "unexpected GMRES completion or invalid product count");
                const auto norm = [&]
                { return values[0] >= 0 ? std::sqrt(values[0]) : std::numeric_limits<real>::quiet_NaN(); };
                switch (phase)
                {
                case Phase::RightNorm:
                    normB = norm();
                    if (!std::isfinite(normB))
                        return Finish(LinearStop::NonFinite);
                    target = std::max(settings.absoluteTolerance, settings.relativeTolerance * normB);
                    if (guess)
                        return Action(owner._solution, Phase::InitialAction);
                    owner._operations.Copy(owner._residual, rhs);
                    return Norm(owner._residual, Phase::InitialNorm);
                case Phase::InitialAction:
                case Phase::CheckAction:
                    owner._operations.LinearCombination(owner._residual, real(1), rhs, real(-1), owner._action);
                    return Norm(owner._residual, phase == Phase::InitialAction ? Phase::InitialNorm : Phase::CheckNorm);
                case Phase::InitialNorm:
                    report.initialTrueResidual = report.trueResidual = norm();
                    if (!std::isfinite(report.trueResidual))
                        return Finish(LinearStop::NonFinite);
                    if (report.trueResidual <= target)
                        return Finish(LinearStop::Converged);
                    if (!settings.maxIterations)
                        return Finish(LinearStop::IterationLimit);
                    return PC(owner._residual, owner._preconditioned, Phase::InitialPrecondition);
                case Phase::InitialPrecondition:
                case Phase::CheckPrecondition:
                    return Norm(owner._preconditioned, phase == Phase::InitialPrecondition ? Phase::InitialLeft : Phase::CheckLeft);
                case Phase::InitialLeft:
                    report.preconditionedResidual = norm();
                    if (guess)
                        return PC(rhs, owner._work, Phase::ScalePrecondition);
                    return FirstCycle(report.preconditionedResidual);
                case Phase::ScalePrecondition:
                    return Norm(owner._work, Phase::ScaleNorm);
                case Phase::ScaleNorm:
                    return FirstCycle(norm());
                case Phase::ColumnAction:
                    return PC(owner._action, owner._work, Phase::ColumnPrecondition);
                case Phase::ColumnPrecondition:
                    probes.clear();
                    for (int i = 0; i <= j; ++i)
                        probes.push_back(&owner._basis[i]);
                    probes.push_back(&owner._work);
                    return Product(owner._work, Phase::FirstPass);
                case Phase::FirstPass:
                case Phase::SecondPass:
                    return Projection(values);
                case Phase::DirectionNorm:
                    return Column(norm());
                case Phase::CheckNorm:
                    report.trueResidual = norm();
                    if (!std::isfinite(report.trueResidual))
                        return Finish(LinearStop::NonFinite);
                    return PC(owner._residual, owner._preconditioned, Phase::CheckPrecondition);
                case Phase::CheckLeft:
                    report.preconditionedResidual = norm();
                    if (!std::isfinite(report.preconditionedResidual))
                        return Finish(LinearStop::NonFinite);
                    if (report.trueResidual <= target)
                        return Finish(LinearStop::Converged);
                    if (closed)
                        return Finish(LinearStop::ArnoldiBreakdown);
                    if (report.iterations >= settings.maxIterations)
                        return Finish(LinearStop::IterationLimit);
                    ++report.restarts;
                    return Cycle();
                case Phase::SolutionNorm:
                    return Complete(values[0] >= 0 && std::isfinite(values[0]) ? report.stop : LinearStop::NonFinite);
                case Phase::Complete:
                    break;
                }
                DNDS_check_throw_info(false, "GMRES advanced past completion");
            }
        };
        std::unique_ptr<Iteration> Begin(const Field &rhs, KrylovSettings settings = {}, const Field *initialGuess = nullptr)
        {
            return std::unique_ptr<Iteration>(new Iteration(*this, rhs, settings, initialGuess));
        }
        LinearIterationReport Solve(const Field &rhs, const Operator &apply, const Preconditioner &precondition,
                                    const Products &products, KrylovSettings settings = {}, const Field *initialGuess = nullptr)
        {
            DNDS_check_throw_info(apply && precondition && products, "invalid GMRES callbacks");
            auto cursor = Begin(rhs, settings, initialGuess);
            while (cursor->Next() != Operation::Complete)
            {
                switch (cursor->Next())
                {
                case Operation::Apply:
                    apply(cursor->OperatorInput(), cursor->Output());
                    cursor->Advance();
                    break;
                case Operation::Precondition:
                    precondition(cursor->Input(), cursor->Output());
                    cursor->Advance();
                    break;
                case Operation::Products:
                    cursor->Advance(products(cursor->Input(), cursor->Probes()));
                    break;
                case Operation::Complete:
                    break;
                }
            }
            return cursor->Report();
        }
    };
}
