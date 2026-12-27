#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/Core/PackedSums.hpp"
#include "Cauchy/Implicit/LinearSolver.hpp"
#include "Cauchy/Implicit/IterationChecks.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"

namespace DNDS::Cauchy::Detail
{
    namespace R = Runtime;
    /// A solve shape is common knowledge from configuration, including on
    /// an excluded rank. No vote is needed to discover a fixed sweep.
    struct LinearRounds
    {
        LinearSolveSettings settings;
        size_t slots = 1;
        std::shared_ptr<R::CommunicationContext> control, transfers;
        std::shared_ptr<RankExecution> rank;
        std::unique_ptr<PackedSums> products;
        bool Observe(index round) const
        {
            return settings.stopping != "fixedCount" && round <= settings.maxIterations &&
                   (round % settings.residualCheckInterval == 0 || round == settings.maxIterations);
        }
    };

    /// A single scheduling path for the standalone vector driver, rank
    /// graph and independent equation systems. Delimit actions by their
    /// data dependencies. In particular, a complete independent solve is
    /// never called as part of visiting one domain in a Simulation.
    template <class Data>
    class LinearBatch
    {
        using LinearProfile = typename Data::Profile;
        using Field = typename Data::Field;
        using Ops = typename Data::Ops;
        using Request = typename Data::GMRES::Operation;
        using Cursor = typename Data::GMRES::Iteration;
        enum class Op
        {
            Matrix,
            Jacobi,
            SGS
        };
        struct Solve
        {
            size_t slot;
            Data &d;
            const Field &rhs;
            OptionalRef<const Field> guess;
            const std::vector<real> &scales;
            OptionalRef<IterationChecks> checks;
            R::SessionAccess::Lease lease;
            typename Data::MatrixAccess access;
            Linear::LinearIterationReport report;
            std::unique_ptr<Cursor> cursor;
            OptionalRef<Field> current, destination;
            real target = 0;
            bool stopped = false;
            OptionalRef<const Field> product;
            std::vector<const Field *> probes;
            std::vector<real> values;
            R::Array<real> local;
            std::optional<typename LinearProfile::Scope> total;

            Solve(size_t slot, Data &d, const Field &rhs, OptionalRef<const Field> guess, const std::vector<real> &scales,
                  OptionalRef<IterationChecks> checks)
                : slot(slot), d(d), rhs(rhs), guess(guess), scales(scales), checks(checks), lease(d.session.Acquire()) {}
            bool Fixed() const { return d.settings.stopping == "fixedCount"; }
            bool DefectCorrection() const
            {
                const auto &m = d.settings.method;
                return m == "ilu" || m == "amg" || m == "amgx";
            }
            bool Zero() const { return !guess && report.iterations == 0; }
            bool Due() const
            {
                return !Fixed() && (report.iterations % d.settings.residualCheckInterval == 0 ||
                                    report.iterations == d.settings.maxIterations);
            }
            bool NeedsDefect() const
            {
                return !cursor && !stopped && !Zero() &&
                       (Due() || (DefectCorrection() && report.iterations < d.settings.maxIterations));
            }
            bool Ready(Request r) const { return cursor && cursor->Next() == r; }
            void Prepare()
            {
                total.emplace(d.profile, LinearProfile::Total);
                d.Prepare(rhs, guess, scales, checks, access);
            }
            void Begin()
            {
                const auto &q = d.settings;
                if (d.gmres)
                {
                    cursor = d.gmres->Begin(rhs, {q.maxIterations, q.relativeTolerance, q.absoluteTolerance, q.residualCheckInterval}, guess.Get());
                    return;
                }
                current.Emplace(*d.solution);
                destination.Emplace(d.next);
                if (guess)
                    d.algebra.CopyGuess(*current, *guess);
                else if (DefectCorrection() && !Fixed())
                    d.Clear(*current);
            }
            void Norm(const Field &value)
            {
                ++report.innerProductBatches;
                product.Emplace(value);
                probes.assign(1, &value);
            }
            void SetTarget(real b)
            {
                target = std::max(d.settings.absoluteTolerance, d.settings.relativeTolerance * b);
            }
            void Observe()
            {
                if (cursor)
                {
                    if (product)
                        cursor->Advance(values);
                    return;
                }
                if (stopped)
                    return;
                if (Due())
                {
                    report.trueResidual = std::sqrt(values[0]);
                    if (Zero())
                        SetTarget(report.trueResidual);
                    if (!report.iterations)
                        report.initialTrueResidual = report.trueResidual;
                    stopped = !std::isfinite(report.trueResidual) || report.trueResidual <= target;
                }
                stopped |= report.iterations >= d.settings.maxIterations;
            }
            void FinishStationary()
            {
                auto &x = *d.solution;
                if (Zero())
                    d.algebra.Fill(x, 0);
                else if (current.Get() != &x)
                    d.algebra.Copy(x, *current);
                if (!Fixed())
                {
                    report.converged = std::isfinite(report.trueResidual) && report.trueResidual <= target;
                    report.stop = !std::isfinite(report.trueResidual) ? Linear::LinearStop::NonFinite : report.converged ? Linear::LinearStop::Converged
                                                                                                                         : Linear::LinearStop::IterationLimit;
                    if (report.stop != Linear::LinearStop::NonFinite)
                        Norm(x);
                }
                else if (checks)
                {
                    d.QueueFinite(x, checks);
                    report.usable = true; // Provisional until IterationChecks::Observe.
                }
            }
        };
        struct Action
        {
            Solve &solve;
            Op op;
            Field &x, &y;
            OptionalRef<const Field> rhs;
            bool zero = false;
            std::optional<typename Data::Iteration> iteration;
            Action(Solve &solve, Op op, Field &x, Field &y, OptionalRef<const Field> rhs = {}, bool zero = false)
                : solve(solve), op(op), x(x), y(y), rhs(rhs), zero(zero) {}
            bool Middle() const { return op == Op::SGS && solve.d.settings.exchangeBetweenSweeps; }
            void Submit(OperatorSchedule &schedule, LinearRegion region)
            {
                auto &d = solve.d;
                auto engine = d.compute.LockEngine();
                if (op == Op::Matrix)
                {
                    const typename LinearProfile::Scope timer(d.profile, LinearProfile::Action);
                    d.problem->SubmitApply(engine, d.compute, x, y, region);
                }
                else if (op == Op::Jacobi)
                    d.Jacobi(*rhs, x, y, zero, bool(solve.checks), region);
                else
                {
                    const typename LinearProfile::Scope timer(d.profile, LinearProfile::SGS);
                    schedule.Submit([this, region]
                                    {
                        auto &d=solve.d;
                        if(region!=LinearRegion::HaloDependent)
                        {
                            if(zero) iteration.emplace(d.problem->BeginSGSZero(*rhs,d.forward,y,Middle()));
                            else iteration.emplace(d.problem->BeginSGS(*rhs,x,d.forward,y,Middle()));
                        }
                        iteration->Lower(region); });
                }
            }
        };
        LinearRounds &plan;
        std::vector<std::unique_ptr<Solve>> solves;
        std::vector<std::unique_ptr<Action>> actions;
        template <class F>
        void Stage(F &&run)
        {
            if (plan.control)
                plan.control->LocalStage(std::forward<F>(run), "independent linear phase failed on a peer");
            else
                solves.front()->d.Stage(std::forward<F>(run));
        }

        // Every posted field is retained until the consuming stream has
        // imported completion. A singleton also supports legacy bindings
        // that own a communication worker.
        void Exchange(OperatorSchedule &schedule, bool middle)
        {
            std::vector<R::TransferBinding *> fields;
            for (auto &a : actions)
                if (middle ? a->Middle() : !a->zero)
                {
                    auto &d = a->solve.d;
                    for (auto &slot : d.Halo(middle ? d.forward : a->x).slots)
                        fields.push_back(&slot);
                }
            std::vector<R::TransferOperation> posted;
            if (plan.transfers)
            {
                // In an independent round an empty rank can still have active
                // peers. A single graph has the same operand on every member,
                // including an empty binding on a member without ghost rows.
                // Only its known-zero sweep can elide admission altogether.
                if (plan.control || !fields.empty())
                {
                    auto &rank = *plan.rank;
                    posted = R::TransferBatch::SubmitAfter(*plan.transfers, rank.Engine(), rank.Communication(), rank.Compute().Record(),
                                                           std::vector<const R::TransferBinding *>(fields.begin(), fields.end()));
                }
            }
            else
                for (auto *binding : fields)
                    posted.push_back(schedule.BeginAfterCompute(*binding));
            if (!middle)
                for (auto &a : actions)
                    if (a->zero || a->solve.d.execution.overlap)
                        a->Submit(schedule, a->zero ? LinearRegion::All : LinearRegion::Core);
            schedule.Await(posted);
        }
        // On checked routes even empty groups join admission. Unchecked
        // execution makes no transfer call when this rank has no producer.
        void Execute(bool middle)
        {
            if (actions.empty() && (!plan.control || (!plan.control->ChecksCollectivePreflight() &&
                                                      !plan.transfers->ChecksCollectivePreflight())))
                return;
            const auto &compute = plan.rank ? plan.rank->Compute() : solves.front()->d.compute;
            const auto &communication = plan.rank ? plan.rank->Communication() : solves.front()->d.communication;
            auto engine = compute.LockEngine();
            OperatorSchedule schedule(engine, compute, communication, false);
            Exchange(schedule, false);
            bool join = false;
            for (auto &a : actions)
            {
                if (!a->zero)
                    a->Submit(schedule, a->solve.d.execution.overlap ? LinearRegion::HaloDependent : LinearRegion::All);
                join |= a->op != Op::Jacobi;
            }
            if (middle)
            {
                Stage([&]
                      { schedule.Join(); });
                Exchange(schedule, true);
            }
            for (auto &a : actions)
                if (a->op == Op::SGS)
                    schedule.Submit([p = a.get()]
                                    {p->iteration->Upper();p->iteration->Finish(); });
            Stage([&]
                  {if(join) schedule.Join(); });
            actions.clear();
        }
        template <class... Args>
        void AddAction(Args &&...args)
        {
            actions.push_back(std::make_unique<Action>(std::forward<Args>(args)...));
        }
        // Aggregate exactly the ready prefixes. The padded entries and
        // absent slots stay zero. The marker tracks actual membership,
        // independent of the product and the number of owned rows.
        bool Products(bool includeGMRES)
        {
            if (!plan.control)
            {
                auto &a = *solves.front();
                if (a.product)
                    a.values = a.d.Products(*a.product, a.probes);
                return includeGMRES && bool(a.product);
            }
            std::vector<PackedSums::Contribution> parts;
            Stage([&]
                  {
                auto &engine=plan.rank->Engine();
                if(plan.rank->Device()==R::Device::Host()) engine.Synchronize();
                for(auto &p:solves)
                {
                    auto &a=*p;
                    if(!a.product) continue;
                    const typename LinearProfile::Scope timer(a.d.profile,LinearProfile::Products);
                    if(a.d.reductions)
                    {
                        for(index i=0;i<index(a.probes.size());++i)
                            a.d.reductions->SubmitProduct(engine,a.d.compute,Ops::Owned(*a.product),Ops::Owned(*a.probes[i]),i);
                        a.local=R::Array<real>::FromStorage(R::RowLayout::Dense(1,index(a.probes.size())),a.d.reductions->Results().Storage().Subspan(0,a.probes.size()*sizeof(real)));
                    }
                    else
                    {
                        auto values=Ops::LocalProducts(*a.product,a.probes,a.d.inverseComponentScales);
                        a.local=R::Array<real>(R::RowLayout::Dense(1,index(values.size())));
                        std::copy(values.begin(),values.end(),a.local.Write().BorrowData(0));
                    }
                    parts.push_back({a.slot,a.local,index(a.probes.size())});
                } });
            plan.products->Combine(*plan.rank, parts);
            for (auto &p : solves)
                if (p->product)
                {
                    const auto sums = plan.products->Read(p->slot);
                    p->values.assign(sums.data(), sums.data() + p->probes.size());
                }
            if (includeGMRES)
                for (size_t i = 0; i < plan.slots; ++i)
                    if (plan.products->Present(i))
                        return true;
            return false;
        }

        // Between two product requests GMRES needs at most one matrix
        // action and one fixed preconditioner. ILU defect corrections
        // and repeated SGS sweeps each expose their own halo round.
        void Precondition()
        {
            const auto &q = plan.settings;
            const bool sgs = q.preconditioner == "sgs";
            const bool middle = sgs && q.exchangeBetweenSweeps;
            const int depth = sgs ? q.sgsSweeps : q.preconditioner == "ilu" ? q.iluPreconditionerCorrections
                                                                            : 1;
            for (int k = 0; k < depth; ++k)
            {
                Stage([&]
                      {
                    for(auto &p:solves)
                    {
                        if(!p->Ready(Request::Precondition)) continue;
                        auto &d=p->d;
                        const auto &rhs=p->cursor->Input();
                        auto &y=p->cursor->Output();
                        if(q.preconditioner=="sgs")
                        {
                            AddAction(*p,Op::SGS,d.old, d.next, std::cref(rhs), k == 0);
                        }
                        else if(q.preconditioner=="ilu" && q.iluPreconditionerCorrections>1)
                        {
                            if(!k) d.ApplyILU(rhs,d.old);
                            else AddAction(*p,Op::Matrix,d.old,d.action);
                        }
                        else if(!k)
                        {
                            if(q.preconditioner=="jacobi") d.Jacobi(rhs,d.old,y,true,false,LinearRegion::All);
                            else d.ApplyLocalPreconditioner(rhs,y);
                        }
                    } });
                Execute(middle);
                Stage([&]
                      {
                    for(auto &p:solves)
                    {
                        if(!p->Ready(Request::Precondition)) continue;
                        auto &d=p->d;
                        if(sgs)
                            d.algebra.Copy(k+1==q.sgsSweeps ? p->cursor->Output() : d.old,d.next);
                        if(q.preconditioner=="ilu" && k>0)
                        {
                            d.algebra.LinearCombination(d.residual,1,p->cursor->Input(),-1,d.action);
                            d.ApplyILU(d.residual,d.action);
                            d.algebra.LinearCombination(d.next,1,d.old,1,d.action);
                            d.algebra.Copy(d.old,d.next);
                            if(k+1==q.iluPreconditionerCorrections) d.algebra.Copy(p->cursor->Output(),d.old);
                        }
                    } });
            }
            for (auto &p : solves)
                if (p->Ready(Request::Precondition))
                    p->cursor->Advance();
        }

        bool Observe(index round, bool krylov)
        {
            for (auto &p : solves)
            {
                p->product.Reset();
                if (p->Ready(Request::Apply))
                    AddAction(*p, Op::Matrix, p->cursor->OperatorInput(), p->cursor->Output());
                else if (p->NeedsDefect())
                    AddAction(*p, Op::Matrix, *p->current, p->d.action);
            }
            Execute(false);
            Stage([&]
                  {
                for(auto &p:solves)
                {
                    if(p->Ready(Request::Apply)) p->cursor->Advance();
                    if(p->NeedsDefect())
                    {
                        ++p->report.operatorApplications;
                        p->d.algebra.LinearCombination(p->d.residual,1,p->rhs,-1,p->d.action);
                    }
                } });
            if (krylov)
                Precondition();
            for (auto &p : solves)
            {
                if (p->Ready(Request::Products))
                {
                    p->product.Emplace(p->cursor->Input());
                    p->probes = p->cursor->Probes();
                }
                if (!p->cursor && !p->stopped && p->Due())
                    p->Norm(p->Zero() ? p->rhs : p->d.residual);
            }
            const bool next = (krylov || plan.Observe(round)) && Products(krylov);
            Stage([&]
                  {for(auto &p:solves) p->Observe(); });
            return next;
        }
        void Correct(bool middle)
        {
            Stage([&]
                  {
                for(auto &p:solves)
                {
                    auto &a=*p;
                    if(a.cursor || a.stopped || a.report.iterations>=a.d.settings.maxIterations) continue;
                    auto &d=a.d;
                    if(a.DefectCorrection())
                    {
                        const typename LinearProfile::Scope timing(d.profile,(d.localAMG||d.cpuAMG) ? LinearProfile::AMG : LinearProfile::Triangular);
                        if(a.Fixed() && a.Zero())
                            d.ApplyLocalPreconditioner(a.rhs,*a.current);
                        else
                        {
                            d.ApplyLocalPreconditioner(a.Zero() ? a.rhs : d.residual,d.action);
                            d.algebra.LinearCombination(d.next,1,*a.current,1,d.action);
                            d.algebra.Copy(*a.current,d.next);
                        }
                        ++a.report.preconditionerApplications;
                    }
                    else
                        AddAction(a,d.settings.method=="jacobi"?Op::Jacobi:Op::SGS,*a.current,*a.destination, std::cref(a.rhs), a.Zero());
                } });
            Execute(middle);
            Stage([&]
                  {
                for(auto &p:solves)
                {
                    auto &a=*p;
                    if(a.cursor || a.stopped || a.report.iterations>=a.d.settings.maxIterations) continue;
                    const typename LinearProfile::Scope timer(a.d.profile,LinearProfile::Algebra);
                    if(a.d.settings.method=="jacobi")
                    {
                        a.report.jacobiSweeps+=a.d.settings.jacobiLocalSweeps;
                        a.report.jacobiInputExchanges+=!a.Zero();
                        if(a.Fixed()) std::swap(a.current,a.destination);
                        else a.d.algebra.Copy(*a.current,*a.destination);
                    }
                    else if(!a.DefectCorrection()) a.d.algebra.Copy(*a.current,*a.destination);
                    ++a.report.iterations;
                } });
        }
        void Finish(bool residual)
        {
            Stage([&]
                  {
                for(auto &p:solves)
                {
                    p->product.Reset();
                    if(p->cursor) p->report=p->cursor->Report();
                    else p->FinishStationary();
                } });
            if (residual)
                Products(false);
            if (!plan.control)
            {
                auto &a = *solves.front();
                if (!a.cursor && a.Fixed() && !a.checks)
                    a.report.usable = a.d.Finite(*a.current);
            }
            Stage([&]
                  {
                for(auto &p:solves)
                {
                    auto &a=*p;
                    auto &r=a.report;
                    if(!a.cursor && !a.Fixed())
                    {
                        r.usable=r.stop!=Linear::LinearStop::NonFinite && std::isfinite(std::sqrt(a.values[0]));
                        if(!r.usable){r.converged=false;r.stop=Linear::LinearStop::NonFinite;}
                    }
                    else if(!a.cursor && a.Fixed())
                    {
                        if(!a.checks)
                        {
                            if(plan.control)
                            {
                                // Finite is an admission predicate. Every
                                // independent solve needs a usable result.
                                auto &engine=plan.rank->Engine();
                                if(a.d.reductions)
                                {
                                    a.d.reductions->SubmitFinite(engine,a.d.compute,Ops::Owned(*a.current));
                                    engine.Synchronize();
                                    r.usable=a.d.reductions->ReadResults(1,a.d.compute.Context())[0]==1;
                                }
                                else
                                {
                                    engine.Synchronize();
                                    r.usable=Ops::LocalFinite(*a.current);
                                }
                            }
                        }
                        r.stop=r.usable ? Linear::LinearStop::FixedCount : Linear::LinearStop::NonFinite;
                    }
                    a.d.Finish(r,a.checks);
                    if(plan.control)
                    {
                        if(a.checks) a.checks->Observe();
                        DNDS_check_throw_info(r.usable,"unusable independent linear correction");
                    }
                    a.total.reset();
                    a.d.profile.Record(a.d.mpi.rank);
                } });
        }

    public:
        explicit LinearBatch(LinearRounds &plan) : plan(plan) {}
        void Add(size_t slot, Data &data, const Field &rhs, OptionalRef<const Field> guess, const std::vector<real> &scales,
                 OptionalRef<IterationChecks> checks)
        {
            solves.push_back(std::make_unique<Solve>(slot, data, rhs, guess, scales, checks));
        }
        void Run()
        {
            const TimelineScope timeline("Cauchy/Linear/Solve");
            // Validate and acquire every operand before touching a solution
            // or starting a Krylov cursor. Entry rejection is retryable.
            Stage([&]
                  {for(auto &p:solves) p->Prepare(); });
            try
            {
                Stage([&]
                      {for(auto &p:solves) p->Begin(); });
                const auto &q = plan.settings;
                bool krylov = q.method == "gmres";
                const index steps = krylov ? 0 : q.maxIterations;
                const bool middle = q.method == "sgs" && q.exchangeBetweenSweeps;
                const bool residual = !krylov && q.stopping != "fixedCount";
                const bool stationaryMatrix = !krylov && q.method != "jacobi" && q.method != "sgs";
                // Only standalone callers can supply an initial guess.
                if (!plan.control && residual && solves.front()->guess)
                {
                    auto &a = *solves.front();
                    a.Norm(a.rhs);
                    Products(false);
                    a.SetTarget(std::sqrt(a.values[0]));
                }
                for (index round = 0; round < steps || (round == steps && residual) || krylov; ++round)
                {
                    // Fixed Jacobi/SGS start directly with a sweep. They
                    // require no convergence reduction or participation vote.
                    if (krylov || residual || stationaryMatrix)
                        krylov = Observe(round, krylov);
                    if (round < steps)
                        Correct(middle);
                    if (!plan.control && !krylov && solves.front()->stopped)
                        break;
                }
                Finish(residual);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("Cauchy linear operation failed");
                for (auto &p : solves)
                    p->d.failed = true;
                throw;
            }
        }
        const Linear::LinearIterationReport &Report(size_t local) const { return solves.at(local)->report; }
        static Linear::LinearIterationReport Single(Data &d, const Field &rhs, OptionalRef<const Field> guess,
                                                    const std::vector<real> &scales, OptionalRef<IterationChecks> checks = {},
                                                    LinearRounds rounds = {})
        {
            rounds.settings = d.settings;
            LinearBatch batch(rounds);
            batch.Add(0, d, rhs, guess, scales, checks);
            batch.Run();
            return batch.Report(0);
        }
    };
}
