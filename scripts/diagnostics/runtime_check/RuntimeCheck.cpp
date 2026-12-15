#include "RuntimeAST.hpp"
#include <clang/AST/ParentMapContext.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/Analysis/CFG.h>
#include <clang/Frontend/CompilerInstance.h>
#include <clang/Tooling/CommonOptionsParser.h>
#include <clang/Tooling/Tooling.h>
#include <clang/Analysis/Analyses/PostOrderCFGView.h>
#include <algorithm>
#include <iterator>
#include <map>
#include <set>

namespace RuntimeCheck
{
    namespace Tool = clang::tooling;
    namespace Cli = llvm::cl;
    static Cli::OptionCategory Category("DNDSR Runtime diagnostics");
    static Cli::opt<bool> Fail("fail-on-findings", Cli::desc("Exit with status 1 for Runtime findings"), Cli::cat(Category));
    static unsigned Findings = 0;

    struct Reporter
    {
        ASTContext &context;
        std::set<std::pair<unsigned, llvm::StringRef>> emitted;

        void Warn(SourceLocation loc, llvm::StringRef rule, llvm::StringRef message, SourceLocation cause = {})
        {
            auto &sm = context.getSourceManager();
            loc = sm.getExpansionLoc(loc);
            if (!sm.isWrittenInMainFile(loc) || !emitted.emplace(loc.getRawEncoding(), rule).second)
                return;
            auto &diagnostics = context.getDiagnostics();
            auto id = diagnostics.getCustomDiagID(DiagnosticsEngine::Warning, "%0 [dnds-%1]");
            diagnostics.Report(loc, id) << message << rule;
            if (cause.isValid() && sm.getExpansionLoc(cause) != loc)
                diagnostics.Report(cause, diagnostics.getCustomDiagID(DiagnosticsEngine::Note, "related Runtime operation here"));
            ++Findings;
        }
    };

    struct Borrow
    {
        Var owner = nullptr;
        SourceLocation temporary, expired;
        const Expr *publication = nullptr;
    };

    // A call denotes one submitted prefix element within an acyclic flow.
    // Record copies the prefix at the call site. WaitFor imports precisely
    // that set, whereas WaitHost also retires it on the host.
    using Prefix = std::set<const CallExpr *>;
    using Identity = const void *;   // declaration or rebinding expression, never a runtime address
    using LaneId = const CallExpr *; // stream creation, independent of which variable currently names it
    struct Job
    {
        Var engine = nullptr;
        LaneId lane = nullptr;
        std::map<Identity, bool> writes;
        std::map<Var, SourceLocation> borrows;
        std::map<Var, SourceLocation> leaseRefs;
    };

    struct State
    {
        std::map<Var, Borrow> views;
        // Direct local handles to one fresh immutable metadata publication.
        std::map<Var, const Expr *> publications;
        std::map<Var, Var> aliases;
        std::map<Var, SourceLocation> released, ended;
        std::map<Var, Identity> arrays;
        std::map<Var, LaneId> streams;
        std::set<LaneId> inlineLanes;
        std::map<LaneId, Prefix> prefixes;
        std::map<Var, Prefix> events;
        std::map<const CallExpr *, Job> pending;

        Var Local(const Expr *expr) const
        {
            auto v = Variable(expr);
            const auto it = aliases.find(v);
            return it == aliases.end() ? v : it->second;
        }

        Borrow Origin(const Expr *expr) const
        {
            bool projected = false;
            for (auto *e = Peel(expr); e; e = Peel(Backing(e)))
            {
                const auto kind = Classify(e->getType());
                projected |= kind == Kind::View;
                if (const auto v = Local(e))
                {
                    if (auto it = views.find(v); it != views.end())
                        return it->second;
                    if (auto it = publications.find(v); it != publications.end())
                        return {nullptr, {}, {}, it->second};
                    return {kind == Kind::Lease ? v : nullptr, {}, {}};
                }
                if (e->isPRValue())
                {
                    const auto *r = e->getType()->getAsCXXRecordDecl();
                    if (kind == Kind::Lease || FreshMetadata(e) ||
                        (projected && r && r->isInStdNamespace() && (Name(r) == "vector" || Name(r) == "array")))
                        return {nullptr, e->getExprLoc(), {}};
                }
            }
            return {};
        }

        void DropMetadata(Var v, SourceLocation loc)
        {
            auto it = publications.find(v);
            if (it == publications.end())
                return;
            const auto *id = it->second;
            publications.erase(it);
            if (llvm::any_of(publications, [id](const auto &p)
                             { return p.second == id; }))
                return;
            for (auto &[key, view] : views)
                if (view.publication == id)
                    view.expired = loc;
        }

        // An opaque helper, retained read lease, field or captured handle can
        // keep the allocation alive. Stop claiming knowledge of the last pin.
        void ForgetMetadata(Var v)
        {
            auto it = publications.find(v);
            if (it == publications.end())
                return;
            const auto *id = it->second;
            for (auto p = publications.begin(); p != publications.end();)
                p = p->second == id ? publications.erase(p) : std::next(p);
            for (auto p = views.begin(); p != views.end();)
                p = p->second.publication == id ? views.erase(p) : std::next(p);
        }

        // A move transfers the existing permission. A successful Wait, Fail,
        // CancelUnmodified, overwrite or destructor ends it. Complete only
        // installs a completion and does not release the lease.
        void EndLease(Reporter &report, Var owner, SourceLocation loc, Var movedTo = nullptr)
        {
            ended[owner] = loc;
            for (auto &[v, borrow] : views)
                if (borrow.owner == owner && !borrow.expired.isValid())
                {
                    borrow.owner = movedTo;
                    if (!movedTo)
                        borrow.expired = loc;
                }
            for (auto &[call, job] : pending)
            {
                // A reference to the lease itself still names the moved-from
                // object. Pointers to its values follow the transferred pin.
                if (auto it = job.leaseRefs.find(owner); it != job.leaseRefs.end())
                {
                    report.Warn(it->second, "eager-borrow", "captured lease becomes inactive before observed completion", loc);
                    job.leaseRefs.erase(it);
                }
                if (auto it = job.borrows.find(owner); it != job.borrows.end())
                {
                    if (movedTo)
                        job.borrows[movedTo] = it->second;
                    else
                        report.Warn(it->second, "eager-borrow", "captured view loses its lease before observed completion", loc);
                    job.borrows.erase(it);
                }
            }
        }

        Identity Storage(Var v) const
        {
            auto it = arrays.find(v);
            return it == arrays.end() ? v : it->second;
        }

        LaneId Lane(Var v) const
        {
            auto it = streams.find(v);
            return it == streams.end() ? nullptr : it->second;
        }

        const Prefix *Event(const Expr *expr) const
        {
            if (auto it = events.find(Local(expr)); it != events.end())
                return &it->second;
            if (const auto *call = dyn_cast_or_null<CXXMemberCallExpr>(Peel(expr)))
                if (Name(call->getMethodDecl()) == "Record" && Classify(call->getType()) == Kind::Event)
                    if (auto it = prefixes.find(Lane(Local(call->getImplicitObjectArgument()))); it != prefixes.end())
                        return &it->second;
            return nullptr;
        }

        void Bind(Reporter &report, Var v, const Expr *rhs, SourceLocation loc, bool declaration)
        {
            if (!rhs || !v || v->isImplicit() || !v->isLocalVarDeclOrParm())
                return;
            const auto source = Local(rhs);
            const auto type = v->getType();
            if (declaration && type->isReferenceType() && source)
            {
                aliases[v] = source;
                return;
            }
            if (!declaration && v == source)
                return;
            const auto *init = Peel(rhs);
            switch (Classify(type))
            {
            case Kind::Metadata:
            {
                if (!v->hasLocalStorage() || type->isReferenceType())
                    return;
                auto from = publications.find(source);
                DropMetadata(v, loc);
                if (from != publications.end())
                {
                    publications[v] = from->second;
                    const auto *arg = rhs->IgnoreParenImpCasts();
                    if (const auto *ctor = dyn_cast<CXXConstructExpr>(arg))
                        arg = ctor->getArg(0);
                    if (arg->isXValue() && !arg->getType().isConstQualified())
                        publications.erase(from);
                }
                else if (FreshMetadata(init))
                    publications[v] = init;
                return;
            }
            case Kind::Lease:
                if (!declaration)
                    EndLease(report, v, loc);
                ended.erase(v);
                if (source)
                    EndLease(report, source, loc, v);
                return;
            case Kind::MutableArray:
                released.erase(v);
                arrays[v] = source ? Storage(source) : static_cast<Identity>(init);
                return;
            case Kind::Stream:
            {
                auto lane = Lane(source);
                if (auto *call = dyn_cast<CXXMemberCallExpr>(init))
                {
                    auto name = Name(call->getMethodDecl());
                    auto *object = call->getImplicitObjectArgument();
                    if (Classify(object->getType()) == Kind::Engine &&
                        (name == "CreateCPUStream" || (name == "CreateStream" && call->getNumArgs() && NewLauncher(call->getArg(0)))))
                    {
                        lane = call;
                        prefixes.try_emplace(lane);
                        if (name == "CreateCPUStream" && InlineCPU(Local(object)))
                            inlineLanes.insert(lane);
                    }
                }
                streams[v] = lane;
                return;
            }
            case Kind::Event:
                if (auto *event = Event(rhs))
                    events[v] = *event;
                else
                    events.erase(v);
                return;
            default:
                break;
            }
            if (!BorrowType(type))
                return;
            // Binding a temporary container itself to a local reference
            // extends its lifetime. A pointer obtained from it does not.
            if (type->isReferenceType() && init->isPRValue() && Classify(type) != Kind::View)
                return;
            const auto borrow = Origin(rhs);
            if (borrow.temporary.isValid())
                report.Warn(loc, "temporary-borrow", "retained borrow outlives its temporary lease or backing storage", borrow.temporary);
            if (borrow.owner || borrow.publication || borrow.expired.isValid())
                views[v] = borrow;
            else
                views.erase(v);
        }
    };

    // Look for a direct publication of a callback operand. Generic lambdas
    // can have dependent member expressions, so start at the operand parameter
    // and accept only the known descriptor projection spellings.
    static bool FromCallback(const Expr *expr, const LambdaExpr *lambda)
    {
        const auto *op = lambda->getCallOperator();
        for (const Expr *e = Peel(expr); e;)
        {
            if (auto v = Variable(e))
                return op->getNumParams() > 1 &&
                       std::find(op->param_begin() + 1, op->param_end(), v) != op->param_end();
            if (auto *member = dyn_cast<CXXDependentScopeMemberExpr>(e); member && !member->isImplicitAccess() &&
                                                                         member->getMember().getAsString() == "data")
                e = Peel(member->getBase());
            else if (auto *sub = dyn_cast<ArraySubscriptExpr>(e))
                e = Peel(sub->getBase());
            else
                e = Peel(Backing(e));
        }
        return false;
    }

    static void CheckPublication(Reporter &report, const Stmt *stmt, const LambdaExpr *lambda)
    {
        if (!stmt || isa<LambdaExpr>(stmt))
            return;
        if (auto [lhs, rhs] = Assignment(stmt); lhs && BorrowType(lhs->getType()) && FromCallback(rhs, lambda))
        {
            const auto dest = Variable(lhs);
            if (dest && (dest->hasGlobalStorage() || llvm::any_of(lambda->captures(), [dest](const LambdaCapture &c)
                                                                  { return c.capturesVariable() && c.getCapturedVar() == dest && c.getCaptureKind() == LCK_ByRef; })))
                report.Warn(stmt->getBeginLoc(), "eager-escape", "callback operand escapes its reserved access", lambda->getBeginLoc());
        }
        for (const auto *child : stmt->children())
            CheckPublication(report, child, lambda);
    }

    struct Analysis
    {
        Reporter &report;
        State state;
        bool returnsBorrow;

        // Inspect only direct uses of a tracked handle. Keep ordinary queries
        // and local handle transfers. Losing a proof is safer than assuming
        // the recipient of an unrecognized call cannot keep a copy.
        bool KnownMetadataUse(const DeclRefExpr *ref) const
        {
            const Expr *expr = ref;
            for (;;)
            {
                auto parents = report.context.getParents(*expr);
                if (parents.size() != 1)
                    return false;
                if (auto *decl = parents[0].get<VarDecl>())
                    return decl->hasLocalStorage() && !decl->isInitCapture() && Classify(decl->getType()) == Kind::Metadata;
                auto *parent = parents[0].get<Expr>();
                if (!parent)
                    return false;
                if (auto *member = dyn_cast<MemberExpr>(parent))
                    return Name(member->getMemberDecl()) != "Read" && Name(member->getMemberDecl()) != "VisitAllocations";
                if (auto *op = dyn_cast<CXXOperatorCallExpr>(parent))
                {
                    if (op->getOperator() == OO_Subscript || op->getOperator() == OO_EqualEqual)
                        return true;
                    auto dest = op->getOperator() == OO_Equal ? state.Local(op->getArg(0)) : nullptr;
                    return dest && dest->hasLocalStorage() && !dest->getType()->isReferenceType() &&
                           Classify(dest->getType()) == Kind::Metadata;
                }
                if (Peel(parent) != ref)
                    return false;
                expr = parent;
            }
        }

        void CheckHandle(Var v, SourceLocation loc)
        {
            if (auto it = state.released.find(v); it != state.released.end())
                report.Warn(loc, "released-array", "Array used after ReleaseOn consumed this handle", it->second);
        }

        void Drain(Var engine)
        {
            for (auto it = state.pending.begin(); it != state.pending.end();)
                if (it->second.engine == engine)
                    it = state.pending.erase(it);
                else
                    ++it;
        }

        void Operand(Job &job, const Expr *expr)
        {
            auto *operand = dyn_cast<CallExpr>(Peel(expr));
            if (!operand || !operand->getNumArgs())
                return;
            const auto name = RuntimeCall(operand);
            if (name == "WithOrderedHandoff")
                return Operand(job, operand->getArg(0));
            if (name != "Read" && name != "ReadAs" && name != "Write" && name != "WriteAs" &&
                name != "ReadWrite" && name != "ReadWriteAs")
                return;
            if (auto v = state.Local(operand->getArg(0)); v && Classify(v->getType()) == Kind::MutableArray)
            {
                CheckHandle(v, expr->getExprLoc());
                job.writes[state.Storage(v)] |= name != "Read" && name != "ReadAs";
            }
        }

        void Submit(const CallExpr *call, Var engine, unsigned first, bool arrays)
        {
            Job job;
            job.engine = engine;
            job.lane = state.Lane(state.Local(call->getArg(first)));
            const auto *lambda = Callback(call->getArg(first + 1));
            if (lambda)
            {
                std::set<Var> retained;
                auto init = lambda->capture_init_begin();
                for (const auto &capture : lambda->captures())
                {
                    const Expr *value = *init++;
                    if (!value || !capture.capturesVariable())
                        continue;
                    // Copy-capturing a reference to a scalar copies the value.
                    // A reference capture still depends on the original lease.
                    const bool copy = capture.getCaptureKind() == LCK_ByCopy;
                    const auto type = copy ? value->getType() : capture.getCapturedVar()->getType();
                    if (Classify(type) == Kind::Lease)
                    {
                        if (auto owner = state.Local(value))
                        {
                            if (copy)
                                retained.insert(owner);
                            else
                                job.leaseRefs[owner] = capture.getLocation();
                        }
                        continue;
                    }
                    if (!BorrowType(type))
                        continue;
                    auto borrow = state.Origin(value);
                    if (borrow.temporary.isValid() && !state.inlineLanes.count(job.lane))
                        report.Warn(capture.getLocation(), "eager-borrow", "queued capture borrows temporary storage", borrow.temporary);
                    if (borrow.owner)
                        job.borrows[borrow.owner] = capture.getLocation();
                }
                // A move-only kernel may own the lease that pins another capture.
                for (auto owner : retained)
                    job.borrows.erase(owner);
                if (arrays)
                    CheckPublication(report, lambda->getBody(), lambda);
            }
            if (arrays)
                for (unsigned i = first + 2; i < call->getNumArgs(); ++i)
                    Operand(job, call->getArg(i));

            if (job.lane)
            {
                auto &seen = state.prefixes[job.lane];
                for (const auto &[prior, earlier] : state.pending)
                    if (earlier.lane && earlier.lane != job.lane && !seen.count(prior))
                        for (const auto &[array, writes] : job.writes)
                            if (auto it = earlier.writes.find(array); it != earlier.writes.end() && (it->second || writes))
                                report.Warn(call->getExprLoc(), "eager-order", "conflicting Array operands on distinct lanes without an observed dependency", prior->getExprLoc());
                seen.insert(call);
            }
            if (!state.inlineLanes.count(job.lane) && (!job.borrows.empty() || !job.leaseRefs.empty() || !job.writes.empty()))
                state.pending.emplace(call, std::move(job));
        }

        void Call(const CallExpr *call)
        {
            const auto name = RuntimeCall(call);
            if (name == "SubmitArrays" || name == "SubmitArrayBatch")
                return Submit(call, state.Local(call->getArg(0)), 1, true);
            const auto *member = dyn_cast<CXXMemberCallExpr>(call);
            if (!member || !member->getMethodDecl())
                return;
            const auto method = Name(member->getMethodDecl());
            const auto *object = member->getImplicitObjectArgument();
            auto owner = state.Local(object);
            const auto loc = call->getExprLoc();
            switch (Classify(object->getType()))
            {
            case Kind::Lease:
                if (owner && (method == "Wait" || method == "Fail" || method == "CancelUnmodified"))
                    state.EndLease(report, owner, loc);
                else if (auto it = state.ended.find(owner); it != state.ended.end() &&
                                                            (method == "View" || method == "DynamicView" || method == "BorrowRow" || method == "At" ||
                                                             method == "BorrowData" || method == "BorrowElement"))
                    report.Warn(loc, "expired-lease", "new borrow requested from an inactive lease", it->second);
                break;
            case Kind::MutableArray:
                if (owner && method == "ReleaseOn")
                    state.released[owner] = loc;
                else if (owner && method == "Reset")
                {
                    state.released.erase(owner);
                    state.arrays[owner] = call;
                }
                else if (method != "SharedStorage" && method != "IsValid" && method != "CanReleaseOrdered" && method != "ReleaseBuffers")
                    CheckHandle(owner, loc);
                break;
            case Kind::Engine:
                if (method == "Submit" || method == "SubmitOperation" || method == "SubmitCleanup")
                    Submit(call, owner, 0, false);
                else if (method == "ReleaseOn")
                {
                    if (auto v = state.Local(call->getArg(0)); v && Classify(v->getType()) == Kind::MutableArray)
                        state.released[v] = loc;
                }
                else if (owner && (method == "Synchronize" || method == "Close"))
                    Drain(owner);
                break;
            case Kind::Stream:
                if (auto lane = state.Lane(owner); lane && method == "WaitFor")
                {
                    // Even a zero-worker lane can suspend on a foreign event.
                    state.inlineLanes.erase(lane);
                    if (auto prefix = state.Event(call->getArg(0)))
                        state.prefixes[lane].insert(prefix->begin(), prefix->end());
                    else // An imported event could order these accesses.
                        for (auto &[prior, job] : state.pending)
                            state.prefixes[lane].insert(prior);
                }
                break;
            case Kind::Event:
                if (method == "WaitHost")
                {
                    if (auto prefix = state.Event(object))
                        for (auto submission : *prefix)
                            state.pending.erase(submission);
                    else
                        state.pending.clear();
                }
                break;
            default:
                break;
            }
        }

        void Step(const Stmt *stmt)
        {
            if (auto *decl = dyn_cast<DeclStmt>(stmt); decl && decl->isSingleDecl())
            {
                if (const auto *v = dyn_cast<VarDecl>(decl->getSingleDecl()))
                    state.Bind(report, v, v->getInit(), v->getLocation(), true);
            }
            else if (auto *ret = dyn_cast<ReturnStmt>(stmt); ret && returnsBorrow && ret->getRetValue())
            {
                const auto borrow = state.Origin(ret->getRetValue());
                const auto owner = borrow.owner;
                if (borrow.publication && !borrow.expired.isValid())
                    report.Warn(ret->getReturnLoc(), "metadata-lifetime", "returned view outlives the local metadata publication",
                                borrow.publication->getExprLoc());
                if (borrow.temporary.isValid() ||
                    (owner && owner->hasLocalStorage() && !owner->getType()->isReferenceType()))
                    report.Warn(ret->getReturnLoc(), "return-borrow", "returned borrow outlives its local lease or backing storage",
                                owner ? owner->getLocation() : borrow.temporary);
            }
            else if (auto [lhs, rhs] = Assignment(stmt); lhs && (BorrowType(lhs->getType()) || Classify(lhs->getType()) != Kind::Other))
                state.Bind(report, state.Local(lhs), rhs, lhs->getExprLoc(), false);
            else if (auto *call = dyn_cast<CallExpr>(stmt))
                Call(call);
            else if (auto *ref = dyn_cast<DeclRefExpr>(stmt))
            {
                auto local = state.Local(ref);
                if (state.publications.count(local) && !KnownMetadataUse(ref))
                    state.ForgetMetadata(local);
                auto it = state.views.find(local);
                if (it == state.views.end() || !it->second.expired.isValid())
                    return;
                // Overwriting a stale descriptor does not consume its old value.
                if (BorrowType(ref->getType()))
                    for (auto &parent : report.context.getParents(*ref))
                        if (auto *p = parent.get<Stmt>(); p && Assignment(p).first == ref)
                            return;
                if (it->second.publication)
                    report.Warn(ref->getExprLoc(), "metadata-lifetime", "borrow used after loss of the last local metadata owner", it->second.expired);
                else
                    report.Warn(ref->getExprLoc(), "expired-borrow", "borrow used after its access ended", it->second.expired);
            }
        }

        void Run(FunctionDecl *fn)
        {
            CFG::BuildOptions opts;
            opts.AddImplicitDtors = true;
            opts.setAlwaysAdd(Stmt::DeclRefExprClass);
            auto cfg = CFG::buildCFG(fn, fn->getBody(), &report.context, opts);
            if (!cfg)
                return;
            // Carry proofs only along unambiguous CFG edges. At joins and
            // loop heads discard facts instead of inventing one possible order.
            std::map<const CFGBlock *, State> exits;
            for (auto *block : PostOrderCFGView(cfg.get()))
            {
                state = {};
                if (block->pred_size() == 1)
                    if (auto it = exits.find(*block->pred_begin()); it != exits.end())
                        state = it->second;
                for (const auto &element : *block)
                {
                    if (auto s = element.getAs<CFGStmt>())
                        Step(s->getStmt());
                    else if (auto dtor = element.getAs<CFGAutomaticObjDtor>())
                    {
                        auto v = dtor->getVarDecl();
                        const auto kind = Classify(v->getType());
                        if (kind == Kind::Metadata)
                        {
                            auto *trigger = dtor->getTriggerStmt();
                            state.DropMetadata(v, trigger ? trigger->getEndLoc() : v->getLocation());
                        }
                        else if (kind == Kind::Lease)
                        {
                            auto *trigger = dtor->getTriggerStmt();
                            state.EndLease(report, v, trigger ? trigger->getEndLoc() : v->getLocation());
                        }
                        // A directly constructed owning engine drains on destruction.
                        // LockEngine() returns a non-owning facade and does not.
                        else if (kind == Kind::Engine && isa_and_nonnull<CXXConstructExpr>(Peel(v->getInit())))
                            Drain(v);
                    }
                }
                exits.emplace(block, std::move(state));
            }
        }
    };

    class Consumer : public ASTConsumer, public RecursiveASTVisitor<Consumer>
    {
        Reporter _report;

    public:
        explicit Consumer(ASTContext &ctx) : _report{ctx, {}} {}
        bool TraverseDecl(Decl *decl)
        {
            if (!decl)
                return true;
            auto &sm = _report.context.getSourceManager();
            if (!isa<TranslationUnitDecl>(decl) && !sm.isWrittenInMainFile(sm.getExpansionLoc(decl->getLocation())))
                return true;
            return RecursiveASTVisitor<Consumer>::TraverseDecl(decl);
        }
        bool VisitFunctionDecl(FunctionDecl *fn)
        {
            if (!fn->isImplicit() && fn->doesThisDeclarationHaveABody() && !fn->isDependentContext())
                Analysis{_report, {}, BorrowType(fn->getReturnType())}.Run(fn);
            return true;
        }
        void HandleTranslationUnit(ASTContext &ctx) override
        {
            if (!ctx.getDiagnostics().hasErrorOccurred())
                TraverseDecl(ctx.getTranslationUnitDecl());
        }
    };

    class Action final : public ASTFrontendAction
    {
        std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &compiler, llvm::StringRef) override
        {
            return std::make_unique<Consumer>(compiler.getASTContext());
        }
    };
}

int main(int argc, const char **argv)
{
    using namespace RuntimeCheck;
    auto options = Tool::CommonOptionsParser::create(argc, argv, Category);
    if (!options)
    {
        llvm::errs() << llvm::toString(options.takeError());
        return 2;
    }
    Tool::ClangTool tool(options->getCompilations(), options->getSourcePathList());
    const int result = tool.run(Tool::newFrontendActionFactory<Action>().get());
    if (result)
        return 2;
    return Fail && Findings ? 1 : 0;
}
