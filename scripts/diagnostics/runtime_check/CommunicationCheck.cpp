// Offline, conservative call/effect inventory. This is not a proof of locality.
#include <clang/AST/ASTConsumer.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/Analysis/Analyses/ExprMutationAnalyzer.h>
#include <clang/Frontend/FrontendActions.h>
#include <clang/Index/USRGeneration.h>
#include <clang/Tooling/CommonOptionsParser.h>
#include <clang/Tooling/Tooling.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/SaveAndRestore.h>
#include <llvm/Support/VirtualFileSystem.h>
#include <algorithm>
#include <future>
#include <iterator>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace clang;
using namespace clang::tooling;
static llvm::cl::OptionCategory category("communication inventory");
static llvm::cl::opt<unsigned> jobs("jobs", llvm::cl::desc("Parse source groups concurrently before a single cross-unit analysis"), llvm::cl::init(1), llvm::cl::cat(category));
static llvm::cl::opt<bool> fail("fail-on-findings", llvm::cl::desc("Return 1 for reachable effects or unknown calls"), llvm::cl::cat(category));
static llvm::cl::opt<bool> annotatedOnly("annotated-only", llvm::cl::desc("Seed only explicitly annotated local operators"), llvm::cl::cat(category));
static llvm::cl::list<std::string> inspectHeaders("inspect-system-header", llvm::cl::desc("Also traverse definitions in this system header basename (repeatable)"), llvm::cl::ZeroOrMore, llvm::cl::cat(category));
static llvm::cl::list<std::string> additionalRoots("additional-root", llvm::cl::desc("Also seed functions or lexical lambda names containing this string"), llvm::cl::ZeroOrMore, llvm::cl::cat(category));
static llvm::cl::opt<std::string> filter("root-filter", llvm::cl::desc("Only seed functions whose qualified name contains this string"), llvm::cl::init(""), llvm::cl::cat(category));
static llvm::cl::list<std::string> rootFiles("root-file", llvm::cl::desc("Only seed definitions in this exact source path (repeatable)"), llvm::cl::ZeroOrMore, llvm::cl::cat(category));
static llvm::cl::list<std::string> loopOwners("loop-owner", llvm::cl::desc("Review loops in matching coordinator functions for paths to blocking calls"), llvm::cl::ZeroOrMore, llvm::cl::cat(category));
static llvm::cl::list<std::string> forbiddenLoops("forbid-loop-waits", llvm::cl::desc("Reject waits in loops of this exact qualified function and its lexical lambdas (repeatable)"), llvm::cl::ZeroOrMore, llvm::cl::cat(category));
static llvm::cl::opt<bool> phaseCalls("phase-calls", llvm::cl::desc("Include direct call sites in each selected phase, including nonblocking starts"), llvm::cl::cat(category));
static llvm::cl::list<std::string> phaseOwners("phase-owner", llvm::cl::desc("Review direct calls in a coordinator by qualified name or name suffix (repeatable)"), llvm::cl::ZeroOrMore, llvm::cl::cat(category));
enum class Observation
{
    None,
    Wait,
    Poll,
    Fence
};
struct Edge
{
    std::string target, site, detail;
    Observation observation = Observation::None;
    bool operator<(const Edge &other) const
    {
        return std::tie(site, target, detail, observation) < std::tie(other.site, other.target, other.detail, other.observation);
    }
};
struct Node
{
    std::string name, location;
    bool root = false;
    std::vector<Edge> calls, effects, unknown;
};
using Graph = std::map<std::string, Node>;
// Collect individual loop call sites separately from local roots. A scheduler
// can legally wait between dependency levels or after all ready submissions.
// A candidate here always needs a review of the iteration axis and ordering.
using Loops = std::map<std::pair<std::string, std::string>, std::vector<Edge>>;
struct Inventory
{
    Graph graph;
    Loops loops;
    int status = 0;
};
static std::string identity(const FunctionDecl *f)
{
    std::string prefix;
    if (const auto *method = dyn_cast<CXXMethodDecl>(f); method && method->getParent()->isLambda())
    {
        // Clang may assign the same USR to two call operators of the
        // same signature in one function. Keep each lexical producer.
        const auto &sm = f->getASTContext().getSourceManager();
        const auto loc = method->getParent()->getLocation();
        prefix = sm.getExpansionLoc(loc).printToString(sm) + "/" +
                 sm.getSpellingLoc(loc).printToString(sm) + "/";
    }
    llvm::SmallString<256> s;
    if (!index::generateUSRForDecl(f->getCanonicalDecl(), s))
        return prefix + s.str().str();
    return prefix + f->getQualifiedNameAsString() + "@" + std::to_string(f->getLocation().getRawEncoding());
}
static std::string location(SourceLocation loc, const SourceManager &sm)
{
    auto p = sm.getPresumedLoc(sm.getExpansionLoc(loc));
    if (!p.isValid())
        return "<unknown>";
    return std::string(p.getFilename()) + ":" + std::to_string(p.getLine()) + ":" + std::to_string(p.getColumn());
}
// MPI_Test and friends can make progress without waiting. A common exception
// is a loop controlled by the same flag passed to the poll, e.g. WaitallLazy.
// Follow only the direct !flag and &flag spelling in the same function.
static const Expr *retryCondition(const Expr *condition)
{
    const auto *op = condition ? dyn_cast<UnaryOperator>(condition->IgnoreParenImpCasts()) : nullptr;
    return op && op->getOpcode() == UO_LNot ? op->getSubExpr()->IgnoreParenImpCasts() : nullptr;
}

static bool pollsFlag(const Expr *retry, const CallExpr &call, unsigned flag)
{
    const auto *test = dyn_cast_or_null<DeclRefExpr>(retry);
    if (!test || call.getNumArgs() <= flag)
        return false;
    const auto *address = dyn_cast<UnaryOperator>(call.getArg(flag)->IgnoreParenImpCasts());
    if (!address || address->getOpcode() != UO_AddrOf)
        return false;
    const auto *value = dyn_cast<DeclRefExpr>(address->getSubExpr()->IgnoreParenImpCasts());
    return value && value->getDecl() == test->getDecl();
}

// A stream event can also describe purely local work. Follow direct results
// and a single unchanged local initialized from a distributed producer.
static bool distributedEvent(const CallExpr &call, const FunctionDecl &owner)
{
    const auto *method = dyn_cast<CXXMemberCallExpr>(&call);
    const auto *object = method ? method->getImplicitObjectArgument() : nullptr;
    if (!object)
        return false;
    const auto *origin = object->IgnoreUnlessSpelledInSource();
    const VarDecl *variable = nullptr;
    if (const auto *ref = dyn_cast<DeclRefExpr>(origin))
    {
        variable = dyn_cast<VarDecl>(ref->getDecl());
        if (!variable || !variable->hasLocalStorage() || !variable->getInit() ||
            variable->getDeclContext() != &owner || variable->getType()->isReferenceType())
            return false;
        origin = variable->getInit()->IgnoreUnlessSpelledInSource();
    }
    const auto *source = dyn_cast<CallExpr>(origin);
    if (!source || !source->getDirectCallee())
        return false;
    const auto producer = source->getDirectCallee()->getQualifiedNameAsString();
    for (auto suffix : {"::GlobalReductionBinding::Submit", "::TransferOperation::CompletionEvent", "::MPIProgress::Import"})
        if (llvm::StringRef(producer).ends_with(suffix))
            return !variable || variable->getType().isConstQualified() ||
                   !ExprMutationAnalyzer(*owner.getBody(), owner.getASTContext()).isMutated(variable);
    return false;
}

static Observation observation(llvm::StringRef name, const CallExpr &call, const FunctionDecl &owner, const Expr *retry)
{
    // Nonblocking starts alone are legal. A reachable preflight can still wait.
    for (auto direct : {"MPI_Allreduce", "MPI_Allgather", "MPI_Allgatherv", "MPI_Alltoall", "MPI_Alltoallv",
                        "MPI_Alltoallw", "MPI_Reduce", "MPI_Reduce_scatter", "MPI_Bcast", "MPI_Gather",
                        "MPI_Gatherv", "MPI_Scatter", "MPI_Scatterv", "MPI_Barrier", "MPI_Scan", "MPI_Exscan",
                        "MPI_Send", "MPI_Ssend", "MPI_Recv", "MPI_Sendrecv", "MPI_Wait", "MPI_Waitall",
                        "MPI_Waitany", "MPI_Waitsome", "MPI_Comm_dup", "MPI_Comm_split", "MPI_Comm_create",
                        "MPI_Comm_create_group", "MPI_Comm_split_type", "MPI_Probe", "MPI_Mprobe"})
        if (name == direct)
            return Observation::Wait;
    for (auto suffix : {"::TransferOperation::Wait", "::TransferOperation::WaitDestinationReady",
                        "::TransferProviderOperation::Wait", "::TransferProviderOperation::WaitDestinationReady",
                        "::TransferBatch::Wait", "::GlobalReductionOperation::Wait",
                        "::MPIProgress::Drain", "::MPIProgress::ProgressForConsumer",
                        "::MPI::AllreduceValue", "::MPI::AllreduceInPlace", "::MPI::WaitallLazy",
                        "::MPI::WaitallAuto", "::MPI::BarrierLazy"})
        if (name.ends_with(suffix))
            return Observation::Wait;
    if (name == "MPI_Test" || name == "MPI_Request_get_status" || name == "MPI_Testall" ||
        name == "MPI_Testany" || name == "MPI_Iprobe" || name == "MPI_Improbe")
    {
        const unsigned flag = name == "MPI_Test" || name == "MPI_Request_get_status" ? 1 : name == "MPI_Testall" ? 2
                                                                                                                 : 3;
        return pollsFlag(retry, call, flag) ? Observation::Wait : Observation::Poll;
    }
    if (name.ends_with("::TransferOperation::Test") || name.ends_with("::TransferProviderOperation::Test"))
        return retry == &call ? Observation::Wait : Observation::Poll;
    if (name == "MPI_Testsome" || name.ends_with("::MPIProgress::Poll") || name.ends_with("::ExecutionProgress::Poll"))
        return Observation::Poll;
    if (name.ends_with("::StreamEvent::Ready"))
        return retry == &call && distributedEvent(call, owner) ? Observation::Wait : Observation::Poll;
    if (name.ends_with("::StreamEvent::WaitHost"))
        return distributedEvent(call, owner) ? Observation::Wait : Observation::Fence;
    return Observation::None;
}

static std::string effect(llvm::StringRef name)
{
    auto n = name.lower();
    // These MPI queries do not wait for or communicate with another rank.
    for (auto local : {"mpi_comm_rank", "mpi_comm_size", "mpi_comm_compare", "mpi_query_thread", "mpi_is_thread_main", "mpi_initialized", "mpi_finalized", "mpi_wtime", "mpi_wtick"})
        if (n == local)
            return "";
    if (n.find("mpi_") != std::string::npos || n.find("nccl") != std::string::npos)
        return "MPI/NCCL";
    // A shortest path to the shared MPI_Abort implementation can hide
    // other local callers. Record the boundary at each use, including in
    // catch handlers and when the implementation was not parsed.
    if (name == "DNDS::MPI::AbortIfSolverFailure" || name == "DNDS::MPI::AbortCaught" || name == "DNDS::MPI::Abort")
        return "distributed failure";
    if (n.find("mpi::") != std::string::npos)
        for (auto operation : {"::allgather", "::allreduce", "::alltoall", "::barrier", "::bcast", "::broadcast", "::gather", "::scatter", "::send", "::isend", "::recv", "::irecv", "::wait"})
            if (n.find(operation) != std::string::npos)
                return "MPI wrapper";
    if ((n.find("executionstream::") != std::string::npos || n.find("eagerengine::") != std::string::npos) &&
        (n.find("registerprogress") != std::string::npos || n.find("lockengine") != std::string::npos || n.find("progress") != std::string::npos))
        return "runtime progress/capability";
    if ((n.find("transferbinding::") != std::string::npos || n.find("transferoperation::") != std::string::npos ||
         n.find("transferbatch::") != std::string::npos || n.find("transfergroup::") != std::string::npos ||
         n.find("globalreductionoperation::") != std::string::npos || n.find("globalreductionbinding::") != std::string::npos) &&
        (n.find("submit") != std::string::npos || n.find("wait") != std::string::npos || n.find("progress") != std::string::npos || n.find("enqueue") != std::string::npos || n.find("begin") != std::string::npos))
        return "distributed submission/progress/wait";
    if (n.find("eagerengine::") != std::string::npos &&
        (n.find("synchronize") != std::string::npos || n.find("close") != std::string::npos || n.find("drain") != std::string::npos))
        return "engine-wide drain";
    for (auto s : {"localstage", "preflight", "reductions", "submitafter", "enqueuewait", "waitremote", "communicator", "bindtransfer", "distributedtransfer", "providerprogress", "allreduce", "iallreduce"})
        if (n.find(s) != std::string::npos)
            return "distributed capability/effect";
    return "";
}
// Preserve typedef spelling as well as canonical structure: some MPI libraries
// represent MPI_Comm as int, which cannot safely classify every int as a handle.
static std::string capability(QualType type, ASTContext &ctx)
{
    auto spelled = type.getAsString();
    auto canonical = type.getCanonicalType().getAsString();
    std::string names = spelled + " " + canonical;
    QualType q = type.getNonReferenceType();
    for (unsigned i = 0; i < 32; ++i)
    {
        names += " " + q.getAsString();
        QualType next = q.getSingleStepDesugaredType(ctx);
        if (next == q)
            break;
        q = next;
    }
    auto n = llvm::StringRef(names).lower();
    for (auto s : {"mpi_comm", "mpi_request", "ncclcomm", "ompi_communicator", "ompi_request", "transferoperation", "transferbinding", "transferbatch", "transfergroup", "globalreductionbinding", "globalreductionoperation", "transferprovider", "communicationcontext", "distributedfuture", "transferfuture", "eagerengine", "executionstream", "executionprogress", "mpiprogress"})
        if (n.find(s) != std::string::npos)
            return "distributed capability: " + spelled + " (canonical: " + canonical + ")";
    if (n.find("std::function<") != std::string::npos)
        return "callback type: " + spelled;
    return "";
}
// A lambda passed to LocalStage often contains the domain loop itself.
// Match that loop without depending on the callback's source coordinates.
static bool ownsLoop(llvm::StringRef owner, llvm::StringRef name)
{
    return owner.consume_front(name) && (owner.empty() || owner.starts_with("::lambda@"));
}
class Visitor : public RecursiveASTVisitor<Visitor>
{
    Graph &graph;
    Loops &loops;
    ASTContext &ctx;
    const FunctionDecl *current = nullptr;
    const Expr *retry = nullptr;

public:
    Visitor(ASTContext &c, Inventory &out) : graph(out.graph), loops(out.loops), ctx(c) {}
    bool shouldVisitTemplateInstantiations() const { return true; }
    template <class F>
    bool withFunction(FunctionDecl *f, F traverse)
    {
        if (!f || !f->doesThisDeclarationHaveABody())
            return true;
        // Opt in to extra definitions, never to an allowlist of call names.
        // Declarations without bodies remain opaque and their effects still fail.
        const auto &sm = ctx.getSourceManager();
        if (sm.isInSystemHeader(f->getLocation()))
        {
            if (inspectHeaders.empty())
                return true;
            const auto header = llvm::sys::path::filename(sm.getFilename(sm.getExpansionLoc(f->getLocation())));
            if (header.empty() || std::find(inspectHeaders.begin(), inspectHeaders.end(), header) == inspectHeaders.end())
                return true;
        }
        auto prev = current;
        current = f;
        llvm::SaveAndRestore<const Expr *> scope(retry, nullptr);
        auto &node = graph[identity(f)];
        if (node.name.empty())
            node.name = f->getQualifiedNameAsString();
        node.location = location(f->getLocation(), ctx.getSourceManager());
        bool annotated = false;
        for (auto *a : f->specific_attrs<AnnotateAttr>())
            if (a->getAnnotation() == "dnds_local_operator")
                annotated = true;
        std::string file = node.location;
        const bool domainMethod = node.name.rfind("DNDS::Cauchy::Domain::", 0) == 0;
        bool defaultRoot = domainMethod || (file.find("/Cauchy/") != std::string::npos &&
                                            (file.find("Operators") != std::string::npos || file.find("Discretization/") != std::string::npos));
        const bool requested = std::any_of(additionalRoots.begin(), additionalRoots.end(), [&](const auto &pattern)
                                           { return !pattern.empty() && node.name.find(pattern) != std::string::npos; });
        // Restrict seeds before finding shortest paths. Filtering the printed
        // witnesses afterwards loses a shared callee to a nearer unrelated root.
        const bool selected = rootFiles.empty() || std::any_of(rootFiles.begin(), rootFiles.end(), [&](const auto &path)
                                                               { return file.compare(0, path.size(), path) == 0 && file.size() > path.size() && file[path.size()] == ':'; });
        const bool root = selected && (annotated || requested || (!annotatedOnly && defaultRoot)) &&
                          (filter.empty() || node.name.find(filter) != std::string::npos);
        node.root |= root;
        if (root)
        {
            auto inspect = [&](QualType t, SourceLocation loc, llvm::StringRef role)
            {
                auto add = [&](QualType q, SourceLocation where, const std::string &what)
                {
                    auto kind = capability(q, ctx);
                    if (!kind.empty())
                        node.effects.push_back({"", location(where, ctx.getSourceManager()), what + ": " + kind});
                };
                add(t, loc, role.str());
                QualType object = t.getNonReferenceType();
                if (object->isPointerType())
                    object = object->getPointeeType();
                auto *rec = object->getAsCXXRecordDecl();
                // LocalCompute is the restricted facade. Its engine and lane
                // are private. Continue to trace every actual call on it,
                // including any helper that leaks or drives a provider.
                if (rec && rec->getQualifiedNameAsString() == "DNDS::Runtime::LocalCompute")
                    return;
                if (rec)
                    rec = rec->getDefinition();
                if (rec)
                    for (auto *field : rec->fields())
                        add(field->getType(), field->getLocation(), role.str() + " member " + field->getNameAsString());
            };
            inspect(f->getReturnType(), f->getLocation(), "result");
            for (auto *p : f->parameters())
                inspect(p->getType(), p->getLocation(), "parameter");
            if (auto *m = dyn_cast<CXXMethodDecl>(f))
            {
                auto *rec = m->getParent()->getDefinition();
                if (rec)
                    for (auto *field : rec->fields())
                    {
                        auto kind = capability(field->getType(), ctx);
                        if (!kind.empty())
                            node.effects.push_back({"", location(field->getLocation(), ctx.getSourceManager()), "operator member " + field->getNameAsString() + ": " + kind});
                    }
            }
        }
        bool result = traverse();
        current = prev;
        return result;
    }
    bool TraverseFunctionDecl(FunctionDecl *f)
    {
        return withFunction(f, [&]
                            { return RecursiveASTVisitor<Visitor>::TraverseFunctionDecl(f); });
    }
    bool TraverseCXXMethodDecl(CXXMethodDecl *f)
    {
        return withFunction(f, [&]
                            { return RecursiveASTVisitor<Visitor>::TraverseCXXMethodDecl(f); });
    }
    bool TraverseCXXConstructorDecl(CXXConstructorDecl *f)
    {
        return withFunction(f, [&]
                            { return RecursiveASTVisitor<Visitor>::TraverseCXXConstructorDecl(f); });
    }
    bool TraverseCXXDestructorDecl(CXXDestructorDecl *f)
    {
        return withFunction(f, [&]
                            { return RecursiveASTVisitor<Visitor>::TraverseCXXDestructorDecl(f); });
    }
    bool TraverseCXXConversionDecl(CXXConversionDecl *f)
    {
        return withFunction(f, [&]
                            { return RecursiveASTVisitor<Visitor>::TraverseCXXConversionDecl(f); });
    }
    template <class F>
    bool withLoop(Stmt *stmt, F traverse)
    {
        if (!current || (loopOwners.empty() && forbiddenLoops.empty()))
            return traverse();
        const auto &owner = graph[identity(current)];
        if (std::none_of(forbiddenLoops.begin(), forbiddenLoops.end(), [&](const auto &name)
                         { return ownsLoop(owner.name, name); }) &&
            std::none_of(loopOwners.begin(), loopOwners.end(), [&](const auto &pattern)
                         { return pattern == "*" || (!pattern.empty() && owner.name.find(pattern) != std::string::npos); }))
            return traverse();
        const size_t start = owner.calls.size();
        if (!traverse())
            return false;
        auto &calls = loops[{owner.name, location(stmt->getBeginLoc(), ctx.getSourceManager())}];
        calls.insert(calls.end(), owner.calls.begin() + start, owner.calls.end());
        return true;
    }
    bool TraverseForStmt(ForStmt *s)
    {
        llvm::SaveAndRestore<const Expr *> scope(retry, retryCondition(s->getCond()));
        return withLoop(s, [&]
                        { return RecursiveASTVisitor<Visitor>::TraverseForStmt(s); });
    }
    bool TraverseCXXForRangeStmt(CXXForRangeStmt *s)
    {
        llvm::SaveAndRestore<const Expr *> scope(retry, nullptr);
        return withLoop(s, [&]
                        { return RecursiveASTVisitor<Visitor>::TraverseCXXForRangeStmt(s); });
    }
    bool TraverseWhileStmt(WhileStmt *s)
    {
        llvm::SaveAndRestore<const Expr *> scope(retry, retryCondition(s->getCond()));
        return withLoop(s, [&]
                        { return RecursiveASTVisitor<Visitor>::TraverseWhileStmt(s); });
    }
    bool TraverseDoStmt(DoStmt *s)
    {
        llvm::SaveAndRestore<const Expr *> scope(retry, retryCondition(s->getCond()));
        return withLoop(s, [&]
                        { return RecursiveASTVisitor<Visitor>::TraverseDoStmt(s); });
    }
    bool VisitCallExpr(CallExpr *call)
    {
        if (!current)
            return true;
        auto &node = graph[identity(current)];
        auto site = location(call->getExprLoc(), ctx.getSourceManager());
        auto *callee = call->getDirectCallee();
        if (!callee)
        {
            node.unknown.push_back({"", site, "indirect/callback dispatch"});
            return true;
        }
        auto name = callee->getQualifiedNameAsString();
        auto kind = effect(name);
        const auto observed = observation(name, *call, *current, retry);
        const bool eventPoll = observed == Observation::Poll && llvm::StringRef(name).ends_with("::StreamEvent::Ready");
        if (observed == Observation::Wait && kind.empty())
            kind = "distributed wait";
        else if (observed == Observation::Poll && kind.empty() && !eventPoll)
            kind = "distributed progress";
        // A raw event can drive progress. The restricted compute prefix
        // exposes only its local producer, though its ordering needs review.
        if ((observed == Observation::Fence || eventPoll) &&
            node.name != "DNDS::Runtime::LocalCompute::Prefix::WaitHost")
            node.unknown.push_back({"", site, "stream event producer requires review: " + name});
        for (auto *a : callee->specific_attrs<AnnotateAttr>())
            if (a->getAnnotation() == "dnds_communication_effect")
                kind = "annotated communication effect";
        if (!kind.empty())
            node.effects.push_back({"", site, kind + ": " + name});
        node.calls.push_back({identity(callee), site, name, observed});
        if (auto *method = dyn_cast<CXXMethodDecl>(callee); method && method->isVirtual())
            node.unknown.push_back({"", site, "virtual dispatch: " + name});
        return true;
    }
    bool VisitCXXConstructExpr(CXXConstructExpr *e)
    {
        if (current && e->getConstructor())
            graph[identity(current)].calls.push_back({identity(e->getConstructor()), location(e->getExprLoc(), ctx.getSourceManager()), e->getConstructor()->getQualifiedNameAsString()});
        return true;
    }
    bool VisitVarDecl(VarDecl *v)
    {
        // Binding a reference does not destroy the referred object on scope
        // exit. Materialized temporaries have their own expression edges.
        if (!current || !v->hasLocalStorage() || v->getType()->isReferenceType())
            return true;
        auto *record = v->getType()->getAsCXXRecordDecl();
        if (record && record->getDestructor() && !record->getDestructor()->isTrivial())
            graph[identity(current)].calls.push_back({identity(record->getDestructor()), location(v->getLocation(), ctx.getSourceManager()), "implicit destructor: " + record->getQualifiedNameAsString()});
        return true;
    }
    bool VisitCXXBindTemporaryExpr(CXXBindTemporaryExpr *e)
    {
        if (current && e->getTemporary() && e->getTemporary()->getDestructor())
        {
            auto *d = e->getTemporary()->getDestructor();
            graph[identity(current)].calls.push_back({identity(d), location(e->getExprLoc(), ctx.getSourceManager()), "temporary destructor: " + d->getQualifiedNameAsString()});
        }
        return true;
    }
    bool TraverseLambdaExpr(LambdaExpr *e)
    {
        if (!current || !e || !e->getCallOperator())
            return RecursiveASTVisitor<Visitor>::TraverseLambdaExpr(e);
        auto &owner = graph[identity(current)];
        const auto site = location(e->getBeginLoc(), ctx.getSourceManager());
        auto *op = e->getCallOperator();
        auto id = identity(op);
        const auto &sm = ctx.getSourceManager();
        auto start = sm.getExpansionLoc(e->getBeginLoc());
        auto &body = graph[id];
        body.name = owner.name + "::lambda@" + std::to_string(sm.getSpellingLineNumber(start)) +
                    ":" + std::to_string(sm.getSpellingColumnNumber(start));
        // The body may escape through an unparsed registration site. A
        // conservative edge preserves findings for enclosing roots, while
        // the lexical name also permits targeted callback-only inventories.
        owner.calls.push_back({id, site, "possible callback: " + body.name});
        owner.unknown.push_back({"", site, "lambda callback/execution requires review"});
        for (auto *init : e->capture_inits())
            if (init && !TraverseStmt(init))
                return false;
        return withFunction(op, [&]
                            { return TraverseStmt(e->getBody()); });
    }
};
// Headers contribute the same definitions in many TUs. Collapse identical
// edges before walking the graph while retaining distinct call locations.
static void deduplicate(std::vector<Edge> &edges)
{
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end(), [](const Edge &a, const Edge &b)
                            { return !(a < b) && !(b < a); }),
                edges.end());
}
using Paths = std::map<std::string, const Edge *>;
struct Observations
{
    Paths waits, polls, fences;
};
static Observations observedPaths(const Graph &graph)
{
    // Keep an independent shortest path for each category. A nearby poll
    // must never hide a blocking call deeper in the same provider.
    std::map<std::string, std::vector<std::pair<std::string, const Edge *>>> callers;
    Observations result;
    std::queue<std::pair<std::string, Paths *>> ready;
    for (const auto &[id, node] : graph)
        for (const auto &call : node.calls)
        {
            if (call.observation != Observation::None)
            {
                auto &paths = call.observation == Observation::Wait ? result.waits : call.observation == Observation::Poll ? result.polls
                                                                                                                           : result.fences;
                if (paths.emplace(id, &call).second)
                    ready.emplace(id, &paths);
            }
            callers[call.target].emplace_back(id, &call);
        }
    while (!ready.empty())
    {
        const auto [target, paths] = ready.front();
        ready.pop();
        for (const auto &[parent, edge] : callers[target])
            if (paths->emplace(parent, edge).second)
                ready.emplace(parent, paths);
    }
    return result;
}

static bool reportPath(const Paths &witness, Observation kind, llvm::StringRef label, const std::string &site,
                       const std::string &owner, const Edge &call)
{
    if (call.observation != kind && !witness.count(call.target))
        return false;
    llvm::outs() << label << " " << site << " " << owner << '\n';
    const Edge *edge = &call;
    for (;;)
    {
        llvm::outs() << "  via " << edge->site << " " << edge->detail << '\n';
        if (edge->observation == kind)
            return true;
        edge = witness.at(edge->target);
    }
}

// Only opt in loop owners whose iteration axis is known. Template
// specializations of a group driver share a lexical location, but retain
// distinct callback edges. A common agreement after the loop is legal.
static int reportLoops(const Observations &paths, Loops &loops)
{
    std::set<std::string> missing(forbiddenLoops.begin(), forbiddenLoops.end());
    unsigned candidates = 0, rejected = 0, polls = 0, fences = 0;
    for (auto &[owner, calls] : loops)
    {
        bool check = false;
        for (const auto &name : forbiddenLoops)
            if (ownsLoop(owner.first, name))
            {
                missing.erase(name);
                check = true;
            }
        deduplicate(calls);
        for (const auto &call : calls)
        {
            if (reportPath(paths.waits, Observation::Wait, check ? "FORBIDDEN-LOOP-WAIT" : "LOOP-WAIT", owner.second, owner.first, call))
            {
                ++candidates;
                if (check)
                    ++rejected;
            }
            polls += reportPath(paths.polls, Observation::Poll, "LOOP-POLL", owner.second, owner.first, call);
            fences += reportPath(paths.fences, Observation::Fence, "LOOP-FENCE", owner.second, owner.first, call);
        }
    }
    llvm::outs() << "LOOP-SUMMARY loops=" << loops.size() << " candidates=" << candidates
                 << " polls=" << polls << " fences=" << fences
                 << " (review iteration axis, membership, conditional paths and completion order)\n";
    if (!forbiddenLoops.empty())
    {
        for (const auto &name : missing)
            llvm::errs() << "NO-LOOP-MATCH " << name << '\n';
        llvm::outs() << "LOOP-GATE rejected=" << rejected << " unmatched=" << missing.size() << '\n';
    }
    return !missing.empty() ? 2 : rejected ? 1
                                           : 0;
}

// Independent providers can also be invoked in successive statements.
// Keep each occurrence, even when two sites share a callee or a wait.
// Source order helps review, but says nothing about runtime control flow.
static void reportPhases(const Graph &graph, const Observations &paths)
{
    std::set<std::string> unmatched(phaseOwners.begin(), phaseOwners.end());
    size_t owners = 0, candidates = 0, polls = 0, fences = 0;
    for (const auto &[id, node] : graph)
    {
        bool selected = false;
        for (const auto &pattern : phaseOwners)
            if (!pattern.empty() && (node.name == pattern || llvm::StringRef(node.name).ends_with("::" + pattern)))
            {
                selected = true;
                unmatched.erase(pattern);
            }
        if (!selected)
            continue;
        ++owners;
        llvm::outs() << "PHASE-OWNER " << node.location << " " << node.name << '\n';
        // Keep the common graph in its original deterministic order.
        auto calls = node.calls;
        std::stable_sort(calls.begin(), calls.end(), [](const Edge &a, const Edge &b)
                         { return llvm::StringRef(a.site).compare_numeric(b.site) < 0; });
        for (const auto &call : calls)
        {
            if (phaseCalls)
                llvm::outs() << "PHASE-CALL " << call.site << " " << call.detail << '\n';
            candidates += reportPath(paths.waits, Observation::Wait, "PHASE-WAIT", call.site, node.name, call);
            polls += reportPath(paths.polls, Observation::Poll, "PHASE-POLL", call.site, node.name, call);
            fences += reportPath(paths.fences, Observation::Fence, "PHASE-FENCE", call.site, node.name, call);
        }
    }
    for (const auto &pattern : unmatched)
        llvm::outs() << "PHASE-UNMATCHED " << pattern << '\n';
    llvm::outs() << "PHASE-SUMMARY owners=" << owners << " candidates=" << candidates << " unmatched=" << unmatched.size()
                 << " polls=" << polls << " fences=" << fences
                 << " (review dependencies, membership and conditional paths in source order)\n";
}

class Consumer : public ASTConsumer
{
    Inventory &out;

public:
    explicit Consumer(Inventory &out) : out(out) {}
    void HandleTranslationUnit(ASTContext &c) override { Visitor(c, out).TraverseDecl(c.getTranslationUnitDecl()); }
};
class Action : public ASTFrontendAction
{
    Inventory &out;

public:
    explicit Action(Inventory &out) : out(out) {}
    std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &, llvm::StringRef) override { return std::make_unique<Consumer>(out); }
};
class Parser : public FrontendActionFactory
{
public:
    Inventory out;
    std::unique_ptr<FrontendAction> create() override { return std::make_unique<Action>(out); }
};

// Keep independent file managers and working directories. Never infer a
// local call is opaque or safe until all groups have supplied definitions.
static Inventory scan(const CompilationDatabase &db, llvm::ArrayRef<std::string> files)
{
    ClangTool tool(db, files, std::make_shared<PCHContainerOperations>(), llvm::vfs::createPhysicalFileSystem());
    Parser parser;
    parser.out.status = tool.run(&parser);
    return std::move(parser.out);
}

static void merge(Inventory &result, Inventory group)
{
    auto append = [](auto &out, auto &in)
    {
        out.insert(out.end(), std::make_move_iterator(in.begin()), std::make_move_iterator(in.end()));
    };
    result.status |= group.status;
    for (auto &[id, node] : group.graph)
    {
        auto [it, inserted] = result.graph.try_emplace(id, std::move(node));
        if (inserted)
            continue;
        auto &out = it->second;
        if (out.name.empty())
            out.name = std::move(node.name);
        if (!node.location.empty())
            out.location = std::move(node.location);
        out.root |= node.root;
        append(out.calls, node.calls);
        append(out.effects, node.effects);
        append(out.unknown, node.unknown);
    }
    for (auto &[owner, calls] : group.loops)
        append(result.loops[owner], calls);
}

int main(int argc, const char **argv)
{
    auto parsed = CommonOptionsParser::create(argc, argv, category, llvm::cl::OneOrMore);
    if (!parsed)
    {
        llvm::errs() << llvm::toString(parsed.takeError()) << '\n';
        return 2;
    }
    llvm::ArrayRef<std::string> files(parsed->getSourcePathList());
    if (!jobs || files.empty())
    {
        llvm::errs() << "Expected a positive job count and at least one source\n";
        return 2;
    }
    const size_t count = std::min<size_t>(jobs, files.size());
    const auto &db = parsed->getCompilations();
    std::vector<std::future<Inventory>> pending;
    for (size_t i = 0; i < count; ++i)
    {
        const size_t begin = i * files.size() / count;
        pending.push_back(std::async(count == 1 ? std::launch::deferred : std::launch::async, scan,
                                     std::cref(db), files.slice(begin, (i + 1) * files.size() / count - begin)));
    }
    // Merge in source order, independent of parser completion order.
    Inventory result = pending.front().get();
    for (size_t i = 1; i < count; ++i)
        merge(result, pending[i].get());
    if (result.status)
    {
        llvm::errs() << "Parse/driver failure: inventory incomplete\n";
        return 2;
    }
    auto &graph = result.graph;
    std::queue<std::string> q;
    std::map<std::string, std::pair<std::string, Edge>> parent;
    for (auto &[id, n] : graph)
    {
        deduplicate(n.calls);
        deduplicate(n.effects);
        deduplicate(n.unknown);
    }
    int loopStatus = 0;
    if (!loopOwners.empty() || !forbiddenLoops.empty() || !phaseOwners.empty())
    {
        const auto witness = observedPaths(graph);
        if (!loopOwners.empty() || !forbiddenLoops.empty())
            loopStatus = reportLoops(witness, result.loops);
        if (!phaseOwners.empty())
            reportPhases(graph, witness);
    }
    for (const auto &[id, n] : graph)
        for (const auto &e : n.effects)
            llvm::outs() << "EFFECT-OWNER " << e.site << " " << n.name << " -> " << e.detail << '\n';
    for (const auto &[id, n] : graph)
        if (n.root)
        {
            q.push(id);
            parent[id] = {"", {}};
            llvm::outs() << "ROOT " << n.location << " " << n.name << '\n';
        }
    if (fail && q.empty())
    {
        llvm::errs() << "No local roots matched; inventory incomplete\n";
        return 2;
    }
    unsigned findings = 0;
    while (!q.empty())
    {
        auto id = q.front();
        q.pop();
        auto &n = graph[id];
        auto report = [&](llvm::StringRef category, const Edge &e)
        {
            ++findings;
            std::vector<Edge> path;
            auto at = id;
            while (!parent[at].first.empty())
            {
                path.push_back(parent[at].second);
                at = parent[at].first;
            }
            std::reverse(path.begin(), path.end());
            llvm::outs() << category << " " << e.site << " " << e.detail << " [root " << graph[at].name << "]\n";
            for (auto &p : path)
                llvm::outs() << "  via " << p.site << " " << p.detail << '\n';
        };
        for (auto &e : n.effects)
            report("EFFECT", e);
        for (auto &e : n.unknown)
            report("UNKNOWN", e);
        for (auto &e : n.calls)
        {
            auto found = graph.find(e.target);
            if (found == graph.end() || found->second.location.empty())
            {
                report("UNKNOWN", {"", e.site, "opaque/unparsed: " + e.detail});
                continue;
            }
            if (!parent.count(e.target))
            {
                parent[e.target] = {id, e};
                q.push(e.target);
            }
        }
    }
    llvm::outs() << "SUMMARY functions=" << graph.size() << " reachable=" << parent.size() << " findings=" << findings << " (manual review required)\n";
    return loopStatus ? loopStatus : fail && findings ? 1
                                                      : 0;
}
