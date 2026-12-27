// Advisory inventory of aggregate value paths reachable from CUDA entries.
#include <clang/AST/ASTContext.h>
#include <clang/AST/Attr.h>
#include <clang/AST/ExprCXX.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/Frontend/CompilerInstance.h>
#include <clang/Frontend/FrontendActions.h>
#include <clang/Lex/Lexer.h>
#include <clang/Lex/PPCallbacks.h>
#include <clang/Tooling/CommonOptionsParser.h>
#include <clang/Tooling/Tooling.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/JSON.h>
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace
{
    using namespace clang;
    namespace cl = llvm::cl;
    cl::OptionCategory Category("DNDSR CUDA copy review");
    cl::opt<unsigned> MinBytes("min-bytes", cl::desc("Minimum aggregate size (default 0)"), cl::cat(Category));
    cl::list<std::string> Roots("source-root", cl::desc("Include project headers below this absolute directory (repeatable)"),
                                cl::ZeroOrMore, cl::cat(Category));

    // Clang 19 ignores CUDA's grid_constant attribute. Remember the annotation
    // at preprocessing time, including inside a project macro.
    struct GridAnnotations final : PPCallbacks
    {
        SourceManager &sm;
        std::set<unsigned> &locations;
        GridAnnotations(SourceManager &s, std::set<unsigned> &l) : sm(s), locations(l) {}
        void MacroExpands(const Token &token, const MacroDefinition &, SourceRange range, const MacroArgs *) override
        {
            if (token.getIdentifierInfo() && token.getIdentifierInfo()->isStr("__grid_constant__"))
                locations.insert(sm.getExpansionLoc(range.getBegin()).getRawEncoding());
        }
    };

    struct Source
    {
        ASTContext &ctx;
        const std::set<unsigned> &grid;
        bool Included(SourceLocation loc) const
        {
            const auto &sm = ctx.getSourceManager();
            loc = sm.getExpansionLoc(loc);
            if (loc.isInvalid() || sm.isInSystemHeader(loc))
                return false;
            if (sm.isWrittenInMainFile(loc) || Roots.empty())
                return true;
            auto file = sm.getFilename(loc);
            for (const auto &root : Roots)
                if (file.starts_with(root + "/"))
                    return true;
            return false;
        }
        std::string Location(SourceLocation loc) const
        {
            auto &sm = ctx.getSourceManager();
            return sm.getExpansionLoc(loc).printToString(sm);
        }
        std::string Text(const Expr *expr) const
        {
            if (!expr)
                return {};
            auto text = Lexer::getSourceText(CharSourceRange::getTokenRange(expr->getSourceRange()),
                                             ctx.getSourceManager(), ctx.getLangOpts());
            return text.take_front(120).str();
        }
        bool Grid(const ParmVarDecl *param) const
        {
            auto &sm = ctx.getSourceManager();
            auto pos = grid.lower_bound(sm.getExpansionLoc(param->getBeginLoc()).getRawEncoding());
            return pos != grid.end() && *pos <= sm.getExpansionLoc(param->getEndLoc()).getRawEncoding();
        }
        int64_t Size(QualType type) const
        {
            if (type.isNull() || type->isDependentType() || !type->isRecordType() || type->isIncompleteType() ||
                type->isSizelessType())
                return 0;
            return ctx.getTypeSizeInChars(type).getQuantity();
        }
    };

    // Strip the copy constructor itself to identify the original expression.
    // Do not look through arbitrary constructors or through a value-returning call.
    const Expr *SourceOf(const Expr *expr)
    {
        while (expr)
        {
            expr = expr->IgnoreParenImpCasts();
            if (auto *e = dyn_cast<ExprWithCleanups>(expr))
                expr = e->getSubExpr();
            else if (auto *e = dyn_cast<MaterializeTemporaryExpr>(expr))
                expr = e->getSubExpr();
            else if (auto *e = dyn_cast<CXXBindTemporaryExpr>(expr))
                expr = e->getSubExpr();
            else if (auto *e = dyn_cast<CXXConstructExpr>(expr); e && e->getConstructor()->isCopyOrMoveConstructor())
                expr = e->getArg(0);
            else
                break;
        }
        return expr;
    }

    struct Origin
    {
        const ValueDecl *decl = nullptr;
        bool indirect = false;
    };

    Origin Trace(const Expr *expr)
    {
        if (!expr)
            return {};
        expr = SourceOf(expr);
        if (auto *d = dyn_cast<DeclRefExpr>(expr))
            return {d->getDecl(), false};
        if (auto *member = dyn_cast<MemberExpr>(expr))
        {
            auto origin = Trace(member->getBase());
            origin.indirect |= member->isArrow();
            return origin;
        }
        if (auto *sub = dyn_cast<ArraySubscriptExpr>(expr))
        {
            auto origin = Trace(sub->getBase());
            origin.indirect |= !sub->getBase()->IgnoreParenImpCasts()->getType()->isArrayType();
            return origin;
        }
        if (auto *unary = dyn_cast<UnaryOperator>(expr); unary && unary->getOpcode() == UO_Deref)
            return {Trace(unary->getSubExpr()).decl, true};
        if (auto *call = dyn_cast<CXXOperatorCallExpr>(expr);
            call && (call->getOperator() == OO_Subscript || call->getOperator() == OO_Call))
            return {Trace(call->getArg(0)).decl, true};
        if (auto *call = dyn_cast<CXXMemberCallExpr>(expr))
            return {Trace(call->getImplicitObjectArgument()).decl, true};
        return {};
    }

    // Follow only direct subobjects and obvious aliases. A pointer-based
    // store with an unknown destination is never evidence of a stack copy.
    bool SharedTarget(const Expr *expr, unsigned depth = 0)
    {
        if (!expr || depth > 12)
            return false;
        expr = expr->IgnoreParenCasts();
        if (auto *ref = dyn_cast<DeclRefExpr>(expr))
        {
            auto *v = dyn_cast<VarDecl>(ref->getDecl());
            if (!v)
                return false;
            return v->hasAttr<CUDASharedAttr>() ||
                   ((v->getType()->isReferenceType() || v->getType()->isPointerType()) &&
                    SharedTarget(v->getInit(), depth + 1));
        }
        if (auto *member = dyn_cast<MemberExpr>(expr))
            return SharedTarget(member->getBase(), depth + 1);
        if (auto *sub = dyn_cast<ArraySubscriptExpr>(expr))
            return SharedTarget(sub->getBase(), depth + 1);
        if (auto *op = dyn_cast<CXXOperatorCallExpr>(expr); op && op->getOperator() == OO_Subscript)
            return SharedTarget(op->getArg(0), depth + 1);
        if (auto *unary = dyn_cast<UnaryOperator>(expr))
            return SharedTarget(unary->getSubExpr(), depth + 1);
        if (auto *add = dyn_cast<BinaryOperator>(expr); add && add->isAdditiveOp())
            return SharedTarget(add->getLHS(), depth + 1) || SharedTarget(add->getRHS(), depth + 1);
        return false;
    }

    enum class Use
    {
        NoWrite,
        IndirectWrite,
        Unknown,
        Written
    };

    struct Finding
    {
        llvm::json::Object data;
        const ValueDecl *target;
    };
    struct Node
    {
        unsigned sharedWrites = 0, asyncStages = 0, vectorLoads = 0;
        std::vector<const FunctionDecl *> calls;
        std::vector<Finding> findings;
        std::map<const ValueDecl *, Use> uses;
        std::set<const ValueDecl *> addressUsed;
        std::set<const FunctionDecl *> kernels;
    };
    using Graph = std::map<const FunctionDecl *, Node>;

    // Discover instantiated entries including kernels defined in .cuh files.
    // Bodies are visited separately, once per reachable specialization.
    struct Entries : RecursiveASTVisitor<Entries>
    {
        const Source &source;
        std::vector<const FunctionDecl *> functions;
        explicit Entries(const Source &s) : source(s) {}
        bool shouldVisitTemplateInstantiations() const { return true; }
        bool TraverseStmt(Stmt *) { return true; }
        bool TraverseDecl(Decl *d)
        {
            if (!d || (!isa<TranslationUnitDecl>(d) && !source.Included(d->getLocation())))
                return true;
            return RecursiveASTVisitor<Entries>::TraverseDecl(d);
        }
        bool VisitFunctionDecl(FunctionDecl *fn)
        {
            if (fn->hasAttr<CUDAGlobalAttr>() && fn->doesThisDeclarationHaveABody() && !fn->isDependentContext())
                functions.push_back(fn);
            return true;
        }
    };

    class Body final : public RecursiveASTVisitor<Body>
    {
        const Source &_source;
        const FunctionDecl *_fn;
        Node &_node;
        unsigned _loops = 0;

        void Mark(const Expr *expr, Use use)
        {
            auto origin = Trace(expr);
            if (!origin.decl)
                return;
            if (origin.indirect && use == Use::Written)
                use = Use::IndirectWrite;
            _node.uses[origin.decl] = std::max(_node.uses[origin.decl], use);
        }

        void Address(const Expr *expr, bool mutableAccess)
        {
            auto base = Trace(expr);
            if (base.decl && !base.indirect)
            {
                _node.addressUsed.insert(base.decl);
                if (mutableAccess)
                    Mark(expr, Use::Unknown);
            }
        }

        void Record(const char *rule, SourceLocation loc, QualType type, const Expr *init,
                    const ValueDecl *target = nullptr, const FunctionDecl *callee = nullptr,
                    const char *category = nullptr)
        {
            auto size = _source.Size(type);
            if (!size || size < MinBytes || !_source.Included(loc))
                return;
            auto *expr = SourceOf(init);
            auto base = Trace(expr);
            const char *origin = "expression";
            if (base.indirect)
                origin = "indirect";
            else if (auto *p = dyn_cast_or_null<ParmVarDecl>(base.decl))
            {
                auto *parent = dyn_cast<FunctionDecl>(p->getDeclContext());
                origin = parent && parent->hasAttr<CUDAGlobalAttr>() ? "kernel-param" : "argument";
            }
            else if (auto *v = dyn_cast_or_null<VarDecl>(base.decl))
                origin = v->hasGlobalStorage() ? "global" : "local";
            else if (expr && isa<CallExpr>(expr))
                origin = expr->isGLValue() ? "borrowed-result" : "returned-value";

            if (!category)
                category = !expr ? "signature" : expr->isLValue() ? "lvalue"
                                             : expr->isXValue()   ? "xvalue"
                                                                  : "prvalue";
            llvm::json::Object row{
                {"kind", rule}, {"location", _source.Location(loc)}, {"type", type.getAsString()}, {"bytes", size}, {"function", _fn->getQualifiedNameAsString()}, {"source", _source.Text(expr)}, {"origin", origin}, {"form", category}, {"in_loop", _loops != 0}, {"target", target ? target->getNameAsString() : ""}, {"callee", callee ? callee->getQualifiedNameAsString() : ""}, {"declaration", callee ? _source.Location(target ? target->getLocation() : callee->getLocation()) : ""}};
            if (auto *param = dyn_cast_or_null<ParmVarDecl>(target); param && _fn->hasAttr<CUDAGlobalAttr>() && !callee)
                row["grid_constant"] = _source.Grid(param);
            _node.findings.push_back({std::move(row), target});
        }

        void Assign(const Expr *lhs, const Expr *rhs, SourceLocation loc)
        {
            if (SharedTarget(lhs))
            {
                ++_node.sharedWrites;
                return;
            }
            Mark(lhs, Use::Written);
            auto dest = Trace(lhs);
            auto *v = dyn_cast_or_null<VarDecl>(dest.decl);
            if (!dest.indirect && v && v->hasLocalStorage() && !v->getType()->isReferenceType() && SourceOf(rhs)->isGLValue())
                Record("assignment", loc, lhs->getType(), rhs, v);
        }

        void Call(const FunctionDecl *fn, ArrayRef<Expr *> args)
        {
            if (!fn)
            {
                for (auto *arg : args)
                    Mark(arg, Use::Unknown);
                return;
            }
            const auto *def = fn->getDefinition();
            if (def && _source.Included(def->getLocation()) && !def->isDependentContext() && !def->isImplicit())
                _node.calls.push_back(def);
            const bool project = _source.Included(fn->getLocation());
            for (unsigned i = 0; i < std::min<size_t>(args.size(), fn->getNumParams()); ++i)
            {
                auto *param = fn->getParamDecl(i);
                auto *arg = args[i];
                auto type = param->getType();
                if (type->isReferenceType())
                    Address(arg, !type.getNonReferenceType().isConstQualified());
                else if (project)
                    Record("argument", arg->getExprLoc(), type, arg, param, fn);
            }
        }

    public:
        Body(const Source &source, const FunctionDecl *fn, Node &node) : _source(source), _fn(fn), _node(node) {}
        void Run()
        {
            if (_fn->hasAttr<CUDAGlobalAttr>())
                for (auto *p : _fn->parameters())
                    Record("kernel-parameter", p->getLocation(), p->getType(), nullptr, p);
            if (auto *ctor = dyn_cast<CXXConstructorDecl>(_fn))
                for (auto *init : ctor->inits())
                {
                    auto *value = init->getInit();
                    if (!value)
                        continue;
                    if (SourceOf(value)->isGLValue())
                    {
                        if (init->isBaseInitializer())
                            Record("base", init->getSourceLocation(), QualType(init->getBaseClass(), 0), value);
                        else if (auto *field = init->getMember())
                            Record("member", init->getSourceLocation(), field->getType(), value, field);
                    }
                    TraverseStmt(value);
                }
            TraverseStmt(_fn->getBody());
        }

        bool TraverseStmt(Stmt *s)
        {
            if (!s)
                return true;
            const bool loop = isa<ForStmt, CXXForRangeStmt, WhileStmt, DoStmt>(s);
            _loops += loop;
            bool ok = RecursiveASTVisitor<Body>::TraverseStmt(s);
            _loops -= loop;
            return ok;
        }
        bool TraverseIfStmt(IfStmt *s)
        {
            if (s->isConstexpr())
                if (auto selected = s->getNondiscardedCase(_source.ctx))
                    return TraverseStmt(s->getInit()) && TraverseStmt(s->getConditionVariableDeclStmt()) &&
                           TraverseStmt(s->getCond()) && TraverseStmt(*selected);
            return RecursiveASTVisitor<Body>::TraverseIfStmt(s);
        }
        bool TraverseLambdaExpr(LambdaExpr *lambda)
        {
            unsigned i = 0;
            for (const auto &capture : lambda->captures())
            {
                auto *expr = lambda->capture_init_begin()[i++];
                if (expr && capture.getCaptureKind() == LCK_ByCopy && capture.capturesVariable())
                    Record("capture", capture.getLocation(), expr->getType(), expr, capture.getCapturedVar());
                else if (expr && capture.getCaptureKind() == LCK_StarThis)
                    Record("capture", capture.getLocation(), expr->getType(), expr);
                else if (expr && capture.getCaptureKind() == LCK_ByRef)
                    Address(expr, true);
                TraverseStmt(expr);
            }
            return true; // operator() is a separate reachable function.
        }
        bool VisitVarDecl(VarDecl *v)
        {
            if (v->isImplicit() || !v->hasLocalStorage() || !v->getInit() || isa<ParmVarDecl>(v))
                return true;
            auto type = v->getType();
            if (v->hasAttr<CUDASharedAttr>())
                return true;
            auto *decl = type->getAsRecordDecl();
            if (type->isVectorType() || (decl && _source.ctx.getSourceManager().getFilename(decl->getLocation()).ends_with("/vector_types.h")))
            {
                if (SourceOf(v->getInit())->isGLValue())
                    ++_node.vectorLoads;
                return true;
            }
            if (type->isReferenceType())
                Address(v->getInit(), !type.getNonReferenceType().isConstQualified());
            else if (SourceOf(v->getInit())->isGLValue())
                Record("local", v->getLocation(), type, v->getInit(), v);
            return true;
        }
        bool VisitReturnStmt(ReturnStmt *s)
        {
            if (auto *value = s->getRetValue())
                Record("return", s->getReturnLoc(), _fn->getReturnType(), value, nullptr, _fn,
                       s->getNRVOCandidate() ? "nrvo" : nullptr);
            return true;
        }
        bool VisitInitListExpr(InitListExpr *expr)
        {
            // The syntactic form can have no type and can omit fields.
            // Inspect the semantic form once, without revisiting its children.
            if (!expr->isSemanticForm())
                expr = expr->getSemanticForm();
            if (!expr || expr->getType().isNull() || expr->getType()->isDependentType())
                return true;
            auto *record = expr->getType()->getAsCXXRecordDecl();
            if (!record || !expr->isSemanticForm() || !record->isAggregate() || record->isUnion())
                return true;
            unsigned i = 0;
            for (const auto &base : record->bases())
            {
                if (i >= expr->getNumInits())
                    return true;
                auto *init = expr->getInit(i++);
                if (init && SourceOf(init)->isGLValue())
                    Record("base", init->getExprLoc(), base.getType(), init);
            }
            for (auto *field : record->fields())
            {
                if (field->isUnnamedBitField())
                    continue;
                if (i >= expr->getNumInits())
                    break;
                auto *init = expr->getInit(i++);
                if (init && SourceOf(init)->isGLValue())
                    Record("field", init->getExprLoc(), field->getType(), init, field);
            }
            return true;
        }
        bool VisitCallExpr(CallExpr *e)
        {
            auto *callee = e->getDirectCallee();
            if (callee && callee->getIdentifier() && callee->getName() == "__pipeline_memcpy_async")
            {
                ++_node.asyncStages;
                return true;
            }
            ArrayRef<Expr *> args(e->getArgs(), e->getNumArgs());
            if (auto *op = dyn_cast<CXXOperatorCallExpr>(e))
            {
                if (op->isAssignmentOp() && args.size() == 2)
                {
                    if (op->getOperator() == OO_Equal)
                        Assign(args[0], args[1], e->getExprLoc());
                    else
                        Mark(args[0], Use::Written);
                }
                if (auto *method = dyn_cast_or_null<CXXMethodDecl>(callee); method && method->isInstance() && !args.empty())
                {
                    if (!op->isAssignmentOp())
                        Address(args.front(), !method->isConst());
                    args = args.drop_front();
                }
            }
            if (auto *call = dyn_cast<CXXMemberCallExpr>(e))
                if (auto *method = call->getMethodDecl())
                    Address(call->getImplicitObjectArgument(), !method->isConst());
            Call(callee, args);
            return true;
        }
        bool VisitCXXConstructExpr(CXXConstructExpr *expr)
        {
            if (!expr->getConstructor()->isCopyOrMoveConstructor())
                Call(expr->getConstructor(), {expr->getArgs(), expr->getNumArgs()});
            return true;
        }
        bool VisitBinaryOperator(BinaryOperator *op)
        {
            if (op->getOpcode() == BO_Assign)
                Assign(op->getLHS(), op->getRHS(), op->getExprLoc());
            else if (op->isAssignmentOp())
                Mark(op->getLHS(), Use::Written);
            return true;
        }
        bool VisitGCCAsmStmt(GCCAsmStmt *stmt)
        {
            auto text = stmt->getAsmString()->getString();
            if (text.contains("cp.async") && text.contains(".shared.global"))
                ++_node.asyncStages;
            return true;
        }
        bool VisitUnaryOperator(UnaryOperator *op)
        {
            if (op->isIncrementDecrementOp())
                Mark(op->getSubExpr(), Use::Written);
            if (op->getOpcode() == UO_AddrOf)
                Address(op->getSubExpr(), !op->getSubExpr()->getType().isConstQualified());
            return true;
        }
    };

    class Consumer final : public ASTConsumer
    {
        std::set<unsigned> &_grid;

    public:
        explicit Consumer(std::set<unsigned> &grid) : _grid(grid) {}
        void HandleTranslationUnit(ASTContext &ctx) override
        {
            if (ctx.getDiagnostics().hasErrorOccurred())
                return;
            if (!ctx.getLangOpts().CUDAIsDevice)
            {
                ctx.getDiagnostics().Report(ctx.getDiagnostics().getCustomDiagID(
                    DiagnosticsEngine::Error, "CUDA device pass required (use --cuda-device-only)"));
                return;
            }
            Source source{ctx, _grid};
            Entries entries(source);
            entries.TraverseDecl(ctx.getTranslationUnitDecl());
            Graph graph;
            std::vector<const FunctionDecl *> order;
            std::map<const FunctionDecl *, unsigned> ids;
            for (auto *entry : entries.functions)
            {
                unsigned id = ids.size();
                if (!ids.emplace(entry, id).second)
                    continue;
                std::string name;
                llvm::raw_string_ostream os(name);
                entry->getNameForDiagnostic(os, ctx.getPrintingPolicy(), true);
                llvm::outs() << llvm::json::Value(llvm::json::Object{
                                    {"kind", "entry"}, {"id", id}, {"function", name}, {"location", source.Location(entry->getLocation())}, {"signature", entry->getType().getAsString()}})
                             << '\n';
                std::vector<const FunctionDecl *> work{entry};
                while (!work.empty())
                {
                    auto *fn = work.back();
                    work.pop_back();
                    auto &node = graph[fn];
                    if (!node.kernels.insert(entry).second)
                        continue;
                    if (node.kernels.size() == 1)
                    {
                        order.push_back(fn);
                        Body(source, fn, node).Run();
                    }
                    work.insert(work.end(), node.calls.begin(), node.calls.end());
                }
            }
            unsigned shared = 0, async = 0, vectors = 0;
            for (auto *fn : order)
            {
                auto &node = graph.at(fn);
                shared += node.sharedWrites;
                async += node.asyncStages;
                vectors += node.vectorLoads;
                std::vector<unsigned> sorted;
                for (auto *kernel : node.kernels)
                    sorted.push_back(ids.at(kernel));
                std::sort(sorted.begin(), sorted.end());
                for (auto &finding : node.findings)
                {
                    auto &data = finding.data;
                    auto *target = finding.target;
                    const Node *owner = &node;
                    if (auto *param = dyn_cast_or_null<ParmVarDecl>(target))
                    {
                        auto *decl = dyn_cast<FunctionDecl>(param->getDeclContext());
                        auto *def = decl ? decl->getDefinition() : nullptr;
                        if (def && graph.count(def) && param->getFunctionScopeIndex() < def->getNumParams())
                        {
                            owner = &graph.at(def);
                            target = def->getParamDecl(param->getFunctionScopeIndex());
                        }
                        else
                            owner = nullptr;
                    }
                    auto use = Use::Unknown;
                    if (owner && isa_and_nonnull<VarDecl>(target) && data.getString("kind") != "capture")
                    {
                        auto it = owner->uses.find(target);
                        use = it == owner->uses.end() ? Use::NoWrite : it->second;
                        data["address_use"] = owner->addressUsed.count(target) != 0;
                    }
                    data["use"] = use == Use::Written ? "modified" : use == Use::IndirectWrite ? "indirect-write"
                                                                 : use == Use::NoWrite         ? "no-write-seen"
                                                                                               : "unknown";
                    data["entries"] = llvm::json::Array(sorted);
                    llvm::outs() << llvm::json::Value(std::move(data)) << '\n';
                }
            }
            llvm::outs() << llvm::json::Value(llvm::json::Object{
                                {"kind", "coverage"}, {"entries", ids.size()}, {"functions", order.size()}, {"shared_writes_excluded", shared}, {"async_staging_excluded", async}, {"vector_loads_excluded", vectors}, {"scope", "AST candidates only. Excludes recognized shared staging and standalone vector loads. Verify private stores in PTX/SASS."}})
                         << '\n';
        }
    };

    class Action final : public ASTFrontendAction
    {
        std::set<unsigned> _grid;

    public:
        std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &ci, llvm::StringRef) override
        {
            ci.getPreprocessor().addPPCallbacks(std::make_unique<GridAnnotations>(ci.getSourceManager(), _grid));
            return std::make_unique<Consumer>(_grid);
        }
    };
}

int main(int argc, const char **argv)
{
    auto options = clang::tooling::CommonOptionsParser::create(argc, argv, Category);
    if (!options)
    {
        llvm::errs() << llvm::toString(options.takeError());
        return 2;
    }
    clang::tooling::ClangTool tool(options->getCompilations(), options->getSourcePathList());
    return tool.run(clang::tooling::newFrontendActionFactory<Action>().get()) ? 2 : 0;
}
