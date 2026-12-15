#pragma once

#include <clang/AST/ExprCXX.h>
#include <clang/AST/DeclTemplate.h>
#include <llvm/ADT/StringSwitch.h>

namespace RuntimeCheck
{
    using namespace clang;
    using Var = const VarDecl *;

    // Work with declarations, including through typedefs and namespace aliases.
    // In particular, ignore unrelated libraries' Read, View, Wait and Submit.
    inline bool InRuntime(const DeclContext *context)
    {
        const auto *ns = dyn_cast<NamespaceDecl>(context);
        return ns && ns->getIdentifier() && ns->getName() == "Runtime" && ns->getQualifiedNameAsString() == "DNDS::Runtime";
    }

    inline llvm::StringRef Name(const NamedDecl *decl)
    {
        return decl && decl->getIdentifier() ? decl->getName() : llvm::StringRef{};
    }

    enum class Kind
    {
        Other,
        Lease,
        MutableArray,
        Metadata,
        View,
        Engine,
        Stream,
        Event
    };

    inline Kind Classify(QualType type)
    {
        if (type.isNull())
            return Kind::Other;
        const auto *record = type.getNonReferenceType()->getAsCXXRecordDecl();
        if (!record)
            return Kind::Other;
        const auto *parent = record->getDeclContext();
        auto name = Name(record);
        if (name == "SpanView" && record->getQualifiedNameAsString() == "DNDS::SpanView")
            return Kind::View;
        if (name == "ReadLease")
            if (const auto *pair = dyn_cast<CXXRecordDecl>(parent))
                if (Name(pair) == "ArrayPairHandle" && InRuntime(pair->getDeclContext()))
                    return Kind::Lease;
        if (!InRuntime(parent))
            return Kind::Other;
        return llvm::StringSwitch<Kind>(name)
            .Cases("ArrayAccess", "ReadAccess", "WriteAccess", "Access", Kind::Lease)
            .Case("ArrayHandle", Kind::MutableArray)
            .Case("MetadataBuffer", Kind::Metadata)
            .Cases("ArrayView", "PairReadView", "RowSpan", "StridedRowIterator", "Span", Kind::View)
            .Case("EagerEngine", Kind::Engine)
            .Case("ExecutionStream", Kind::Stream)
            .Case("StreamEvent", Kind::Event)
            .Default(Kind::Other);
    }

    inline bool BorrowType(QualType type)
    {
        return type->isPointerType() || type->isReferenceType() || Classify(type) == Kind::View;
    }

    inline bool StdCall(const CallExpr *call, llvm::StringRef name)
    {
        const auto *decl = call->getDirectCallee();
        return Name(decl) == name && decl->isInStdNamespace();
    }

    /// Peel syntax and copies, never an arbitrary wrapper that may own its data.
    inline const Expr *Peel(const Expr *expr)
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
            else if (auto *cast = dyn_cast<CXXFunctionalCastExpr>(expr); cast && cast->getCastKind() == CK_ConstructorConversion)
                expr = cast->getSubExpr();
            else if (auto *ctor = dyn_cast<CXXConstructExpr>(expr); ctor && ctor->getConstructor()->isCopyOrMoveConstructor() &&
                                                                    Classify(ctor->getType()) != Kind::Other)
                expr = ctor->getArg(0);
            else if (auto *call = dyn_cast<CallExpr>(expr); call && call->getNumArgs() == 1 &&
                                                            (StdCall(call, "move") || StdCall(call, "forward")))
                expr = call->getArg(0);
            else
                break;
        }
        return expr;
    }

    inline Var Variable(const Expr *expr)
    {
        const auto *ref = dyn_cast_or_null<DeclRefExpr>(Peel(expr));
        return ref ? dyn_cast<VarDecl>(ref->getDecl()) : nullptr;
    }

    // Only these constructors publish a fresh allocation. A by-value factory
    // can instead return a shallow copy whose storage is pinned elsewhere.
    inline bool FreshMetadata(const Expr *expr)
    {
        if (!expr || !expr->isPRValue() || Classify(expr->getType()) != Kind::Metadata)
            return false;
        if (auto *ctor = dyn_cast<CXXConstructExpr>(expr))
            return !ctor->getConstructor()->isDefaultConstructor() && !ctor->getConstructor()->isCopyOrMoveConstructor();
        auto *call = dyn_cast<CallExpr>(expr);
        auto *method = call ? dyn_cast_or_null<CXXMethodDecl>(call->getDirectCallee()) : nullptr;
        return method && Name(method->getParent()) == "MetadataBuffer" && InRuntime(method->getParent()->getDeclContext()) &&
               (Name(method) == "Generate" || Name(method) == "CopyTo");
    }

    inline llvm::StringRef RuntimeCall(const CallExpr *call)
    {
        const auto *decl = call->getDirectCallee();
        return decl && InRuntime(decl->getDeclContext()) ? Name(decl) : llvm::StringRef{};
    }

    inline const LambdaExpr *Callback(const Expr *expr)
    {
        expr = Peel(expr);
        // Engine::Submit converts its lambda to std::function.
        if (const auto *ctor = dyn_cast<CXXConstructExpr>(expr); ctor && ctor->getNumArgs() == 1)
            expr = Peel(ctor->getArg(0));
        return dyn_cast<LambdaExpr>(expr);
    }

    // Constructing the shared base handle often inserts a converting
    // constructor. A named launcher may already be bound to another lane.
    inline bool NewLauncher(const Expr *expr)
    {
        expr = Peel(expr);
        if (const auto *ctor = dyn_cast<CXXConstructExpr>(expr); ctor && ctor->getNumArgs() == 1)
            expr = Peel(ctor->getArg(0));
        const auto *call = dyn_cast<CallExpr>(expr);
        return call && StdCall(call, "make_shared");
    }

    inline bool InlineCPU(Var engine)
    {
        if (!engine || !engine->hasInit())
            return false;
        const auto *ctor = dyn_cast<CXXConstructExpr>(Peel(engine->getInit()));
        if (!ctor || !ctor->getNumArgs())
            return false;
        auto *count = Peel(ctor->getArg(0));
        if (const auto *arg = dyn_cast<CXXDefaultArgExpr>(count))
            count = Peel(arg->getExpr());
        const auto *threads = dyn_cast<IntegerLiteral>(count);
        return threads && threads->getValue().isZero();
    }

    /// Only the backing argument contributes to a borrow, never a length,
    /// policy, row number or index. Ordinary scalar copies are filtered by
    /// the destination type before the chain is followed.
    inline const Expr *Backing(const Expr *expr)
    {
        if (const auto *op = dyn_cast<UnaryOperator>(expr); op && (op->getOpcode() == UO_Deref || op->getOpcode() == UO_AddrOf))
            return op->getSubExpr();
        if (const auto *sub = dyn_cast<ArraySubscriptExpr>(expr))
            return sub->getBase();
        if (const auto *member = dyn_cast<MemberExpr>(expr))
            return BorrowType(member->getType()) && Classify(member->getBase()->getType()) == Kind::View ? member->getBase() : nullptr;
        if (const auto *op = dyn_cast<CXXOperatorCallExpr>(expr))
            if (op->getOperator() == OO_Subscript || op->getOperator() == OO_Call)
                return op->getArg(0);
        if (const auto *member = dyn_cast<CXXMemberCallExpr>(expr))
        {
            auto name = Name(member->getMethodDecl());
            if (name == "View" || name == "DynamicView" || name == "HostView" || name == "Row" ||
                name == "BorrowRow" || name == "BorrowElement" || name == "BorrowData" || name == "At" ||
                name == "Subspan" || name == "begin" || name == "end" || name == "cbegin" || name == "cend" ||
                name == "data" || name == "back")
                return member->getImplicitObjectArgument();
        }
        if (const auto *call = dyn_cast<CallExpr>(expr))
        {
            auto name = RuntimeCall(call);
            if (name == "ProjectKernelView" || name == "ProjectKernelPair" || name == "MetadataArrayView" || name == "BorrowElement")
                return call->getArg(0);
        }
        if (Classify(expr->getType()) == Kind::View)
        {
            if (auto *ctor = dyn_cast<CXXConstructExpr>(expr); ctor && ctor->getNumArgs())
                return ctor->getArg(0);
            if (auto *list = dyn_cast<InitListExpr>(expr); list && list->getNumInits())
                return list->getInit(0);
        }
        return nullptr;
    }

    inline std::pair<const Expr *, const Expr *> Assignment(const Stmt *stmt)
    {
        if (const auto *op = dyn_cast<BinaryOperator>(stmt); op && op->getOpcode() == BO_Assign)
            return {op->getLHS(), op->getRHS()};
        if (const auto *op = dyn_cast<CXXOperatorCallExpr>(stmt); op && op->getOperator() == OO_Equal)
            return {op->getArg(0), op->getArg(1)};
        return {};
    }
}
