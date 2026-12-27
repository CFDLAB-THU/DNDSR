// Host API policy, independent of the Runtime lease and escape analysis.
#include <clang/AST/ASTConsumer.h>
#include <clang/AST/Attr.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/AST/TypeLoc.h>
#include <clang/Frontend/FrontendActions.h>
#include <clang/Tooling/CommonOptionsParser.h>
#include <clang/Tooling/Tooling.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/Path.h>
#include <functional>
#include <map>
#include <vector>
#include <set>
#include <string>

using namespace clang;
using namespace clang::tooling;
namespace
{
    llvm::cl::OptionCategory category("host pointer contracts");
    llvm::cl::opt<bool> fail("fail-on-findings", llvm::cl::desc("Return 1 for any unsuppressed finding"), llvm::cl::cat(category));
    llvm::cl::opt<bool> containers("container-only", llvm::cl::desc("Only flag pointers to Runtime arrays or standard containers"), llvm::cl::cat(category));
    llvm::cl::opt<bool> direct("top-level", llvm::cl::desc("Do not inspect elements in arrays or standard wrappers"), llvm::cl::cat(category));
    llvm::cl::opt<bool> unique("unique-sites", llvm::cl::desc("Collapse template variants at each source declaration"), llvm::cl::cat(category));
    llvm::cl::opt<bool> locals("locals", llvm::cl::desc("Also inspect explicitly declared local variables"), llvm::cl::cat(category));
    llvm::cl::opt<bool> details("policy-details", llvm::cl::desc("Append container classification and written type line range"), llvm::cl::cat(category));
    llvm::cl::list<std::string> scopes("scope", llvm::cl::desc("Only declarations in this file or subtree (repeatable)"),
                                       llvm::cl::ZeroOrMore, llvm::cl::cat(category));

    struct Inventory
    {
        struct Record
        {
            std::string text;
            bool container = false;
        };
        std::map<std::string, bool> roots;
        std::set<std::string> checked;
        std::map<std::string, Record> findings, exemptions;
    };

    std::string realPath(llvm::StringRef path)
    {
        llvm::SmallString<256> absolute;
        if (llvm::sys::fs::real_path(path, absolute))
            return {};
        return absolute.str().str();
    }

    // A nondependent class specialization is a RecordType in canonical form.
    // An unspecialized definition can instead carry a dependent template-id.
    struct Template
    {
        const TemplateDecl *decl = nullptr;
        llvm::ArrayRef<TemplateArgument> arguments;

        explicit Template(QualType type)
        {
            if (const auto *spec = type->getAs<TemplateSpecializationType>())
            {
                decl = spec->getTemplateName().getAsTemplateDecl();
                arguments = spec->template_arguments();
            }
            else if (const auto *record = dyn_cast_or_null<ClassTemplateSpecializationDecl>(type->getAsCXXRecordDecl()))
            {
                decl = record->getSpecializedTemplate();
                arguments = record->getTemplateArgs().asArray();
            }
        }

        bool Container() const
        {
            if (!decl || !decl->getIdentifier())
                return false;
            if (decl->isInStdNamespace())
                return llvm::StringSwitch<bool>(decl->getName())
                    .Cases("vector", "array", "deque", "list", "forward_list", true)
                    .Cases("map", "multimap", "set", "multiset", true)
                    .Cases("unordered_map", "unordered_multimap", "unordered_set", "unordered_multiset", true)
                    .Cases("basic_string", "stack", "queue", "priority_queue", true)
                    .Default(false);
            return llvm::StringSwitch<bool>(decl->getQualifiedNameAsString())
                .Cases("DNDS::Runtime::Array", "DNDS::Runtime::ArrayHandle", true)
                .Cases("DNDS::Runtime::ArrayPair", "DNDS::Runtime::ArrayPairHandle", true)
                .Default(false);
        }

        bool Wrapper() const
        {
            return Container() || (decl && decl->getIdentifier() && decl->isInStdNamespace() &&
                                   llvm::StringSwitch<bool>(decl->getName())
                                       .Cases("optional", "pair", "tuple", "variant", "reference_wrapper", true)
                                       .Cases("function", "move_only_function", "copyable_function", true)
                                       .Default(false));
        }
    };

    bool forbidden(QualType type, bool onlyContainers);
    bool containsPointer(const TemplateArgument &argument, bool onlyContainers)
    {
        if (argument.getKind() == TemplateArgument::Type)
            return forbidden(argument.getAsType(), onlyContainers);
        if (argument.getKind() == TemplateArgument::Pack)
            return llvm::any_of(argument.pack_elements(), [=](const auto &element)
                                { return containsPointer(element, onlyContainers); });
        return false;
    }

    // Semantic types prevent typedefs, using declarations, namespace aliases
    // and references to pointers from hiding a borrow.
    bool forbidden(QualType type, bool onlyContainers)
    {
        if (type.isNull())
            return false;
        auto value = type.getCanonicalType().getNonReferenceType();
        if (const auto *pack = value->getAs<PackExpansionType>())
            return forbidden(pack->getPattern(), onlyContainers);
        if (value->isPointerType())
        {
            if (!onlyContainers)
                return true;
            do
                value = value->getPointeeType();
            while (value->isPointerType());
            if (Template(value).Container())
                return true;
        }
        if (direct)
            return false;
        // A std::function stores the callback signature as a type argument.
        // Also inspect a C-style callback's signature for container borrows.
        if (const auto *signature = value->getAs<FunctionProtoType>())
            return forbidden(signature->getReturnType(), onlyContainers) ||
                   llvm::any_of(signature->param_types(), [=](QualType parameter)
                                { return forbidden(parameter, onlyContainers); });
        if (const auto *array = dyn_cast<ArrayType>(value.getTypePtr()))
            return forbidden(array->getElementType(), onlyContainers);
        const Template wrapper(value);
        return wrapper.Wrapper() && llvm::any_of(wrapper.arguments, [=](const auto &argument)
                                                 { return containsPointer(argument, onlyContainers); });
    }

    // Only an annotation directly attached to this declaration can justify
    // the exception. A function annotation covers the result, never arguments.
    std::string exception(const Decl &declaration)
    {
        for (auto *attr : declaration.specific_attrs<AnnotateAttr>())
        {
            auto text = attr->getAnnotation();
            if (attr->isInherited() || !text.consume_front("dnds_raw_pointer:"))
                continue;
            const auto [kind, detail] = text.split(':');
            if ((kind == "buffer" || kind == "abi" || kind == "low-level") && !detail.trim().empty())
                return text.str();
        }
        return {};
    }

    class Visitor : public RecursiveASTVisitor<Visitor>
    {
        const SourceManager &sm;
        Inventory &results;
        struct File
        {
            std::string name;
            std::vector<std::reference_wrapper<bool>> scopes;
        };
        std::map<FileID, File> paths;

        static bool external(llvm::StringRef name)
        {
            for (auto part = llvm::sys::path::begin(name); part != llvm::sys::path::end(name); ++part)
                if (*part == "external" || *part == "third_party" || *part == "third-party" || *part == "vendor" || *part == "generated")
                    return true;
            return false;
        }

        const File &file(SourceLocation loc)
        {
            loc = sm.getExpansionLoc(loc);
            const auto [entry, fresh] = paths.try_emplace(sm.getFileID(loc));
            auto &source = entry->second;
            if (!fresh || sm.isInSystemHeader(loc))
                return source;
            const auto written = sm.getFilename(loc);
            const auto name = realPath(written);
            if (name.empty() || external(written) || external(name))
                return source;
            source.name = name;
            for (auto &[root, seen] : results.roots)
                if (name == root || llvm::StringRef(name).starts_with(root + "/"))
                    source.scopes.emplace_back(seen);
            return source;
        }

        // Do not include parameters, initializers or a function body in a
        // result's changed-line footprint. A trailing return has its own
        // TypeLoc after the parameter list. Macros use the expansion site.
        SourceRange writtenType(const DeclaratorDecl &decl, SourceLocation site) const
        {
            if (!decl.getTypeSourceInfo())
                return site;
            auto type = decl.getTypeSourceInfo()->getTypeLoc();
            if (isa<FunctionDecl>(decl))
            {
                const auto fn = type.getAsAdjusted<FunctionTypeLoc>();
                if (!fn)
                    return site;
                type = fn.getReturnLoc();
            }
            const auto begin = sm.getExpansionLoc(type.getBeginLoc());
            const auto end = sm.getExpansionLoc(type.getEndLoc());
            if (begin.isInvalid() || end.isInvalid() || !sm.isWrittenInSameFile(site, begin) || !sm.isWrittenInSameFile(site, end))
                return site;
            return {begin, end};
        }

        void inspect(const DeclaratorDecl &decl, QualType type, const std::string &role, const std::string &api)
        {
            const auto loc = sm.getExpansionLoc(decl.getLocation());
            if (loc.isInvalid() || decl.isImplicit() || decl.getDeclContext()->isExternCContext())
                return;
            const auto &source = file(loc);
            if (source.name.empty() || (!results.roots.empty() && source.scopes.empty()))
                return;
            for (bool &seen : source.scopes)
                seen = true;
            const auto site = source.name + ":" + std::to_string(sm.getSpellingLineNumber(loc)) + ":" +
                              std::to_string(sm.getSpellingColumnNumber(loc)) + " " + role + " ";
            // Coalesce presentation only. A dependent field may be a pointer
            // in just one specialization. Check all variants before merging.
            const auto key = site + (unique ? decl.getNameAsString() : api);
            results.checked.insert(key);
            if (!forbidden(type, containers))
                return;
            const auto spelled = type.getAsString();
            const auto canonical = type.getCanonicalType().getAsString();
            auto text = site + api + " type=" + spelled + (spelled == canonical ? "" : " (canonical: " + canonical + ")");
            const auto reason = exception(decl);
            auto &records = reason.empty() ? results.findings : results.exemptions;
            if (!reason.empty())
                text += " [" + reason + "]";
            const bool container = details && (containers || forbidden(type, true));
            if (details)
            {
                const auto range = writtenType(decl, loc);
                text += container ? " policy=container:" : " policy=raw:";
                text += std::to_string(sm.getSpellingLineNumber(range.getBegin())) + ":" +
                        std::to_string(sm.getSpellingLineNumber(range.getEnd()));
            }
            // Prefer the first container violation, even when a raw
            // specialization appeared earlier at the same coalesced site.
            auto &record = records[key];
            if (record.text.empty() || (container && !record.container))
                record = {std::move(text), container};
        }

        static bool device(const FunctionDecl &f)
        {
            return f.hasAttr<CUDAGlobalAttr>() || (f.hasAttr<CUDADeviceAttr>() && !f.hasAttr<CUDAHostAttr>());
        }

    public:
        Visitor(ASTContext &context, Inventory &out) : sm(context.getSourceManager()), results(out) {}
        bool shouldVisitTemplateInstantiations() const { return true; }

        bool TraverseDecl(Decl *decl)
        {
            if (!decl)
                return true;
            if (const auto *fn = dyn_cast<FunctionDecl>(decl); fn && (fn->isExternC() || device(*fn)))
                return true;
            // Scope filters apply to the declaration itself. A class outside
            // the requested scope may include a member list from inside it.
            if (decl->getLocation().isValid() && !isa<NamespaceDecl, LinkageSpecDecl>(decl) && file(decl->getLocation()).name.empty())
                return true;
            return RecursiveASTVisitor<Visitor>::TraverseDecl(decl);
        }

        bool VisitFieldDecl(FieldDecl *field)
        {
            inspect(*field, field->getType(), "field", field->getQualifiedNameAsString());
            return true;
        }

        bool VisitVarDecl(VarDecl *variable)
        {
            if (isa<ParmVarDecl>(variable) || variable->isExternC() || variable->hasAttr<CUDADeviceAttr>() ||
                variable->hasAttr<CUDAConstantAttr>() || variable->hasAttr<CUDASharedAttr>())
                return true;
            if (variable->isStaticDataMember())
                inspect(*variable, variable->getType(), "static-field", variable->getQualifiedNameAsString());
            else if (variable->isFileVarDecl())
                inspect(*variable, variable->getType(), "global", variable->getQualifiedNameAsString());
            else if (locals && variable->isLocalVarDecl())
                inspect(*variable, variable->getType(), "local", variable->getQualifiedNameAsString());
            return true;
        }

        bool VisitFunctionDecl(FunctionDecl *fn)
        {
            if (fn->isImplicit() || fn->isExternC() || device(*fn) || isa<CXXDeductionGuideDecl>(fn))
                return true;
            const auto name = fn->getQualifiedNameAsString();
            if (!isa<CXXConstructorDecl, CXXDestructorDecl>(fn))
                inspect(*fn, fn->getReturnType(), "result", name);
            unsigned i = 0;
            for (const auto *param : fn->parameters())
            {
                auto api = name;
                if (param->getIdentifier())
                    api += "::" + param->getNameAsString();
                inspect(*param, param->getType(), "parameter #" + std::to_string(++i), api);
            }
            return true;
        }

        // The body is traversed normally. Compiler-created capture fields are
        // excluded, but the call operator has a source-level signature.
        bool VisitLambdaExpr(LambdaExpr *lambda)
        {
            return VisitFunctionDecl(lambda->getCallOperator());
        }
    };

    class Consumer : public ASTConsumer
    {
        Inventory &results;

    public:
        explicit Consumer(Inventory &out) : results(out) {}
        void HandleTranslationUnit(ASTContext &context) override
        {
            if (context.getLangOpts().CPlusPlus)
                Visitor(context, results).TraverseAST(context);
        }
    };
    class Action : public ASTFrontendAction
    {
        Inventory &results;

    public:
        explicit Action(Inventory &out) : results(out) {}
        std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &, llvm::StringRef) override
        {
            return std::make_unique<Consumer>(results);
        }
    };
    struct Parser : FrontendActionFactory
    {
        Inventory results;
        std::unique_ptr<FrontendAction> create() override { return std::make_unique<Action>(results); }
    };
}

int main(int argc, const char **argv)
{
    auto parsed = CommonOptionsParser::create(argc, argv, category, llvm::cl::OneOrMore);
    if (!parsed)
    {
        llvm::errs() << llvm::toString(parsed.takeError()) << '\n';
        return 2;
    }
    Parser parser;
    auto &out = parser.results;
    for (const auto &scope : scopes)
    {
        const auto resolved = realPath(scope);
        if (resolved.empty())
        {
            llvm::errs() << "Cannot resolve pointer check scope: " << scope << '\n';
            return 2;
        }
        out.roots.emplace(resolved, false);
    }
    ClangTool tool(parsed->getCompilations(), parsed->getSourcePathList());
    if (tool.run(&parser))
    {
        llvm::errs() << "Parse/driver failure: pointer check incomplete\n";
        return 2;
    }
    for (const auto &[root, seen] : out.roots)
        if (!seen)
        {
            llvm::errs() << "No host declarations matched pointer check scope: " << root << '\n';
            return 2;
        }
    for (const auto &entry : out.exemptions)
        llvm::outs() << "EXEMPT " << entry.second.text << '\n';
    for (const auto &entry : out.findings)
        llvm::outs() << "POINTER " << entry.second.text << '\n';
    llvm::outs() << "SUMMARY declarations=" << out.checked.size() << " findings=" << out.findings.size()
                 << " exemptions=" << out.exemptions.size() << '\n';
    return fail && !out.findings.empty() ? 1 : 0;
}
