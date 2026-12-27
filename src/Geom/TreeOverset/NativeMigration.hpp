#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "PartitionPolicy.hpp"
#include "ForegroundSnapshot.hpp"
#include "Geom/Transition/MeshTransition.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include <map>
#include <type_traits>

namespace DNDS::Geom::TreeOverset
{
    /// CPU fields attached to one native FG. This is a typed registration
    /// catalog over EntityField, not a replacement Array/storage facility.
    /// Forked slots are private to a prepared mesh transition; source slots
    /// retain their original associations after the new mesh is prepared.
    class NativeFieldBundle
    {
        struct Entry
        {
            EntityKind kind;
            explicit Entry(EntityKind value) : kind(value) {}
            virtual ~Entry() = default;
            virtual void Validate(const UnstructuredMesh &mesh) const = 0;
            virtual std::shared_ptr<Entry> Fork(const UnstructuredMesh &mesh) const = 0;
            virtual CompanionEntry Register(const std::string &name) = 0;
        };
        template <class T>
        struct Typed final : Entry
        {
            std::shared_ptr<EntityField<T>> field;
            Typed(EntityKind kind, std::shared_ptr<EntityField<T>> value) : Entry(kind), field(std::move(value)) {}
            void Validate(const UnstructuredMesh &mesh) const override
            {
                const auto space = mesh.Entities(this->kind);
                field->Validate(space);
                DNDS_check_throw_info(field->UntypedValues(space).GetDevice() == Runtime::Device::Host(), "TreeOverset fields are CPU-only");
            }
            std::shared_ptr<Entry> Fork(const UnstructuredMesh &mesh) const override
            {
                Validate(mesh);
                return std::make_shared<Typed<T>>(this->kind, std::make_shared<EntityField<T>>(field->ForkHostSlot(mesh.Entities(this->kind))));
            }
            CompanionEntry Register(const std::string &name) override
            {
                auto entry = field->Register(name);
                entry.attachment = [wrapper = field, attachment = std::move(entry.attachment)]
                {
                    const auto stamp = attachment();
                    DNDS_check_throw_info(wrapper->OwnsRegistration(stamp), "native field wrapper was moved or rebound");
                    return stamp;
                };
                return entry;
            }
        };
        std::map<std::string, std::shared_ptr<Entry>> _entries;

    public:
        template <class T>
        void Add(const UnstructuredMesh &mesh, std::string name, EntityKind kind, std::shared_ptr<EntityField<T>> field)
        {
            static_assert(std::is_arithmetic_v<T>, "TreeOverset native field bundle accepts arithmetic component Arrays");
            DNDS_check_throw_info(field && !name.empty() && !_entries.count(name), "invalid or duplicate native field registration");
            auto entry = std::make_shared<Typed<T>>(kind, std::move(field));
            entry->Validate(mesh);
            _entries.emplace(std::move(name), std::move(entry));
        }
        template <class T>
        std::shared_ptr<EntityField<T>> Get(const UnstructuredMesh &mesh, const std::string &name) const
        {
            const auto found = _entries.find(name);
            DNDS_check_throw_info(found != _entries.end(), "unregistered native field");
            const auto typed = std::dynamic_pointer_cast<Typed<T>>(found->second);
            DNDS_check_throw_info(typed, "native field component type mismatch");
            typed->Validate(mesh);
            return typed->field;
        }
        size_t Size() const { return _entries.size(); }
        NativeFieldBundle Fork(const UnstructuredMesh &mesh) const
        {
            NativeFieldBundle result;
            for (const auto &[name, entry] : _entries)
                result._entries.emplace(name, entry->Fork(mesh));
            return result;
        }
        std::vector<CompanionEntry> Register() const
        {
            std::vector<CompanionEntry> result;
            result.reserve(_entries.size());
            for (const auto &[name, entry] : _entries)
                result.push_back(entry->Register(name));
            return result;
        }

        /// Local delayed-publication check. Values may advance between epochs,
        /// but must not change while a detached update is being prepared.
        std::function<void()> PublicationGuard(const UnstructuredMesh &mesh) const
        {
            for (const auto &[name, entry] : _entries)
                entry->Validate(mesh);
            auto entries = Register();
            std::vector<CompanionAttachment> stamps;
            for (const auto &entry : entries)
                stamps.push_back(entry.attachment());
            return [entries = std::move(entries), stamps = std::move(stamps)]
            {
                for (size_t row = 0; row < entries.size(); ++row)
                {
                    const auto now = entries[row].attachment();
                    const auto &old = stamps[row];
                    DNDS_check_throw_info(now.destination == old.destination && now.allocation == old.allocation &&
                                              now.valuesVersion == old.valuesVersion && now.shapeVersion == old.shapeVersion &&
                                              now.rows == old.rows && now.schema == old.schema,
                                          "native field changed during overset preparation");
                }
            };
        }
    };

    struct NativeMigrationResult
    {
        std::shared_ptr<UnstructuredMesh> source, mesh;
        NativeFieldBundle fields;
        std::vector<int> domainToCoupling;
        uint64_t movedCells = 0;
    };

    /// Rows are in the same body order on every control rank. A nonmember
    /// contributes a null source, no fields and no targets for that slot.
    struct NativeMigrationInput
    {
        uint64_t body;
        std::shared_ptr<UnstructuredMesh> source;
        const NativeFieldBundle &fields;
        const std::vector<int> &targets;
    };
    /// If requested on every rank, retain one cell route per slot on the
    /// coupling context, including empty peers for nonmembers.
    std::vector<NativeMigrationResult> PrepareNativeMigrations(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling,
        const std::vector<NativeMigrationInput> &inputs,
        const std::function<void(const char *)> &checkpoint = {}, int ghostLayers = 1,
        OptionalRef<std::vector<Runtime::RowTransferPlan>> cellRoutes = {});

    /// Agree the body communicator membership before entering domain-only
    /// collectives. Returns the domain-to-coupling map on every coupling rank.
    std::vector<int> NativeDomainRanks(const std::shared_ptr<Runtime::CommunicationContext> &coupling,
                                       uint64_t bodyId, const std::shared_ptr<UnstructuredMesh> &source);

    /// Collective on coupling; nonmembers supply null mesh and empty fields /
    /// targets. Members prepare on their existing FG communicator in its true
    /// rank order. Targets outside that domain reject coherently. No partial
    /// result is published into source mesh or field handles. Returned candidate
    /// objects must still pass the overall overset/consumer commit checks.
    NativeMigrationResult PrepareNativeMigration(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling, uint64_t bodyId,
        std::shared_ptr<UnstructuredMesh> source, const NativeFieldBundle &fields,
        const std::vector<int> &ownedTargetCouplingRanks,
        const std::function<void(const char *)> &checkpoint = {}, int ghostLayers = 1);

    /// Bind material placement by persistent IDs to a captured native owned
    /// order. This is independent of the concatenation order of multiple bodies.
    template <class Proposal>
    std::vector<int> NativeForegroundTargets(const Proposal &proposal, const ForegroundSnapshot &snapshot)
    {
        const auto &owned = proposal.Source().Overlay().Owned();
        const auto &targets = proposal.OwnedTargetRanks();
        DNDS_check_throw_info(targets.size() == owned.size(), "partition target count differs from material rows");
        std::map<index, size_t> rows;
        for (size_t row = 0; row < owned.size(); ++row)
            if (owned[row].body == snapshot.body && owned[row].role == MaterialRole::Foreground)
                DNDS_check_throw_info(rows.emplace(owned[row].persistentId, row).second, "duplicate FG material identity");
        DNDS_check_throw_info(rows.size() == snapshot.cells.size() && snapshot.cells.size() == size_t(snapshot.cellSpace.NumOwned()),
                              "partition material differs from captured native owned cells");
        std::vector<int> result;
        result.reserve(snapshot.cells.size());
        for (const auto &cell : snapshot.cells)
        {
            const auto found = rows.find(cell.persistentId);
            DNDS_check_throw_info(found != rows.end(), "native cell missing from partition material");
            const auto &material = owned[found->second];
            DNDS_check_throw_info(material.type == cell.type && material.coordinates == cell.coordinates,
                                  "native geometry differs from partition material");
            result.push_back(targets[found->second]);
        }
        return result;
    }
}
