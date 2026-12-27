#pragma once

#include "CFV/Transition/ParentRangeTransfer.hpp"
#include "CFV/Transition/DerivedDataPolicy.hpp"
#include "Geom/Transition/MeshTransition.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/Cartesian/CartesianRecut.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <nlohmann/json.hpp>
#include <map>
#include <optional>
#include <variant>

namespace DNDS::CFV
{
    struct DerivedTransferRecord
    {
        std::string field;
        uint64_t ownedBytes = 0;
        bool migrated = false;
        std::string reason;
    };

    template <int dim>
    using CartesianDerivedTransfer = Geom::Cartesian::CartesianRecut::Geometry<dim>;

    /// Setup transaction borrowed from Geom. Numerical owners use the same
    /// authoritative cell route and independently decide which derived values
    /// have a valid correspondence. No Geom callback owns a CFV/Cauchy array.
    class DerivedDataTransfer
    {
        const Geom::PreparedMeshTransition *_mesh = nullptr;
        using Recut = Geom::Cartesian::CartesianRecut;
        std::optional<Recut::State> _cartesian;
        Runtime::RowTransferPlan _cells;
        std::vector<DerivedTransferRecord> _records;
        std::map<std::string, std::unique_ptr<ParentRangeTransfer>> _cellChildren;

    public:
        explicit DerivedDataTransfer(const Geom::PreparedMeshTransition &mesh)
            : _mesh(&mesh), _cells(mesh.ParentRows(Geom::EntityKind::Cell)) {}
        /// Local adoption only. The batch owns the source lease and admits
        /// all domains' parent routes together before this constructor runs.
        DerivedDataTransfer(const Geom::PreparedMeshTransition::Batch &batch, size_t slot)
            : _mesh(&batch.At(slot)), _cells(batch.CellRows(slot)) {}
        /// Adopt the jointly admitted compact-cell plan. The Geom provider
        /// either retained identical publications or proved a pure recut.
        explicit DerivedDataTransfer(Recut::Result result)
            : _cartesian(std::move(result.geometry)), _cells(std::move(result.cells))
        {
            ParentRangeTransfer::ValidateParents(_cells);
        }
        /// Standalone users can supply an existing leaf route. The same
        /// coordinator validates the target and reconstructs its support.
        template <int dim>
        DerivedDataTransfer(const Geom::Cartesian::CartesianCellSpace<dim> &source,
                            const Geom::Cartesian::CartesianSolidMask<dim> &solid,
                            const Geom::Cartesian::CartesianCellSpace<dim> &destination,
                            Runtime::RowTransferPlan cells,
                            std::shared_ptr<const Geom::Cartesian::CartesianCellNumbering> numbering = {})
            : DerivedDataTransfer(Recut::Prepare(Recut::Request<dim>{source, solid, std::move(numbering),
                                                                     Recut::Routed<dim>{destination, std::move(cells)}})) {}

        bool IsCartesian() const { return bool(_cartesian); }
        const Geom::PreparedMeshTransition &Mesh() const
        {
            DNDS_check_throw_info(_mesh, "this cell transfer has no unstructured mesh transition");
            return *_mesh;
        }
        template <class Function>
        decltype(auto) VisitCartesian(Function &&function) const
        {
            DNDS_check_throw_info(_cartesian, "this cell transfer has no Cartesian geometry");
            return std::visit(std::forward<Function>(function), *_cartesian);
        }
        const Runtime::RowTransferPlan &Cells() const { return _cells; }
        const ParentRangeTransfer &CellChildren(const std::string &rule, std::vector<index> prefix)
        {
            auto found = _cellChildren.find(rule);
            if (found != _cellChildren.end())
            {
                DNDS_check_throw_info(found->second->SourceOffsets() == prefix, "derived child rule reused with another ordering");
                return *found->second;
            }
            auto route = std::make_unique<ParentRangeTransfer>(_cells, std::move(prefix));
            return *_cellChildren.emplace(rule, std::move(route)).first->second;
        }
        const std::vector<DerivedTransferRecord> &Records() const { return _records; }
        void Record(std::string field, uint64_t bytes, bool migrated, std::string reason = {})
        {
            _records.push_back({std::move(field), bytes, migrated, std::move(reason)});
        }
        template <class T>
        void CopyCells(const Runtime::Array<T> &source, Runtime::Array<T> &destination, index width, const std::string &name)
        {
            ParentRangeTransfer::CopyRows(_cells, source, destination, width);
            Record(name, IndexBounds::Multiply<uint64_t>(_cells.DestinationRows(), IndexBounds::Multiply<uint64_t>(width, sizeof(T), "derived row bytes"), "derived cell bytes"), true);
        }
    };
}
