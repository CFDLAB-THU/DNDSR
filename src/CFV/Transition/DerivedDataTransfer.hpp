#pragma once

#include "CFV/Transition/ParentRangeTransfer.hpp"
#include "CFV/Transition/DerivedDataPolicy.hpp"
#include "Geom/Transition/MeshTransition.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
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
    struct CartesianDerivedTransfer
    {
        static constexpr int dimension = dim;
        Geom::Cartesian::CartesianCellSpace<dim> sourceSpace, destinationSpace;
        Geom::Cartesian::CartesianSolidMask<dim> sourceSolid, destinationSolid;
    };

    /// Setup transaction borrowed from Geom. Numerical owners use the same
    /// authoritative cell route and independently decide which derived values
    /// have a valid correspondence. No Geom callback owns a CFV/Cauchy array.
    class DerivedDataTransfer
    {
        const Geom::PreparedMeshTransition *_mesh = nullptr;
        std::optional<std::variant<CartesianDerivedTransfer<2>, CartesianDerivedTransfer<3>>> _cartesian;
        Runtime::RowTransferPlan _cells;
        ParentRangeTransfer _cellValues;
        std::vector<DerivedTransferRecord> _records;
        std::map<std::string, std::unique_ptr<ParentRangeTransfer>> _cellChildren;
        static std::vector<index> UnitPrefix(index rows)
        {
            std::vector<index> result(size_t(rows) + 1);
            std::iota(result.begin(), result.end(), index(0));
            return result;
        }
        static Runtime::RowTransferPlan CellRoute(const Geom::PreparedMeshTransition &mesh)
        {
            return mesh.ParentRows(Geom::EntityKind::Cell);
        }

    public:
        explicit DerivedDataTransfer(const Geom::PreparedMeshTransition &mesh)
            : _mesh(&mesh), _cells(CellRoute(mesh)), _cellValues(_cells, UnitPrefix(_cells.SourceRows())) {}
        /// The Geom replay proves every routed key/level and physical solid
        /// boundary before any numerical state is copied. This is a pure
        /// ownership transition; equal row counts alone never admit AMR.
        template <int dim>
        DerivedDataTransfer(const Geom::Cartesian::CartesianCellSpace<dim> &source,
                            const Geom::Cartesian::CartesianSolidMask<dim> &solid,
                            const Geom::Cartesian::CartesianCellSpace<dim> &destination,
                            Runtime::RowTransferPlan cells)
            : _cells(std::move(cells)), _cellValues(_cells, UnitPrefix(_cells.SourceRows()))
        {
            const auto snapshot = Geom::Cartesian::CartesianSolidSnapshot<dim>::Capture(source, solid);
            const auto routed = snapshot.Routed(_cells, destination);
            _cartesian.emplace(CartesianDerivedTransfer<dim>{source, destination, solid, routed.Replay(destination)});
        }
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
            _cellValues.Copy(source, destination, width);
            Record(name, IndexBounds::Multiply<uint64_t>(_cells.DestinationRows(), IndexBounds::Multiply<uint64_t>(width, sizeof(T), "derived row bytes"), "derived cell bytes"), true);
        }
    };
}
