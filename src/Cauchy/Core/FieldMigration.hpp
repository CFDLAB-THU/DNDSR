#pragma once
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"

namespace DNDS::Cauchy
{
    /// Live cell fields preserve physical grouping, row layout and component
    /// meaning. Each payload travels directly from its old owner into its new
    /// owner; all ghost fields are refilled by the destination FV route.
    class FieldMigration
    {
        const FiniteVolume *_destination;
        CFV::DerivedDataTransfer *_transfer;

    public:
        FieldMigration(const FiniteVolume &destination, CFV::DerivedDataTransfer &transfer)
            : _destination(&destination), _transfer(&transfer) {}
        EquationDofs Allocate(const EquationDofs &source) const
        {
            Algebra::DofBundle fields(_destination->Metrics().Space());
            for (index i = 0; i < source.PhysicalFieldNumber(); ++i)
                fields.Add(source.Fields().Name(i), _destination->Metrics().BuildField(source.PhysicalField(i).Owned().Layout()));
            return source.RebindPartition(std::move(fields));
        }
        void Copy(EquationDofs &destination, const EquationDofs &source) const
        {
            source.Validate();
            destination.RequireSchema(source.Schema());
            DNDS_check_throw_info(destination.PhysicalFieldNumber() == source.PhysicalFieldNumber(), "migration changed equation field grouping");
            for (index i = 0; i < source.PhysicalFieldNumber(); ++i)
            {
                auto &target = destination.PhysicalField(i);
                const auto &old = source.PhysicalField(i);
                DNDS_check_throw_info(target.Width() == old.Width() && destination.Fields().Name(i) == source.Fields().Name(i),
                                      "migration changed field width or physical name");
                _transfer->CopyCells(old.Owned(), target.Owned(), old.Width(), source.Fields().Name(i));
                _destination->BindHalo(target).Begin({_destination->Device(), nullptr}).Wait();
            }
        }
        EquationDofs Move(const EquationDofs &source) const
        {
            auto result = Allocate(source);
            Copy(result, source);
            return result;
        }
        Runtime::Array<real> Move(const Runtime::Array<real> &source, const std::string &name) const
        {
            const auto layout = source.Layout().WithRowCount(_destination->Metrics().NumCell());
            Runtime::Array<real> result(layout, _destination->Device());
            _transfer->CopyCells(source, result, layout.Width(), name);
            result.SetName(name, DNDS_ALLOCATION_SITE());
            return result;
        }
    };
}
