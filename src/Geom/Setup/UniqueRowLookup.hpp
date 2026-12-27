#pragma once

#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <map>

namespace DNDS::Geom::Setup
{
    // Accumulate only after validating the publication that supplied the rows.
    // Every rank must build the route, including ranks with no local requests.
    class UniqueRowLookup
    {
        std::map<std::pair<int, index>, size_t> _slots;
        std::vector<Runtime::RowRequest> _requests;

    public:
        std::pair<size_t, bool> Add(int owner, index row)
        {
            const auto [it, inserted] = _slots.try_emplace({owner, row}, _requests.size());
            if (inserted)
                _requests.push_back({owner, row, index(it->second)});
            return {it->second, inserted};
        }

        size_t Size() const { return _requests.size(); }

        Runtime::RowTransferPlan Route(const std::shared_ptr<Runtime::CommunicationContext> &context, index owned) const
        {
            return Runtime::RowTransferPlan(context, owned, index(_requests.size()), _requests);
        }
    };
}
