#pragma once

#include "DNDS/MPI/MPI.hpp"
#include <algorithm>
#include <numeric>

namespace DNDS::MPI
{
    /// Local translation only. The caller verifies membership agreement
    /// separately, before posting any subgroup operations.
    inline std::vector<int> ControlRanks(MPI_Comm group, int size, MPI_Comm control)
    {
        std::vector<int> from(size), actual(size);
        std::iota(from.begin(), from.end(), 0);
        MPI_Group a = MPI_GROUP_NULL, b = MPI_GROUP_NULL;
        const int first = MPI_Comm_group(group, &a), second = MPI_Comm_group(control, &b);
        const int status = first == MPI_SUCCESS && second == MPI_SUCCESS
                               ? MPI_Group_translate_ranks(a, size, from.data(), b, actual.data())
                               : MPI_ERR_GROUP;
        if (a != MPI_GROUP_NULL)
            MPI_Group_free(&a);
        if (b != MPI_GROUP_NULL)
            MPI_Group_free(&b);
        DNDS_check_throw_info(status == MPI_SUCCESS &&
                                  std::find(actual.begin(), actual.end(), MPI_UNDEFINED) == actual.end(),
                              "communicator must be a subgroup of the control communicator");
        return actual;
    }
}
