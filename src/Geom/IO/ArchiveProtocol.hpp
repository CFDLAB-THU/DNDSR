#pragma once

#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <nlohmann/json.hpp>

namespace DNDS::Geom::ArchiveProtocol
{
    template <class F>
    void Local(const MPIInfo &mpi, F &&action)
    {
        MPI::LocalStage(mpi, std::forward<F>(action), "mesh archive validation failed on another rank");
    }
    template <class F>
    void IO(const MPIInfo &mpi, const Serializer::SerializerBaseSSP &serializer, F &&action)
    {
        if (serializer->IsPerRank())
            Local(mpi, std::forward<F>(action));
        else
            action(); // Collective HDF5 owns its error/communication protocol.
    }
    inline void Arguments(const MPIInfo &mpi, const Serializer::SerializerBaseSSP &serializer, const std::string &name)
    {
        Local(mpi, [&]
              {
            DNDS_check_throw_info(serializer && !name.empty(), "archive needs a serializer and group name");
            if (!serializer->IsPerRank())
            {
                const auto other = serializer->getMPI();
                int relation = MPI_UNEQUAL;
                DNDS_check_throw_info(other.comm != MPI_COMM_NULL, "archive serializer has no communicator");
                MPI_Comm_compare(mpi.comm, other.comm, &relation);
                DNDS_check_throw_info((relation == MPI_IDENT || relation == MPI_CONGRUENT) &&
                    other.rank == mpi.rank && other.size == mpi.size, "archive communicator differs");
            } });
        Runtime::Detail::IOAgree(name, mpi, false);
        Runtime::Detail::IOAgree(serializer->IsPerRank() ? "rank" : "collective", mpi, false);
    }
    inline uint64_t Integer(const nlohmann::json &value, uint64_t maximum)
    {
        DNDS_check_throw_info(value.is_number_integer() &&
                                  (value.is_number_unsigned() || value.get<int64_t>() >= 0),
                              "invalid archive unsigned integer");
        const auto result = value.get<uint64_t>();
        DNDS_check_throw_info(result <= maximum, "archive integer out of range");
        return result;
    }
    template <class T>
    Runtime::Array<T> ReadRows(const MPIInfo &mpi, const Serializer::SerializerBaseSSP &serializer,
                               const std::string &name, Serializer::ArrayGlobalOffset partition, size_t width)
    {
        std::optional<Runtime::Array<T>> result;
        IO(mpi, serializer, [&]
           { result.emplace(Runtime::ReadArray<T>(serializer, name, mpi, partition)); });
        Local(mpi, [&]
              { DNDS_check_throw_info(!result->Layout().IsVariable() && result->Layout().Width() == index(width),
                                      "archive row width differs"); });
        return std::move(*result);
    }
}
