#pragma once
#include "DNDS/Runtime/Array/Array.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include <map>

namespace DNDS::CFV::Detail
{
    /// Detached numeric payloads in destination parent order. Each array is
    /// moved into the final reconstruction owner; there is no retained mirror
    /// of the reconstruction's numeric storage or partition-dependent indices.
    struct ReconstructionMigration
    {
        /// Keep the expected keys and received frame through the common
        /// exchange. Finish validates and retires both before assembly.
        struct Frames;
        std::unique_ptr<Frames> frames;
        std::string signature;
        ReconstructionMigration();
        ~ReconstructionMigration();
        void Finish(DerivedDataTransfer &);
        std::map<std::string, Runtime::Array<real>> values;
        std::map<std::string, Runtime::Array<float>> floats;
        std::optional<ReconstructionInverseDiagnostics> aggregateDiagnostics;
        template <class T>
        Runtime::Array<T> Take(const std::string &name)
        {
            auto &tables = [&]() -> auto &
            { if constexpr (std::is_same_v<T, real>) return values; else return floats; }();
            const auto found = tables.find(name);
            DNDS_check_throw_info(found != tables.end(), "missing migrated reconstruction table: " + name);
            auto result = std::move(found->second);
            tables.erase(found);
            return result;
        }
    };
}
