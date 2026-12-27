#include "Geom/Unstructured/MeshIdentity.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <random>

namespace DNDS::Geom
{
    namespace
    {
        constexpr size_t nKinds = size_t(EntityKind::NUM_KINDS);
        constexpr size_t uuidLength = 36;
        constexpr size_t packetSize = nKinds + uuidLength;

        struct Identity : Setup::MeshMember
        {
            MeshIdentity &requested;
            const std::map<EntityKind, index> &localOwnedMaxima;
            explicit Identity(MeshIdentityInput &input)
                : MeshMember(input.mpi), requested(input.requested), localOwnedMaxima(input.maxima) {}

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                auto validNamespace = [](const std::string &value)
                {
                    if (value.empty())
                        return true;
                    if (value.size() != 36)
                        return false;
                    for (size_t i = 0; i < value.size(); ++i)
                    {
                        const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
                        if (dash ? value[i] != '-' : !((value[i] >= '0' && value[i] <= '9') || (value[i] >= 'a' && value[i] <= 'f')))
                            return false;
                    }
                    return value != "00000000-0000-0000-0000-000000000000";
                };
                bool valid = validNamespace(requested.meshNamespace) && !localOwnedMaxima.empty();
                int kinds = 0;
                for (const auto &[kind, maximum] : localOwnedMaxima)
                {
                    const bool kindValid = kind >= EntityKind::Cell && kind < EntityKind::NUM_KINDS;
                    valid = valid && kindValid && maximum >= -1;
                    if (kindValid)
                        kinds |= 1 << int(kind);
                }
                for (const auto &[kind, next] : requested.nextIds)
                    valid = valid && localOwnedMaxima.count(kind) && next >= 0;
                DNDS_check_throw_info(valid, "invalid mesh namespace or persistent-ID high-water metadata");
                std::string signature = requested.meshNamespace;
                for (const auto &[kind, next] : requested.nextIds)
                    signature += ":" + std::to_string(int(kind)) + ":" + std::to_string(next);
                return signature + "/kinds/" + std::to_string(kinds);
            }

            DNDS_LOCAL_OPERATOR void Prepare(index *packet)
            {
                for (const auto &[kind, maximum] : localOwnedMaxima)
                    packet[size_t(kind)] = maximum;
                if (mpi.rank == 0)
                {
                    if (requested.meshNamespace.empty())
                    {
                        std::random_device random;
                        unsigned char bytes[16];
                        for (auto &byte : bytes)
                            byte = static_cast<unsigned char>(random());
                        bytes[6] = (bytes[6] & 0x0fU) | 0x40U;
                        bytes[8] = (bytes[8] & 0x3fU) | 0x80U;
                        const char digits[] = "0123456789abcdef";
                        for (size_t i = 0; i < 16; ++i)
                        {
                            if (i == 4 || i == 6 || i == 8 || i == 10)
                                requested.meshNamespace.push_back('-');
                            requested.meshNamespace.push_back(digits[bytes[i] >> 4]);
                            requested.meshNamespace.push_back(digits[bytes[i] & 15]);
                        }
                    }
                    std::copy(requested.meshNamespace.begin(), requested.meshNamespace.end(), packet + nKinds);
                }
            }

            DNDS_LOCAL_OPERATOR void Complete(const index *packet)
            {
                requested.meshNamespace.assign(packet + nKinds, packet + packetSize);
                for (const auto &[kind, unused] : localOwnedMaxima)
                {
                    const index globalMaximum = packet[size_t(kind)];
                    DNDS_check_throw_info(globalMaximum < std::numeric_limits<index>::max(),
                                          "persistent ID leaves no representable next-ID high-water mark");
                    const index required = globalMaximum + 1;
                    auto supplied = requested.nextIds.find(kind);
                    DNDS_check_throw_info(supplied == requested.nextIds.end() || supplied->second >= required,
                                          "persistent-ID high-water mark would reuse an existing ID");
                    requested.nextIds[kind] = supplied == requested.nextIds.end() ? required : supplied->second;
                }
            }
        };
    }

    std::vector<MeshIdentity> PrepareMeshIdentities(const MPIInfo &control,
                                                    std::vector<std::optional<MeshIdentityInput>> inputs)
    {
        Setup::MeshGroup<Identity> batch(control, nullptr, inputs);
        std::vector<index> values;
        std::vector<MeshIdentity> result;
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(inputs.size() <= size_t(INT_MAX) / packetSize, "mesh identity batch too large");
            result.resize(inputs.size());
            values.assign(inputs.size() * packetSize, -1);
            for (Identity &mesh : batch.members)
                mesh.Prepare(values.data() + mesh.slot * packetSize); });
        if (!values.empty())
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<index>{values.data(), values.size()}, control.comm);
        MPI::LocalStage(control, [&]
                        {
            for (Identity &mesh : batch.members)
            {
                mesh.Complete(values.data() + mesh.slot * packetSize);
                result[mesh.slot] = std::move(mesh.requested);
            } });
        return result;
    }

    MeshIdentity PrepareMeshIdentity(const MPIInfo &mpi, MeshIdentity requested,
                                     const std::map<EntityKind, index> &localOwnedMaxima)
    {
        std::vector<std::optional<MeshIdentityInput>> inputs(1);
        inputs[0].emplace(MeshIdentityInput{mpi, std::move(requested), localOwnedMaxima});
        auto identities = PrepareMeshIdentities(mpi, std::move(inputs));
        return std::move(identities.front());
    }
}
