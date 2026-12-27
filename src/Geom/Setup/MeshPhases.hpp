#pragma once

#include "DNDS/MPI/CollectiveStage.hpp"
#include <type_traits>

namespace DNDS::Geom::Setup
{
    /// A fixed dependency in a distributed builder. Prepare and Complete
    /// designate rank-local mesh methods. The phase's provider knows the
    /// protocol. Its Submit(batch) initiates all ready communications and
    /// returns a pending round with an explicit Wait(). The driver never
    /// inspects individual rows, request types or matching tags.
    /// The methods are bound at instantiation so Clang sees direct targets.
    /// The controller owns the matching order, including nonmember slots.
    template <auto Prepare, class Provider, auto Complete = nullptr>
    struct MeshPhase
    {
    private:
        // Invoke inherited phases on the declaring subobject explicitly.
        // GCC can otherwise diagnose the implicit member-pointer adjustment
        // as type punning when optimizing a derived mesh lane.
        template <class Member, class Owner>
        static Owner &Receiver(Member Owner::*);

    public:
        template <class Batch, class... Args>
        static void Run(Batch &batch, const Args &...args)
        {
            MPI::LocalStage(batch.control, [&]
                            {
                for (const auto mesh : batch.members)
                    (static_cast<decltype(Receiver(Prepare))>(mesh.get()).*Prepare)(args...); });
            // No early return for an empty local membership. Other ranks
            // can still need this rank in a joint provider or agreement.
            auto pending = Provider::Submit(batch);
            pending.Wait();
            if constexpr (!std::is_same_v<decltype(Complete), std::nullptr_t>)
                MPI::LocalStage(batch.control, [&]
                                {
                    for (const auto mesh : batch.members)
                        (static_cast<decltype(Receiver(Complete))>(mesh.get()).*Complete)(args...); });
        }
    };

    /// Phase-major traversal. Members are locally participating meshes in
    /// canonical slot order, including members that currently own zero rows.
    /// The same schedule drives a blocking caller with one participating mesh.
    template <class... Phases, class Batch, class... Args>
    void RunMeshPhases(Batch &batch, const Args &...args)
    {
        (Phases::Run(batch, args...), ...);
    }
}
