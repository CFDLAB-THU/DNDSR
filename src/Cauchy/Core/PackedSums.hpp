#pragma once

#include "Cauchy/Core/NumericalParticipants.hpp"
#include "Cauchy/Core/RankExecution.hpp"
#include <exception>

namespace DNDS::Cauchy
{
    /// One persistent reduction for a decision shared across domain groups.
    /// Slots are indexed by the common domain/stage layout, never by local
    /// membership. An empty owner contributes its zero and a presence flag.
    /// A nonmember contributes zero to both. Source arrays stay on the compute
    /// device until the controller observes the compact sum.
    class PackedSums final
    {
    public:
        struct Slot
        {
            index width;
            index members;
        };
        struct Contribution
        {
            size_t slot;
            const Runtime::Array<real> &values;
            /// Optional compact prefix. The remainder of this slot stays zero.
            index prefix = 0;
        };

    private:
        std::vector<Slot> _slots;
        std::vector<index> _offsets;
        Runtime::Array<real> _identity, _one, _local, _global;
        std::shared_ptr<const Runtime::GlobalReductionBinding> _binding;
        std::vector<real> _result;
        bool _ready = false;
        void Pack(RankExecution &, const std::vector<Contribution> &);
        void Submit(RankExecution &);

    public:
        /// Collective binding on payload ranks. Control-only CUDA ranks skip
        /// this table completely. Host control ranks supply an empty batch.
        PackedSums(const NumericalParticipants &, Runtime::Device, std::vector<Slot>);
        PackedSums(const PackedSums &) = delete;
        PackedSums &operator=(const PackedSums &) = delete;
        /// All independent producers must already be submitted. This is the
        /// common host decision boundary for the complete set of slots.
        void Combine(RankExecution &, const std::vector<Contribution> &);
        /// Admit local producers and packing together. A CUDA control-only
        /// rank supplies a null table and still participates in validation.
        static void CombineBatch(const Runtime::CommunicationContext &, PackedSums *, RankExecution &,
                                 const std::vector<Contribution> &, std::exception_ptr failure = {});
        /// Valid until the next Combine. Reject missing slots and partial
        /// participation independently of zero volume and numerical status.
        bool Present(size_t slot) const;
        SpanView<const real> Read(size_t slot) const;
    };
}
