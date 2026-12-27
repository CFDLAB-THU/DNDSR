#include "Cauchy/Core/PackedSums.hpp"
#include "Cauchy/Core/NumericalReductions.hpp"
#include "DNDS/Runtime/Execution/EagerCopy.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    PackedSums::PackedSums(const NumericalParticipants &participants, R::Device device, std::vector<Slot> slots)
        : _slots(std::move(slots))
    {
        DNDS_check_throw_info(participants.Participates() && !_slots.empty(), "missing sum participant or slots");
        index count = 0;
        for (auto slot : _slots)
        {
            DNDS_check_throw_info(slot.width > 0 && slot.members > 0 &&
                                      slot.width < std::numeric_limits<rowsize>::max() - count,
                                  "invalid sum layout");
            _offsets.push_back(count);
            count += slot.width + 1;
        }
        _result.resize(count);
        const auto layout = R::RowLayout::Dense(1, count);
        R::Array<real> zeros(layout), one(R::RowLayout::Dense(1, 1));
        {
            auto write = zeros.Write();
            std::fill_n(write.BorrowData(0), count, 0.);
            one.Write().View()(0, 0) = 1.;
        }
        _identity = zeros.To(device);
        _one = one.To(device);
        _local = R::Array<real>(layout, device);
        _global = R::Array<real>(layout, device);
        _local.SetName("Cauchy/packedSums/local", DNDS_ALLOCATION_SITE());
        _global.SetName("Cauchy/packedSums/global", DNDS_ALLOCATION_SITE());
        if (auto provider = participants.Provider())
        {
            auto nccl = std::dynamic_pointer_cast<R::NCCLTransferProvider>(provider);
            DNDS_check_throw_info(nccl, "unknown device reduction provider");
            _binding = nccl->BindAllreduce(_local, _global, R::Reduction::Sum);
        }
        else
            _binding = NumericalReductions(participants.Context()).Bind(_local, _global, R::Reduction::Sum);
    }

    void PackedSums::Combine(RankExecution &rank, const std::vector<Contribution> &contributions)
    {
        Pack(rank, contributions);
        Submit(rank);
    }

    void PackedSums::CombineBatch(const R::CommunicationContext &control, PackedSums *table, RankExecution &rank,
                                  const std::vector<Contribution> &contributions, std::exception_ptr failure)
    {
        if (table)
            table->_ready = false;
        control.LocalStage([&]
                           {
            if (failure) std::rethrow_exception(failure);
            if (table) table->Pack(rank, contributions);
            else
            {
                DNDS_check_throw_info(contributions.empty(), "missing sum participant");
            } },
                           "a peer rejected the local sum inputs");
        if (table)
            try
            {
                table->Submit(rank);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("packed sum failed");
                if (!control.ChecksCollectivePreflight())
                    throw;
                failure = std::current_exception();
            }
        // The payload communicator may omit CUDA control-only ranks. Do
        // not let them advance past a rejected numerical observation.
        if (control.ChecksCollectivePreflight())
            control.LocalStage([&]
                               { if (failure) std::rethrow_exception(failure); },
                               "a peer rejected the packed sum");
    }

    void PackedSums::Pack(RankExecution &rank, const std::vector<Contribution> &contributions)
    {
        _ready = false;
        std::vector<bool> present(_slots.size());
        auto &engine = rank.Engine();
        const auto &compute = rank.Compute(), &communication = rank.Communication();
        auto local = _local.Storage();
        R::CopyAsync(engine, compute, _identity.Storage(), local);
        for (const auto &[slot, values, prefix] : contributions)
        {
            const auto width = _slots.at(slot).width;
            const auto n = prefix ? prefix : width;
            DNDS_check_throw_info(n > 0 && n <= width && !present[slot] && values.RowCount() == 1 &&
                                      (prefix ? values.Layout().Width() >= n : values.Layout().Width() == n) && values.GetDevice() == rank.Device(),
                                  "duplicate or incompatible sum contribution");
            present[slot] = true;
            const auto offset = _offsets[slot];
            auto payload = local.Subspan(offset * sizeof(real), n * sizeof(real));
            auto marker = local.Subspan((offset + width) * sizeof(real), sizeof(real));
            R::CopyAsync(engine, compute, values.Storage().Subspan(0, n * sizeof(real)), payload);
            R::CopyAsync(engine, compute, _one.Storage(), marker);
        }
        communication.WaitFor(compute.Record());
    }

    void PackedSums::Submit(RankExecution &rank)
    {
        _binding->Submit(rank.Engine(), rank.Communication()).WaitHost();
        const auto host = _global.GetDevice() == R::Device::Host() ? _global : _global.To(R::Device::Host());
        const auto read = host.Read();
        std::copy_n(read.BorrowData(0), _result.size(), _result.data());
        for (size_t i = 0; i < _slots.size(); ++i)
        {
            const auto marker = _result[_offsets[i] + _slots[i].width];
            DNDS_check_throw_info(marker == 0 || marker == _slots[i].members, "incomplete sum slot membership");
            for (index j = 0; j < _slots[i].width; ++j)
                DNDS_check_throw_info(std::isfinite(_result[_offsets[i] + j]), "nonfinite global sum");
        }
        _ready = true;
    }

    bool PackedSums::Present(size_t slot) const
    {
        DNDS_check_throw_info(_ready, "sum batch has not completed");
        return _result.at(_offsets.at(slot) + _slots.at(slot).width) > 0;
    }

    SpanView<const real> PackedSums::Read(size_t slot) const
    {
        const auto width = _slots.at(slot).width;
        const auto first = _offsets.at(slot);
        DNDS_check_throw_info(_ready && _result[first + width] > 0, "sum slot has no publication");
        return {_result.data() + first, width};
    }
}
