#pragma once

#include "RecordBatch.hpp"

namespace DNDS::Geom::Setup
{
    /// Ordered small descriptors for a single preparation phase. Keep exact
    /// scalar bits and length-prefixed variable fields so different body
    /// boundaries cannot yield the same record. Never append mesh rows.
    class ControlRecord
    {
        std::string _bytes;

    public:
        void Append(uint64_t word)
        {
            for (unsigned shift = 0; shift < 64; shift += 8)
                _bytes.push_back(static_cast<char>((word >> shift) & 0xff));
        }
        template <size_t width>
        void Append(const std::array<uint64_t, width> &fields)
        {
            for (auto field : fields)
                Append(field);
        }
        void Append(const std::string &field)
        {
            Append(field.size());
            _bytes.append(field);
        }
        void Agree(const std::shared_ptr<Runtime::CommunicationContext> &context) const
        {
            AgreeControl(context, _bytes);
        }
    };
}
