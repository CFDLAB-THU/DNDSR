#pragma once

#include "DNDS/Runtime/Storage/Buffer.hpp"
#include <utility>

namespace DNDS::Cauchy::Detail
{
    /// Hold an immediate read while examining storage identity, shape and
    /// version. Writer conflicts must still be detected, including a writer
    /// whose version has not advanced yet. No view escapes and no operation
    /// reads the payload, so completion requires no device work or fence.
    template <class Lease>
    class PublicationPin
    {
        Lease _read;

    public:
        PublicationPin(Lease read, const Runtime::Completion &unused) : _read(std::move(read))
        {
            _read.Complete(unused);
        }
    };
}
