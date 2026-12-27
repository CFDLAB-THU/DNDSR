#include "types.hpp"
namespace API
{
    extern Rows published;
    thread_local Callback worker;
    std::function<void(Rows)> argument;
    std::function<Indices *()> result;
    struct Plan
    {
#include "exposed.inc"
        using CallbackSlot = std::optional<std::function<Rows()>>;
        CallbackSlot nested;
        std::function<void(int *)> raw;
    };
    template <class T>
    struct Request
    {
        R::Array<T> *source;
        T opaque;
    };
    Request<int> scalar;
    Request<Rows> alias;
}
