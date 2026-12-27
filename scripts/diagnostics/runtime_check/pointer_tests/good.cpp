#include "types.hpp"
extern "C" void Consume(int *handle, Callback callback);
extern "C"
{
    struct CRecord
    {
        void *opaque;
    };
}
struct Table
{
    const Values &required;
    std::optional<std::reference_wrapper<const Indices>> optional;
    std::unique_ptr<Values> owned;
    std::shared_ptr<const Values> shared;
    [[clang::annotate("dnds_raw_pointer:buffer:points into pinned staging through completion")]]
    double *data;
    [[clang::annotate("dnds_raw_pointer:abi:signature required by the C library")]]
    Callback callback;
};
[[clang::annotate("dnds_raw_pointer:low-level:implementing the buffer view")]]
const int *Begin(const Indices &owner);
void CallbackAPI([[clang::annotate("dnds_raw_pointer:abi:called by the C library")]] void *user);
extern "C" double *externalState;
extern std::function<const Values &(const Indices &)> borrowByReference;
