#include "../../../../src/DNDS/Core/CommunicationAnnotations.hpp" // clang-format off
extern "C" void MPI_Comm_create_group() {}
extern "C" void MPI_Comm_idup() {}
extern "C" void MPI_Test(int *, int *, int *) {}
extern "C" void MPI_Testall(int, int *, int *, int *) {}
namespace DNDS::Runtime
{
    struct StreamEvent { void WaitHost() const {} bool Ready() const { return true; } };
    struct LocalCompute
    {
        struct Prefix { StreamEvent event; void WaitHost() const { event.WaitHost(); } };
    };
    struct TransferOperation
    {
        bool Test() { return true; }
        void WaitDestinationReady() {}
        StreamEvent CompletionEvent() { return {}; }
    };
    struct GlobalReductionBinding { StreamEvent Submit() { return {}; } };
}
using namespace DNDS::Runtime;
void create_communicators() { for (int i = 0; i < 2; ++i) MPI_Comm_create_group(); }
void retry()
{
    int flag = 0;
    while (!flag) MPI_Testall(1, nullptr, &flag, nullptr);
}
void prepare() { for (int i = 0; i < 2; ++i) retry(); }
void progress(StreamEvent event, TransferOperation &operation)
{
    int flag = 0;
    for (int i = 0; i < 2; ++i)
    {
        MPI_Comm_idup();
        MPI_Test(nullptr, &flag, nullptr);
        operation.Test();
        event.WaitHost();
    }
}
void observe(TransferOperation &operation, GlobalReductionBinding &binding)
{
    operation.WaitDestinationReady();
    operation.CompletionEvent().WaitHost();
    binding.Submit().WaitHost();
    while (!operation.Test()) {}
}
void probe_all(StreamEvent event)
{
    int flag = 0;
    MPI_Test(nullptr, &flag, nullptr);
    event.WaitHost();
    retry();
}
void visit(StreamEvent event) { for (int i = 0; i < 2; ++i) probe_all(event); }
DNDS_LOCAL_OPERATOR void local_fence(const LocalCompute::Prefix &prefix) { prefix.WaitHost(); }
DNDS_LOCAL_OPERATOR void unchecked(StreamEvent event) { event.WaitHost(); }
DNDS_LOCAL_OPERATOR void local_poll() { int flag = 0; MPI_Test(nullptr, &flag, nullptr); }
DNDS_LOCAL_OPERATOR void distributed_join() { GlobalReductionBinding{}.Submit().WaitHost(); }
void independent_flags(bool stop)
{
    int other = 0;
    do { MPI_Test(nullptr, &other, nullptr); } while (!stop);
    // A deferred body must not inherit the outer loop condition.
    while (!other)
    {
        auto callback = [&] { MPI_Test(nullptr, &other, nullptr); };
        break;
    }
}
void saved_events(TransferOperation &operation, GlobalReductionBinding &binding)
{
    auto sum = binding.Submit();
    auto destination = operation.CompletionEvent();
    sum.WaitHost();
    while (!destination.Ready()) {}
    auto reused = binding.Submit();
    reused = StreamEvent{};
    reused.WaitHost();
}
void inside_callback()
{
    auto local = [] { for (int i = 0; i < 2; ++i) retry(); };
    local();
}
