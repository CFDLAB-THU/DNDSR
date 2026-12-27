#include "../../../../src/DNDS/Core/CommunicationAnnotations.hpp" // clang-format off
#include <functional>
using MPI_Comm = int;
using AliasComm = MPI_Comm;
struct TransferOperation {};
struct Holder { TransferOperation pending; };
struct LocalData { int value; };
struct Base { virtual void call(); };
struct EagerEngine { void Synchronize(); };
DNDS_LOCAL_OPERATOR void good(LocalData x) { (void)x; }
DNDS_LOCAL_OPERATOR void communicator(AliasComm comm) { (void)comm; }
DNDS_LOCAL_OPERATOR Holder result() { return {}; }
struct Operator { TransferOperation pending; DNDS_LOCAL_OPERATOR void run() {} };
DNDS_LOCAL_OPERATOR void callbacks(std::function<void()> cb) { cb(); }
DNDS_LOCAL_OPERATOR void lambda() { auto cb = [] {}; cb(); }
DNDS_LOCAL_OPERATOR void dynamic(Base &b) { b.call(); }
DNDS_LOCAL_OPERATOR void drain(EagerEngine &e) { e.Synchronize(); }
struct Temp { Temp(); ~Temp(); };
DNDS_LOCAL_OPERATOR void temporary() { (void)Temp{}; }
struct ncclComm;
using ncclComm_t = ncclComm *;
using CommAlias = ncclComm_t;
struct TransferFuture {};
struct State { TransferFuture future; };
DNDS_LOCAL_OPERATOR void gpu(CommAlias comm, State const &state) { (void)comm; (void)state; }
DNDS_LOCAL_OPERATOR void local_gpu_reduce() {}
struct TransferBatch {};
struct GlobalReductionBinding { void SubmitReady() {} void Wait() {} };
struct TransferBinding { void SubmitReady() {} };
namespace Fake { struct TransferOperation { void WaitDestinationReady() {} }; }
struct ExecutionStream { EagerEngine LockEngine() { return {}; } void RegisterProgress() {} };
namespace DNDS { namespace MPI { void Allgather() {} void Barrier() {} } }
extern "C" int MPI_Comm_rank(int, int *) { return 0; }
extern "C" int MPI_Comm_size(int, int *) { return 0; }
DNDS_LOCAL_OPERATOR void batch(TransferBatch &) {}
DNDS_LOCAL_OPERATOR void reduction(GlobalReductionBinding &r) { r.SubmitReady(); r.Wait(); }
DNDS_LOCAL_OPERATOR void engine_parameter(EagerEngine &) {}
DNDS_LOCAL_OPERATOR void engine_lock(ExecutionStream &s) { (void)s.LockEngine(); s.RegisterProgress(); }
DNDS_LOCAL_OPERATOR void transfer_submit(TransferBinding &b) { b.SubmitReady(); }
DNDS_LOCAL_OPERATOR void mpi_wrappers() { DNDS::MPI::Allgather(); DNDS::MPI::Barrier(); }
DNDS_LOCAL_OPERATOR void rank_queries() { int rank, size; MPI_Comm_rank(0, &rank); MPI_Comm_size(0, &size); }
DNDS_LOCAL_OPERATOR void transfer_wait(Fake::TransferOperation &op) { op.WaitDestinationReady(); }
extern "C" double MPI_Wtime() { return 1; }
extern "C" double MPI_Wtick() { return 0.01; }
DNDS_LOCAL_OPERATOR double local_clock() { return MPI_Wtime() + MPI_Wtick(); }
namespace DNDS::Runtime
{
    struct ExecutionStream {};
    struct TransferGroup {};
    class LocalCompute
    {
        ExecutionStream stream;
        EagerEngine &engine;

    public:
        explicit LocalCompute(EagerEngine &e) : engine(e) {}
        void compute() const {}
        void invalid() const { engine.Synchronize(); }
    };
}
namespace DNDS::Cauchy
{
    struct Domain
    {
        void unmarked_method(Runtime::ExecutionStream &lane) { (void)lane; }
    };
}
DNDS_LOCAL_OPERATOR void restricted_lane(const DNDS::Runtime::LocalCompute &lane) { lane.compute(); }
DNDS_LOCAL_OPERATOR void leaked_lane(const DNDS::Runtime::LocalCompute &lane) { lane.invalid(); }
DNDS_LOCAL_OPERATOR void raw_group(DNDS::Runtime::TransferGroup &group) { (void)group; }
DNDS_LOCAL_OPERATOR void borrow_object(const Temp &t) { const auto &u = t; (void)u; }
DNDS_LOCAL_OPERATOR void own_object() { Temp t; (void)t; }
DNDS_LOCAL_OPERATOR void extend_object() { const Temp &t = Temp{}; (void)t; }
