// clang-format off
extern "C" void MPI_Allreduce();
inline int system_local(int value) { return value + 1; }
inline void system_post() { MPI_Allreduce(); }
void system_incomplete();
