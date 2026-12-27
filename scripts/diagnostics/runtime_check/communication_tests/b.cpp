extern "C" void MPI_Allreduce(); // clang-format off
void remote() { MPI_Allreduce(); }
struct Guard { Guard(); ~Guard(); };
Guard::Guard() {}
Guard::~Guard() { MPI_Allreduce(); }
void (*registered[])() = {&remote};
