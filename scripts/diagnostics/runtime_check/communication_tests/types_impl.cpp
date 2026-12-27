extern "C" void MPI_Allreduce(); // clang-format off
struct Temp { Temp(); ~Temp(); };
Temp::Temp() {}
Temp::~Temp() { MPI_Allreduce(); }
struct Base { virtual void call(); };
void Base::call() {}
struct EagerEngine { void Synchronize(); };
void EagerEngine::Synchronize() {}
