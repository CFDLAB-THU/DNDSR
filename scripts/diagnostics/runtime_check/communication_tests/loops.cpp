// clang-format off
extern "C" void MPI_Iallreduce();
extern "C" void MPI_Wait();
void remote(); // blocking reduction in b.cpp
struct Slot
{
    void produce() {}
    void exchange() { remote(); }
};
void visit_domains(Slot (&slots)[2])
{
    for (auto &slot : slots) slot.exchange();
    for (int i = 0; i < 2; ++i) MPI_Iallreduce();
    MPI_Wait();
}
void visit_passes(Slot &slot, unsigned count)
{
    while (count--) slot.exchange();
}
void visit_local(Slot &slot, unsigned count)
{
    do { slot.produce(); } while (count--);
}
