// clang-format off
extern "C" void MPI_Iallreduce();
void remote(); // b.cpp
namespace Setup
{
template <class Action>
void PrepareGroups(Action action)
{
    for (int domain = 0; domain != 2; ++domain)
        action(domain);
    remote(); // one legitimate post-loop agreement
}
void local(int) {}
void wall_provider(int) { remote(); }
void setup()
{
    PrepareGroups([](int slot) { local(slot); });
    PrepareGroups([](int) { MPI_Iallreduce(); });
#ifdef BLOCKING_PROVIDER
    PrepareGroups([](int slot) { wall_provider(slot); });
#endif
}
}
