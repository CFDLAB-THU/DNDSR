// clang-format off
extern "C" void MPI_Iallreduce();
void remote(); // b.cpp
namespace Setup {
void tree() { remote(); }
void volume() { remote(); }
void split_batches()
{
    tree();
    MPI_Iallreduce();
    volume();
    tree();
}
void other_split_batches() { remote(); }
[[clang::annotate("dnds_local_operator")]] void local_only() {}
void hidden_join() { remote(); }
void submit_and_return()
{
    tree();
    MPI_Iallreduce();
    local_only();
}
void submit_and_block()
{
    tree();
    MPI_Iallreduce();
    hidden_join();
}
void serialized()
{
    MPI_Iallreduce();
    hidden_join();
    volume();
    tree();
}
}
