// clang-format off
#define LOCAL [[clang::annotate("dnds_local_operator")]]
void remote(); // b.cpp
struct Mesh
{
    int rows;
    void prepare() { ++rows; }
    void hidden_post() { remote(); }
};
template<auto Method> void each(Mesh *meshes, int count)
{
    for (int i = 0; i < count; ++i)
        (meshes[i].*Method)();
}
template<auto... Methods> void phases(Mesh *meshes, int count)
{
    (each<Methods>(meshes, count), ...);
}
LOCAL void clean_phases(Mesh *m, int n) { phases<&Mesh::prepare>(m, n); }
LOCAL void leaking_phases(Mesh *m, int n) { phases<&Mesh::prepare, &Mesh::hidden_post>(m, n); }

using Action = void (*)();
extern Action registered[];
LOCAL void dynamic_list(int slot) { registered[slot](); }
template<class F> void apply(F f) { f(); }
LOCAL void pointer_argument() { apply(&remote); }
