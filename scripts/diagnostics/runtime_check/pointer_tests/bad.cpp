#include "types.hpp"
struct Layout
{
    Rows output;
    static Indices *offsets;
    std::optional<Rows> hidden;
    std::array<Values *, 3> gradients;
    std::vector<int *> buffers;
    std::tuple<int, Rows> arguments;
    void *opaque;
    Callback callback;
    const double *fixed[2];
};
Rows Read(Indices *indices, Rows const &rows, int *, Callback callback);
void Raw(int data[4]);
[[clang::annotate("dnds_raw_pointer:buffer: ")]]
char *EmptyReason();
[[clang::annotate("dnds_raw_pointer:everything:unreviewed")]]
char *WrongCategory();
[[clang::annotate("dnds_raw_pointer:abi:provider allocation")]]
char *OnlyResult(char *unreviewed);

template <class T>
struct Unused
{
    Borrow<R::Array<T>> sink;
    std::optional<Borrow<std::vector<T>>> vectors;
    T *Get(const T *input)
    {
        struct Inside
        {
            std::vector<T> *field;
        };
        T *scratch = nullptr;
        return scratch;
    }
};

template <class T>
T Identity(T value)
{
    return value;
}
auto instantiate = Identity<Rows>(nullptr);

void Outer()
{
    const auto lambda = [](Rows input) -> Rows
    { return input; };
    auto *pointer = lambda(nullptr);
    (void)pointer;
}
