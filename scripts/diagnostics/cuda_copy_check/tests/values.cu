// A device-only fixture requiring no CUDA SDK or GPU.
// Keep each expected diagnostic on the same line as its test label.
// clang-format off
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __grid_constant__ __attribute__((annotate("grid_constant")))

struct View
{
    double *data;
    double fields[15];
    __device__ double &operator()(int i) const { return data[i]; }
};
struct Packet
{
    View view;
};
struct Derived : View
{
    View saved;
    __device__ explicit Derived(const View &v) : View(v), saved(v) {} // base-member
};
struct Borrowed
{
    const View &view;
};

__device__ View Project(const Packet &packet) { return packet.view; } // return-copy
__device__ const View &Peek(const Packet &packet) { return packet.view; }
__device__ View Fresh() { return View{}; } // return-fresh
__device__ View Named()
{
    View r{};
    r.fields[0] = 1;
    return r; // return-named
}
__device__ void Consume(View value) { value(0) = 1; } // consume-declaration
__device__ void Change(View value) { value.fields[0] = 2; }
__device__ void Read(const View &) {}
__device__ void Unreachable(const View &v) { Consume(v); }
void HostOnly(const View &v) { auto unused = v; }

template <bool Enabled>
__device__ void Helper(const Packet &q)
{
    if constexpr (Enabled)
        Consume(q.view); // enabled-only
    else
        Read(q.view);
}

__global__ void Example(const __grid_constant__ Packet input, Packet other) // parameters
{
    auto local = input.view; // local
    const auto &alias = input.view;
    const auto lost = Peek(input); // lost-reference
    auto fresh = Fresh();
    auto projected = Project(input);
    auto named = Named();
    auto mutated = input.view; // mutable
    mutated.fields[2] = 0;
    local(0) = 1;
    Read(alias);
    Read(other.view);
    Derived derived(input.view);
    Packet packed{input.view}; // field
    Borrowed borrowed{input.view};
    auto callback = [local]() { Read(local); }; // capture
    callback();
    local = other.view; // assignment
    Consume(input.view); // argument
    Change(input.view); // changed-argument
    Consume(Fresh()); // temporary-argument
    for (int i = 0; i < 2; ++i)
        Consume(input.view); // repeated
    Helper<true>(input);
}
__global__ void Alternate(Packet input) // alternate-parameter
{
    Helper<false>(input);
    Consume(input.view); // alternate
}

#define __shared__ __attribute__((shared))
using Wide = double __attribute__((ext_vector_type(4)));
extern __device__ void __pipeline_memcpy_async(void *, const void *, unsigned);

__global__ void Stage(const View *input, const Wide *words, Wide *output, View *sink)
{
    __shared__ View slots[8];
    __shared__ Wide staging[8];
    auto *tile = slots + 1;
    slots[0] = input[0];
    tile[0] = input[1];
    View &sharedAlias = slots[2];
    sharedAlias = input[2];
    __pipeline_memcpy_async(&slots[3], &input[3], sizeof(View));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(0), "l"(input));
    Wide word = words[0];
    staging[0] = word;
    output[0] = words[1];
    sink[0] = input[0];
    View actual = input[4]; // private
    Read(actual);
}
// clang-format on
