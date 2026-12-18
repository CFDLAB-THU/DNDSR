// Compile only. Each expected diagnostic is checked at its original line.
// Never run these intentionally invalid examples.
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"
#include "DNDS/Runtime/Execution/KernelViews.hpp"
#include <utility>

namespace R = DNDS::Runtime;
using Array = R::Array<double>;
using View = R::ArrayView<const double>;
using Values = std::vector<double>;
using Span = DNDS::SpanView<const double>;
using Row = R::RowSpan<const double>;
using Engine = R::EagerEngine;

void Consume(double);
constexpr auto Work = [](R::ExecutionContext, auto) {};

using Publication = R::MetadataBuffer<double>;
void SaveCopy(const Publication &);

const double *ReturnLocalMetadata(const Values &values)
{
    Publication owner(values);
    auto copy = owner;
    auto projected = copy.HostView();
    return projected.data(); // expect metadata-lifetime
}

Span ReturnGeneratedMetadata()
{
    auto owner = Publication::Generate(2, [](auto)
                                       { return 1.; });
    return owner.HostView(); // expect metadata-lifetime
}

const double &ReturnCopiedMetadata(const Publication &original)
{
    auto local = original.CopyTo(R::Device::Host(), R::ExecutionContext::Host());
    return local.back(); // expect metadata-lifetime
}

void LastMetadataPin(const Values &values)
{
    const double *escaped = nullptr;
    {
        Publication local(values);
        escaped = local.begin();
    }
    Consume(*escaped); // expect metadata-lifetime
    Publication first(values);
    auto pin = first;
    auto view = first.HostView();
    auto moved = std::move(first);
    pin = Publication{};
    Consume(view[0]);
    pin = std::move(moved);
    Consume(view[0]);
    pin = Publication(values);
    Consume(view[0]); // expect metadata-lifetime
    const auto &item = pin[0];
    auto scalar = pin[0];
    auto p = pin.data();
    pin = Publication{};
    p = nullptr;
    Consume(scalar);
    Consume(item); // expect metadata-lifetime
}

Span KeepMetadata(const Publication &input)
{
    auto local = input;
    return local.HostView();
}

void IndirectMetadataOwners(const Values &values)
{
    Publication a(values);
    const auto *p = a.data();
    auto lease = a.Read();
    a = Publication{};
    Consume(*p);
    Publication b(values);
    auto copy = b.HostView();
    SaveCopy(b);
    b = Publication{};
    Consume(copy[0]);
    Publication c(values);
    auto keep = [c]
    { return c.size(); };
    auto view = c.HostView();
    c = Publication{};
    Consume(view[0]);
    Publication d(values);
    auto q = d.data();
    auto renamed = [pin = d]
    { return pin.size(); };
    d = Publication{};
    Consume(*q);
}

void Backing(const Array &a, const Values &values)
{
    auto iter = a.Read().View()[0].begin();                           // expect temporary-borrow
    auto first = a.Read().View()[0].cbegin();                         // expect temporary-borrow
    auto last = a.Read().View()[0].cend();                            // expect temporary-borrow
    auto erased = a.Read().View<R::TableRows>().DynamicView();        // expect temporary-borrow
    auto sub = Span(Values{0}.data(), 1).Subspan(0, 1);               // expect temporary-borrow
    auto data = Span(Values{0}.data(), 1).data();                     // expect temporary-borrow
    auto it = Row(Values{0}.data(), 1).begin();                       // expect temporary-borrow
    auto table = R::ProjectKernelView<R::TableRows>(a.Read().View()); // expect temporary-borrow
    using Metadata = R::MetadataBuffer<double>;
    auto expired = Metadata(values).HostView(); // expect temporary-borrow
    auto publication = Metadata(values);
    auto pinned = Metadata(publication).HostView();
    const auto &extended = Values{1, 2};
    for (double x : Values{2, 3})
        Consume(x);
    auto read = a.Read();
    auto kept = read.BorrowRow(0).begin();
    auto valid = Span(values.data(), Values{0}.size()).data();
    auto alias = Array(a).Read();
    Consume(a.Read().View()(0, 0));
    Consume(Span(Values{0}.data(), 1)[0]);
}

void Invalidations(Array &a, const Array &b, const R::ArrayPair<double> &pair, R::Buffer &buffer)
{
    auto read = a.Read();
    auto held = b.Read();
    auto copy = read.View();
    auto projected = copy[0];
    const auto *p = projected.data();
    auto valid = held.View();
    read.Wait();
    (void)read.Active();
    (void)read.View(); // expect expired-lease
    Consume(valid(0, 0));
    Consume(copy(0, 0));   // expect expired-borrow
    Consume(projected[0]); // expect expired-borrow
    Consume(*p);           // expect expired-borrow
    copy = held.View();
    Consume(copy(0, 0));
    auto moved = std::move(held);
    (void)held.BorrowRow(0); // expect expired-lease
    Consume(valid(0, 0));
    moved.Wait();
    Consume(copy(0, 0)); // expect expired-borrow

    auto batch = pair.ReadCombined();
    auto row = batch.BorrowRow(0);
    batch.Wait();
    Consume(row[0]); // expect expired-borrow

    auto buf = buffer.Read();
    auto flat = buf.BorrowData<double>();
    buf.CancelUnmodified();
    Consume(flat[0]); // expect expired-borrow
    auto write = a.Write();
    auto raw = write.BorrowData();
    write.Fail();
    Consume(*raw); // expect expired-borrow
    auto replacement = a.Read();
    auto prior = replacement.View();
    replacement = b.Read();
    (void)replacement.View();
    Consume(prior(0, 0)); // expect expired-borrow

    View escaped{};
    {
        auto local = a.Read();
        escaped = local.View();
    }
    Consume(escaped(0, 0)); // expect expired-borrow
}

void AccessAliases(const Array &a, R::Completion done)
{
    auto lease = a.Read();
    auto &alias = lease;
    auto view = alias.View();
    lease.Complete(std::move(done));
    // Registering completion alone does not drop the pin.
    alias.Wait();
    Consume(view(0, 0)); // expect expired-borrow
}

void LaneOrder(Engine &engine, Array &a, const Array &b)
{
    auto p = engine.CreateCPUStream();
    auto q = engine.CreateCPUStream();
    auto alias = a;
    auto stream = p;
    R::SubmitArrays(engine, stream, Work, R::Write(a));
    R::SubmitArrays(engine, p, Work, R::Read(a));
    R::SubmitArrays(engine, q, Work, R::Read(alias)); // expect eager-order
    engine.Synchronize();

    R::SubmitArrays(engine, p, Work, R::Read(a));
    R::SubmitArrays(engine, q, Work, R::Read(a));
    R::SubmitArrays(engine, q, Work, R::WriteAs<R::TableRows>(a)); // expect eager-order
    engine.Synchronize();

    auto old = p.Record();
    R::SubmitArrays(engine, p, Work, R::Write(a));
    q.WaitFor(old);
    R::SubmitArrays(engine, q, Work, R::WithOrderedHandoff(R::ReadWrite(a))); // expect eager-order
    engine.Synchronize();

    R::SubmitArrays(engine, p, Work, R::Read(a));
    R::SubmitArrays(engine, q, Work, R::Read(a));
    auto fan = engine.CreateCPUStream();
    fan.WaitFor(p.Record());
    R::SubmitArrays(engine, fan, Work, R::Write(a)); // expect eager-order
    engine.Synchronize();

    R::SubmitArrays(engine, p, Work, R::Write(a));
    auto ready = p.Record();
    q.WaitFor(ready);
    R::SubmitArrays(engine, q, Work, R::Read(a));
    auto r = engine.CreateCPUStream();
    r.WaitFor(q.Record());
    R::SubmitArrays(engine, r, Work, R::ReadWrite(a));
    r.Record().WaitHost();
    R::SubmitArrays(engine, p, Work, R::Write(a));
    R::SubmitArrays(engine, q, Work, R::Read(b));
    a.Reset(R::RowLayout::Dense(1, 1));
    R::SubmitArrays(engine, q, Work, R::Read(a));
    engine.Synchronize();
}

void NativeLanes(Engine &engine, Array &a)
{
    auto p = engine.CreateStream(std::make_shared<R::CUDALauncher>(0));
    auto q = engine.CreateStream(std::make_shared<R::CUDALauncher>(0));
    R::SubmitArrays(engine, p, Work, R::Write(a));
    R::SubmitArrays(engine, q, Work, R::Read(a)); // expect eager-order
    engine.Synchronize();
}

void ReassignedLane(Engine &engine, Array &a)
{
    auto p = engine.CreateCPUStream();
    auto copy = p;
    R::SubmitArrays(engine, p, Work, R::Write(a));
    p = engine.CreateCPUStream();
    R::SubmitArrays(engine, copy, Work, R::Read(a));
    R::SubmitArrays(engine, p, Work, R::Read(a)); // expect eager-order
    engine.Synchronize();
    p = copy;
    R::SubmitArrays(engine, copy, Work, R::Write(a));
    R::SubmitArrays(engine, p, Work, R::Read(a));
    engine.Synchronize();
}

void Inline(const Array &a, Array &b)
{
    Engine engine(0);
    auto x = engine.CreateCPUStream();
    auto y = engine.CreateCPUStream();
    R::SubmitArrays(engine, x, Work, R::Write(b));
    R::SubmitArrays(engine, y, Work, R::Read(b));
    auto lease = a.Read();
    engine.Submit(x, [v = lease.View()](auto)
                  { Consume(v(0, 0)); });
    lease.Wait();
}

void Destruction(const Array &a)
{
    auto lease = a.Read();
    Engine engine(2);
    auto lane = engine.CreateCPUStream();
    engine.Submit(lane, [v = lease.View()](auto)
                  { Consume(v(0, 0)); });
    // The owning engine drains before the lease is destroyed.
}

void Capture(Engine &engine, Array &a, Array &b)
{
    auto p = engine.CreateCPUStream();
    auto q = engine.CreateCPUStream();
    auto read = a.Read();
    auto v = read.View();
    engine.Submit(p, [v](auto) // expect eager-borrow
                  { Consume(v(0, 0)); });
    q.WaitFor(p.Record());
    read.Wait();
    engine.Synchronize();
    {
        auto local = a.Read();
        R::SubmitArrays(engine, p, [v = local.View()](auto, auto) // expect eager-borrow
                        { Consume(v(0, 0)); }, R::Read(b));
    }
    engine.Synchronize();
    engine.Submit(p, [x = a.Read().View()](auto) // expect eager-borrow
                  { Consume(x(0, 0)); });
    auto retained = a.Read();
    engine.Submit(p, [v = retained.View()](auto)
                  { Consume(v(0, 0)); });
    p.Record().WaitHost();
    retained.Wait();
    auto later = a.Read();
    auto kept = later.View();
    R::SubmitArrays(engine, p, [kept](auto, auto)
                    { Consume(kept(0, 0)); }, R::Read(b));
    engine.Synchronize();
    later.Wait();
    auto pinned = std::make_shared<Array::ReadLease>(a.Read());
    engine.Submit(p, [pinned, x = pinned->View()](auto)
                  { Consume(x(0, 0)); });
    engine.Synchronize();
    auto last = a.Read();
    auto old = p.Record();
    engine.Submit(p, [v = last.View()](auto) // expect eager-borrow
                  { Consume(v(0, 0)); });
    old.WaitHost();
    last.Wait();
    engine.Synchronize();
}

void Publishing(Engine &engine, const Array &a)
{
    auto p = engine.CreateCPUStream();
    View external{};
    const double *raw = nullptr;
    double value = 0;
    R::SubmitArrays(engine, p, [&](R::ExecutionContext, View view)
                    {
        external = view; // expect eager-escape
        raw = view.data; // expect eager-escape
        value = view(0, 0);
        View copy = view;
        copy = view; }, R::Read(a));
    R::SubmitArrays(engine, p, [&](auto, auto view)
                    {
        raw = view.data; // expect eager-escape
        value = view(0, 0); }, R::Read(a));
    using In = R::ArrayOperand<double, false>;
    using Out = R::ArrayOperand<double, true>;
    R::SubmitArrayBatch(engine, p, [&](auto, DNDS::SpanView<const View> inputs, auto)
                        {
        external = inputs[0]; // expect eager-escape
        value = inputs[0](0, 0); }, std::vector<In>{R::Read(a)}, std::vector<Out>{});
    engine.Synchronize();
}

void CaptureKinds(Engine &engine, const Array &a)
{
    auto stream = engine.CreateCPUStream();
    auto lease = a.Read();
    const double &value = lease.BorrowElement(0, 0);
    engine.Submit(stream, [value](auto)
                  { Consume(value); });
    engine.Submit(stream, [&value](auto) // expect eager-borrow
                  { Consume(value); });
    engine.Submit(stream, [&lease](auto) // expect eager-borrow
                  { Consume(lease.View()(0, 0)); });
    auto transferred = std::move(lease);
    transferred.Wait();
    engine.Synchronize();

    auto live = a.Read();
    auto view = live.View();
    engine.Submit(stream, [view](auto)
                  { Consume(view(0, 0)); });
    auto moved = std::move(live);
    engine.Submit(stream, [&moved](auto)
                  { Consume(moved.View()(0, 0)); });
    engine.Synchronize();
    moved.Wait();
}

void Released(Engine &engine, Array &a)
{
    auto p = engine.CreateCPUStream();
    auto alias = a;
    R::SubmitArrays(engine, p, Work, R::Read(a));
    engine.ReleaseOn(std::move(a), p);
    (void)a.IsValid();
    (void)a.SharedStorage();
    (void)alias.Read();
    (void)a.Read();                               // expect released-array
    R::SubmitArrays(engine, p, Work, R::Read(a)); // expect released-array
    a.Reset(R::RowLayout::Dense(1, 1));
    (void)a.Read();
    engine.ReleaseOn(std::move(a), p);
    a = alias;
    (void)a.Read();
    engine.Synchronize();
    a.ReleaseOn(p.Context());
    (void)a.RowCount(); // expect released-array
}

struct Unrelated
{
    View ViewOf() const;
    void Wait();
};

void Branches(bool flag, Unrelated &other, const Array &a)
{
    auto r = a.Read();
    auto view = r.View();
    auto v = other.ViewOf();
    other.Wait();
    if (flag)
        r.Wait();
    else
        Consume(view(0, 0));
    if (false)
        Consume(a.Read().View()(0, 0));
    Consume(v(0, 0));
}

Row ReturnRow(const Array &a)
{
    auto read = a.Read();
    return read.View()[0]; // expect return-borrow
}

const double *ReturnPointer(const Array &a)
{
    auto read = a.Read();
    auto projected = read.View();
    return projected.data; // expect return-borrow
}

const double *ReturnTemporary(const Array &a)
{
    return a.Read().BorrowRow(0).data(); // expect return-borrow
}

const double *FromCaller(const Array::ReadLease &read)
{
    return read.View().data;
}

double Scalar(const Array &a)
{
    auto read = a.Read();
    return read.BorrowElement(0, 0);
}

void Rebinding(Array &a, const Values &backing)
{
    auto deep = Span(Values(backing).data(), 1).data(); // expect temporary-borrow
    auto read = a.Read();
    auto ptr = read.BorrowData();
    const auto &item = ptr[0];
    read.Wait();
    ptr = backing.data();
    Consume(*ptr);
    Consume(item); // expect expired-borrow

    auto write = a.Write();
    auto &ref = write.BorrowElement(0, 0);
    write.Wait();
    ref = 2.; // expect expired-borrow
}

void Retained(Engine &engine, const Array &a, const Array &b)
{
    auto stream = engine.CreateCPUStream();
    auto lease = a.Read();
    auto view = lease.View();
    R::SubmitArrays(engine, stream, [pin = std::move(lease), view](auto, auto)
                    { Consume(view(0, 0)); }, R::Read(b));
}
