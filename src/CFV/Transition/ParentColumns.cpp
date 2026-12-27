#include "CFV/Detail/ParentColumns.hpp"
#include "DNDS/Core/IndexBounds.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include <deque>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace S = Geom::Setup;
    namespace
    {
        using Prefix = OptionalRef<const std::vector<index>>;
        index Offset(Prefix prefix, index parent) { return prefix ? (*prefix)[parent] : parent; }
        void Validate(Prefix prefix, index parents, index rows)
        {
            if (prefix)
                DNDS_check_throw_info(prefix->size() == size_t(parents) + 1 && prefix->front() == 0 &&
                                          std::is_sorted(prefix->begin(), prefix->end()),
                                      "invalid migrated child prefix");
            DNDS_check_throw_info(Offset(prefix, parents) <= rows, "missing migrated rows");
        }

        /// The wire table contains exactly one (possibly empty) row per
        /// owned parent. Scatter into the existing unpublished allocation
        /// without changing its layout, stride or reconstructed ghost suffix.
        template <class T>
        struct Target
        {
            R::Array<T> values;
            index width;
            std::vector<index> offsets;
            R::Array<T> received;

            // Failed write leases poison their storage. Complete a common
            // shape check before any candidate acquires a destination writer.
            void Check(index parents) const
            {
                const Prefix to = offsets.empty() ? Prefix{} : std::cref(offsets);
                DNDS_check_throw_info(index(received.RowCount()) == parents, "migration parent count differs");
                for (index p = 0; p < parents; ++p)
                {
                    const auto count = Offset(to, p + 1) - Offset(to, p);
                    DNDS_check_throw_info(received.Layout().RowSize(p) == IndexBounds::Multiply<index>(count, width, "child row length"),
                                          "migrated child counts differ");
                }
                for (index i = 0; i < Offset(to, parents); ++i)
                    DNDS_check_throw_info(values.Layout().RowSize(i) == width, "destination column width differs");
            }
            void Scatter(index parents)
            {
                const Prefix to = offsets.empty() ? Prefix{} : std::cref(offsets);
                auto input = received.Read();
                auto output = values.Write();
                const auto src = input.View();
                const auto dst = output.View();
                for (index p = 0; p < parents; ++p)
                {
                    const auto begin = Offset(to, p), end = Offset(to, p + 1);
                    for (index i = begin; i < end; ++i)
                        for (index j = 0; j < width; ++j)
                            dst(i, j) = src(p, (i - begin) * width + j);
                }
            }
        };
    }

    struct ParentColumns::Data
    {
        MPIInfo group;
        index from, to;
        S::PartitionOrder order;
        std::string signature;
        std::tuple<std::deque<Target<real>>, std::deque<Target<float>>, std::deque<Target<index>>> targets;
        std::tuple<std::vector<S::PartitionColumn<real>>, std::vector<S::PartitionColumn<float>>, std::vector<S::PartitionColumn<index>>> payloads;

        explicit Data(const R::RowTransferPlan &route)
            : group(route.Context()->Communicator()), from(route.SourceRows()), to(route.DestinationRows())
        {
            order.Assign(route, true);
        }

        struct Lane : S::MeshMember
        {
            Data &data;
            decltype(Data::payloads) &payloads;
            explicit Lane(Data &source) : MeshMember(source.group), data(source), payloads(source.payloads) {}
            const std::string &Describe() const { return data.signature; }
        };
    };

    ParentColumns::ParentColumns() = default;
    ParentColumns::~ParentColumns() = default;
    ParentColumns::ParentColumns(ParentColumns &&) noexcept = default;
    ParentColumns &ParentColumns::operator=(ParentColumns &&) noexcept = default;
    void ParentColumns::Assign(const R::RowTransferPlan &parents)
    {
        DNDS_check_throw_info(!_data && parents.Valid(), "invalid or repeated parent column assignment");
        _data = std::make_unique<Data>(parents);
    }

    template <class T>
    void ParentColumns::Add(const R::Array<T> &source, R::Array<T> &destination, index width, Prefix from, Prefix to)
    {
        DNDS_check_throw_info(_data && width >= 0 && bool(from) == bool(to) && destination.GetDevice() == R::Device::Host(),
                              "invalid prepared parent column");
        auto &d = *_data;
        Validate(from, d.from, source.RowCount());
        Validate(to, d.to, destination.RowCount());
        const auto host = source.GetDevice() == R::Device::Host() ? source : source.To(R::Device::Host());
        // Most migration tables are already in parent order. Alias the
        // owned prefix, preserving strides for cells and grouping contiguous
        // child blocks without an additional copy of every matrix.
        auto count = [&](index p)
        {
            return IndexBounds::Multiply<size_t>(Offset(from, p + 1) - Offset(from, p), width, "parent column length");
        };
        R::Array<T> packed;
        if (host.Layout().Kind() == R::RowLayoutKind::Table && host.Layout().Width() == width &&
            (!from || host.Layout().Stride() == width))
        {
            auto shape = host.Layout().WithRowCount(d.from);
            if (from)
            {
                std::vector<size_t> sizes(size_t(d.from));
                for (index i = 0; i < d.from; ++i)
                    sizes[i] = count(i);
                shape = R::RowLayout::Ragged(sizes);
            }
            packed = R::Array<T>::FromStorage(shape, host.Storage().Subspan(0, CheckedSize::Multiply(shape.Elements(), sizeof(T))));
        }
        else
        {
            const auto read = host.Read();
            const auto rows = read.View();
            packed = R::BuildArrayRows<T>(d.from, count, [&](index p, auto row)
                                          {
                const auto begin = Offset(from,p), end = Offset(from,p+1);
                for (index i = begin; i < end; ++i)
                {
                    DNDS_check_throw_info(rows.RowSize(i) == width, "source column width differs");
                    for (index j = 0; j < width; ++j)
                        row[(i-begin)*width + j] = rows(i,j);
                } }, from ? std::optional<size_t>{} : size_t(width));
        }
        auto &target = std::get<std::deque<Target<T>>>(d.targets).emplace_back(Target<T>{destination, width, {}, {}});
        if (to)
            target.offsets = *to;
        std::get<std::vector<S::PartitionColumn<T>>>(d.payloads).push_back(d.order.Column(packed, target.received));
        d.signature += std::is_same_v<T, index> ? "i" : std::is_same_v<T, float> ? "f"
                                                                                 : "d";
        d.signature += (from ? "q" : "c") + std::to_string(width) + "/";
    }

    template <class I>
    index ParentColumns::AddChildren(const R::Array<real> &source, R::Array<real> &destination, index width,
                                     const R::Array<I> &from, const R::Array<I> &to)
    {
        DNDS_check_throw_info(_data, "child migration requires an assigned parent route");
        const auto prefix = [](const auto &offsets, index count)
        {
            DNDS_check_throw_info(index(offsets.RowCount()) > count, "missing quadrature offsets");
            auto host = offsets.To(R::Device::Host());
            const auto read = host.Read();
            std::vector<index> result(size_t(count) + 1);
            for (index i = 0; i <= count; ++i)
                result[i] = read.View()(i, 0);
            return result;
        };
        const auto old = prefix(from, _data->from), next = prefix(to, _data->to);
        Add(source, destination, width, std::cref(old), std::cref(next));
        return next.back();
    }

    void ParentColumns::Exchange(const MPIInfo &control, std::vector<ParentColumns> &slots)
    {
        std::vector<OptionalRef<Data>> inputs;
        MPI::LocalStage(control, [&]
                        {
            inputs.resize(slots.size());
            for(size_t i=0;i<slots.size();++i)
                if(slots[i]._data)
                    inputs[i] = std::ref(*slots[i]._data); });
        S::MeshGroup<Data::Lane> batch(control, {}, inputs);
        auto pending = S::PayloadRound<real, float, index>::Submit(batch);
        pending.Wait();
        const auto visit = [&](auto work)
        {
            for (Data::Lane &lane : batch.members)
            {
                const auto apply = [&](auto &targets)
                {
                    for (auto &target : targets)
                        work(target, lane.data.to);
                };
                std::apply([&](auto &...targets)
                           { (apply(targets), ...); }, lane.data.targets);
            }
        };
        MPI::LocalStage(control, [&]
                        { visit([](const auto &target, index n)
                                { target.Check(n); }); }, "imported parent payload differs on another rank");
        MPI::LocalStage(control, [&]
                        { visit([](auto &target, index n)
                                { target.Scatter(n); }); }, "parent column publication failed on another rank");
        slots.clear();
    }

    template void ParentColumns::Add<real>(const R::Array<real> &, R::Array<real> &, index, Prefix, Prefix);
    template void ParentColumns::Add<float>(const R::Array<float> &, R::Array<float> &, index, Prefix, Prefix);
    template void ParentColumns::Add<index>(const R::Array<index> &, R::Array<index> &, index, Prefix, Prefix);
    template index ParentColumns::AddChildren<int32_t>(const R::Array<real> &, R::Array<real> &, index, const R::Array<int32_t> &, const R::Array<int32_t> &);
    template index ParentColumns::AddChildren<int64_t>(const R::Array<real> &, R::Array<real> &, index, const R::Array<int64_t> &, const R::Array<int64_t> &);
}
