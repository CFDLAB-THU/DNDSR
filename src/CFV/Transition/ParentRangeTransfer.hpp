#pragma once

#include "DNDS/Core/IndexBounds.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <numeric>

namespace DNDS::CFV
{
    /** @brief A mesh-parent route reused for flat, fixed-width child records.
     * @details Source prefixes address authoritative owned parents only. Child
     * order is preserved inside each parent. Geometry owners must establish any
     * face permutation or frame transformation before reusing this transport.
     * Setup is collective on the parent route's communication context. There
     * are no persistent global child IDs or expanded per-child MPI routes.
     */
    class ParentRangeTransfer
    {
        Runtime::RowTransferPlan _parents;
        std::vector<index> _source, _destination;

        /// An absent prefix denotes exactly one record per parent. Keep its
        /// layout fixed-width so Runtime also skips the row length exchange.
        struct Ranges
        {
            OptionalRef<const std::vector<index>> offsets;
            index operator[](index row) const { return offsets ? (*offsets)[row] : row; }

            Runtime::RowLayout Layout(const Runtime::RowLayout &physical, index rows, index width, bool &alias) const
            {
                const bool table = physical.Kind() == Runtime::RowLayoutKind::Table && physical.Width() == width;
                alias = table && (!offsets || physical.Stride() == width);
                if (!offsets)
                {
                    DNDS_check_throw_info(physical.IsVariable() || physical.Width() == width, "CFV parent row width differs");
                    return alias ? physical.WithRowCount(size_t(rows)) : Runtime::RowLayout::Dense(rows, width);
                }
                std::vector<size_t> sizes(size_t(rows), 0);
                for (size_t row = 0; row < sizes.size(); ++row)
                    sizes[row] = IndexBounds::Multiply<size_t>((*offsets)[row + 1] - (*offsets)[row], width,
                                                               "CFV parent payload length");
                return Runtime::RowLayout::Ragged(sizes);
            }
        };

        template <class T>
        static Runtime::Array<T> GroupedAlias(const Runtime::Array<T> &values,
                                              const Runtime::RowLayout &layout)
        {
            const auto bytes = CheckedSize::Multiply(layout.Elements(), sizeof(T));
            return Runtime::Array<T>::FromStorage(layout, values.Storage().Subspan(0, bytes));
        }

    public:
        /// Local check for a complete migration. The route already checked
        /// index bounds and established collision flags in both directions.
        static void ValidateParents(const Runtime::RowTransferPlan &parents)
        {
            index sends = 0, receives = 0;
            for (const auto &rows : parents.SendRows())
                sends = IndexBounds::Add<index>(sends, rows.size(), "CFV parent send count");
            for (const auto &rows : parents.ReceiveRows())
                receives = IndexBounds::Add<index>(receives, rows.size(), "CFV parent receive count");
            DNDS_check_throw_info(parents.Valid() && !parents.HasCollisions() && !parents.Reverse().HasCollisions() &&
                                      sends == parents.SourceRows() && receives == parents.DestinationRows(),
                                  "CFV migration requires a complete exclusive parent route");
        }

        ParentRangeTransfer(Runtime::RowTransferPlan parents, std::vector<index> sourceOffsets)
            : _parents(std::move(parents)), _source(std::move(sourceOffsets))
        {
            Runtime::Array<index> sourceCounts, destinationCounts;
            _parents.Context()->LocalStage([&]
                                           {
                DNDS_check_throw_info(_source.size() == size_t(_parents.SourceRows()) + 1 &&
                                          !_source.empty() && _source.front() == 0,
                                      "CFV parent prefix differs from source ownership");
                ValidateParents(_parents);
                sourceCounts = Runtime::Array<index>(Runtime::RowLayout::Dense(_parents.SourceRows(), 1));
                destinationCounts = Runtime::Array<index>(Runtime::RowLayout::Dense(_parents.DestinationRows(), 1));
                auto write = sourceCounts.Write();
                const auto counts = write.View<Runtime::FixedRows<1>>();
                for (index row = 0; row < _parents.SourceRows(); ++row)
                {
                    DNDS_check_throw_info(_source[row] >= 0 && _source[row + 1] >= _source[row],
                                          "CFV parent prefix is negative or unordered");
                    counts(row, 0) = _source[row + 1] - _source[row];
                } });
            Runtime::PayloadPlan(_parents, sourceCounts.Layout(), destinationCounts.Layout(), Runtime::ElementSchema::For<index>())
                .Bind(sourceCounts, destinationCounts)
                .Begin()
                .Wait();
            _parents.Context()->LocalStage([&]
                                           {
                _destination.resize(size_t(_parents.DestinationRows()) + 1, 0);
                const auto read = destinationCounts.Read();
                const auto counts = read.View<Runtime::FixedRows<1>>();
                for (index row = 0; row < _parents.DestinationRows(); ++row)
                {
                    DNDS_check_throw_info(counts(row, 0) >= 0, "negative CFV migrated child count");
                    _destination[row + 1] = IndexBounds::Add<index>(_destination[row], counts(row, 0),
                                                                  "CFV destination point prefix");
                } });
        }

        const std::vector<index> &SourceOffsets() const { return _source; }
        const std::vector<index> &DestinationOffsets() const { return _destination; }
        const Runtime::RowTransferPlan &Parents() const { return _parents; }

        /// Copy logical components into already allocated destination rows.
        /// A destination ghost suffix is untouched. Dense point-major records
        /// use temporary shape views of existing buffers without value copies.
        /// Other layouts pack one payload at a time and keep their destination
        /// format. Setup may stage through host memory even for CUDA owners.
        template <class T>
        void Copy(const Runtime::Array<T> &source, Runtime::Array<T> &destination, index width) const
        {
            CopyImpl(_parents, {std::cref(_source)}, {std::cref(_destination)}, source, destination, width);
        }

        /// One row per parent. No unit prefixes, count payload or per-row
        /// metadata. Table aliases preserve each rank's own physical stride.
        template <class T>
        static void CopyRows(const Runtime::RowTransferPlan &parents, const Runtime::Array<T> &source,
                             Runtime::Array<T> &destination, index width)
        {
            CopyImpl(parents, {}, {}, source, destination, width);
        }

    private:
        template <class T>
        static void CopyImpl(const Runtime::RowTransferPlan &parents, Ranges from, Ranges to,
                             const Runtime::Array<T> &source, Runtime::Array<T> &destination, index width)
        {
            namespace R = Runtime;
            R::Array<T> input, output;
            std::optional<R::Array<T>> hostSource;
            R::RowLayout sourceGroups, destinationGroups;
            bool directOutput = false;
            parents.Context()->LocalStage([&]
                                          {
                if (!from.offsets)
                    ValidateParents(parents);
                DNDS_check_throw_info(width >= 0 && source.RowCount() >= from[parents.SourceRows()] &&
                                          destination.RowCount() >= to[parents.DestinationRows()],
                                      "CFV child payload is shorter than its parent ranges");
                bool directInput = false;
                sourceGroups = from.Layout(source.Layout(), parents.SourceRows(), width, directInput);
                destinationGroups = to.Layout(destination.Layout(), parents.DestinationRows(), width, directOutput);
                if (directInput)
                    input = GroupedAlias(source, sourceGroups);
                else
                {
                    if (source.GetDevice() != R::Device::Host())
                        hostSource.emplace(source.To(R::Device::Host()));
                    const auto &readable = hostSource ? *hostSource : source;
                    input = R::Array<T>(sourceGroups);
                    const auto read = readable.Read();
                    auto write = input.Write();
                    const auto src = read.View();
                    const auto dst = write.View();
                    for (index parent = 0; parent < parents.SourceRows(); ++parent)
                        for (index point = from[parent]; point < from[parent + 1]; ++point)
                        {
                            DNDS_check_throw_info(src.RowSize(point) == width, "CFV child record width differs");
                            for (index j = 0; j < width; ++j)
                                dst(parent, (point - from[parent]) * width + j) = src(point, j);
                        }
                }
                output = directOutput ? GroupedAlias(destination, destinationGroups) : R::Array<T>(destinationGroups); });
            // Use the original endpoint policy even on ranks where packing
            // produced two host temporaries. Transport must match on all ranks.
            const bool onHost = source.GetDevice() == R::Device::Host() && destination.GetDevice() == R::Device::Host();
            const auto device = input.GetDevice() != R::Device::Host() ? input.GetDevice() : output.GetDevice();
            R::PayloadPlan(parents, sourceGroups, destinationGroups, R::ElementSchema::For<T>())
                .Bind(input, output, onHost ? R::TransferTransport::Direct : R::TransferTransport::HostPacked)
                .Begin({device, nullptr})
                .Wait();
            // Strides may differ by rank. Every member joins the checked stage,
            // even when its own destination was filled in place.
            parents.Context()->LocalStage([&]
                                          {
                if (directOutput)
                    return;
                // Preserve a precomputed ghost suffix while updating owned points.
                auto host = destination.GetDevice() == R::Device::Host() ? destination :
                    destination.To(R::Device::Host());
                const auto read = output.Read();
                {
                    auto write = host.Write();
                    const auto src = read.View();
                    const auto dst = write.View();
                    for (index parent = 0; parent < parents.DestinationRows(); ++parent)
                        for (index point = to[parent]; point < to[parent + 1]; ++point)
                        {
                            DNDS_check_throw_info(dst.RowSize(point) == width, "CFV destination child record width differs");
                            for (index j = 0; j < width; ++j)
                                dst(point, j) = src(parent, (point - to[parent]) * width + j);
                        }
                }
                if (destination.GetDevice() != R::Device::Host())
                    destination.CopyFrom(host, {destination.GetDevice(), nullptr}).Wait(); });
        }

    public:
        template <class T>
        Runtime::Array<T> Move(const Runtime::Array<T> &source, index width,
                               Runtime::TransferLayout policy = {}) const
        {
            Runtime::Array<T> destination;
            _parents.Context()->LocalStage([&]
                                           {
                DNDS_check_throw_info(width >= 0, "negative CFV child record width");
                const auto table = policy.TableLayout(source.Layout(), _destination.back());
                const auto layout = table ? *table : policy.Apply(source.Layout(), std::vector<size_t>(size_t(_destination.back()), size_t(width)));
                destination = Runtime::Array<T>(layout, source.GetDevice()); });
            Copy(source, destination, width);
            return destination;
        }
    };
}
