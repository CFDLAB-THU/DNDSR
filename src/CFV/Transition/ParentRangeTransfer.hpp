#pragma once

#include "DNDS/Core/IndexBounds.hpp"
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

        static Runtime::RowLayout GroupedLayout(const std::vector<index> &offsets, index width)
        {
            std::vector<size_t> sizes(offsets.size() - 1);
            for (size_t row = 0; row < sizes.size(); ++row)
                sizes[row] = IndexBounds::Multiply<size_t>(offsets[row + 1] - offsets[row], width,
                                                           "CFV parent payload length");
            return Runtime::RowLayout::Ragged(sizes);
        }

        template <class T>
        static Runtime::Array<T> GroupedAlias(const Runtime::Array<T> &values,
                                              const Runtime::RowLayout &layout)
        {
            const auto bytes = CheckedSize::Multiply(layout.Elements(), sizeof(T));
            return Runtime::Array<T>::FromStorage(layout, values.Storage().Subspan(0, bytes));
        }

    public:
        ParentRangeTransfer(Runtime::RowTransferPlan parents, std::vector<index> sourceOffsets)
            : _parents(std::move(parents)), _source(std::move(sourceOffsets))
        {
            Runtime::Array<index> sourceCounts, destinationCounts;
            _parents.Context()->LocalStage([&]
                                           {
                DNDS_check_throw_info(_source.size() == size_t(_parents.SourceRows()) + 1 &&
                                          !_source.empty() && _source.front() == 0,
                                      "CFV parent prefix differs from source ownership");
                index sends = 0, receives = 0;
                for (const auto &rows : _parents.SendRows())
                    sends = IndexBounds::Add<index>(sends, rows.size(), "CFV parent send count");
                for (const auto &rows : _parents.ReceiveRows())
                    receives = IndexBounds::Add<index>(receives, rows.size(), "CFV parent receive count");
                DNDS_check_throw_info(!_parents.HasCollisions() && sends == _parents.SourceRows() && receives == _parents.DestinationRows(),
                                      "CFV migration requires a complete exclusive parent route");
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
            namespace R = Runtime;
            R::Array<T> input, output;
            std::optional<R::Array<T>> hostSource;
            R::RowLayout sourceGroups, destinationGroups;
            bool directOutput = false;
            _parents.Context()->LocalStage([&]
                                           {
                DNDS_check_throw_info(width >= 0 && source.RowCount() >= _source.back() &&
                                          destination.RowCount() >= _destination.back(),
                                      "CFV child payload is shorter than its parent ranges");
                sourceGroups = GroupedLayout(_source, width);
                destinationGroups = GroupedLayout(_destination, width);
                const auto contiguous = [width](const R::RowLayout &layout)
                { return layout.Kind() == R::RowLayoutKind::Table && layout.Width() == width && layout.Stride() == width; };
                if (contiguous(source.Layout()))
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
                    for (index parent = 0; parent < _parents.SourceRows(); ++parent)
                        for (index point = _source[parent]; point < _source[parent + 1]; ++point)
                        {
                            DNDS_check_throw_info(src.RowSize(point) == width, "CFV child record width differs");
                            for (index j = 0; j < width; ++j)
                                dst(parent, (point - _source[parent]) * width + j) = src(point, j);
                        }
                }
                directOutput = contiguous(destination.Layout());
                output = directOutput ? GroupedAlias(destination, destinationGroups) : R::Array<T>(destinationGroups); });
            const bool onHost = input.GetDevice() == R::Device::Host() && output.GetDevice() == R::Device::Host();
            const auto device = input.GetDevice() != R::Device::Host() ? input.GetDevice() : output.GetDevice();
            R::PayloadPlan(_parents, sourceGroups, destinationGroups, R::ElementSchema::For<T>())
                .Bind(input, output, onHost ? R::TransferTransport::Direct : R::TransferTransport::HostPacked)
                .Begin({device, nullptr})
                .Wait();
            if (!directOutput)
                _parents.Context()->LocalStage([&]
                                               {
                    // Preserve a precomputed ghost suffix while updating owned points.
                    auto host = destination.GetDevice() == R::Device::Host() ? destination :
                        destination.To(R::Device::Host());
                    const auto read = output.Read();
                    {
                        auto write = host.Write();
                        const auto src = read.View();
                        const auto dst = write.View();
                        for (index parent = 0; parent < _parents.DestinationRows(); ++parent)
                            for (index point = _destination[parent]; point < _destination[parent + 1]; ++point)
                            {
                                DNDS_check_throw_info(dst.RowSize(point) == width, "CFV destination child record width differs");
                                for (index j = 0; j < width; ++j)
                                    dst(point, j) = src(parent, (point - _destination[parent]) * width + j);
                            }
                    }
                    if (destination.GetDevice() != R::Device::Host())
                        destination.CopyFrom(host, {destination.GetDevice(), nullptr}).Wait(); });
        }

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
