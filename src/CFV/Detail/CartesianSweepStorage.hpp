#pragma once

#include "CartesianReconstructionBank.hpp"

namespace DNDS::CFV::Detail
{
    /// One rank-local certificate for the entire activity publication.
    /// A single (signature, level) group always starts at face row zero.
    struct CartesianRegularSweep
    {
        uint8_t row[6]{};
        bool enabled = false;
    };

    /// Sweep maps are interned by requested (raw signature, logical level),
    /// never by cell. Mixed cells derive their signature from compact geometry.
    /// The same maps serve arbitrary solution row layouts and component counts.
    struct CartesianSweepView
    {
        Runtime::ArrayView<const index> groups;
        Runtime::ArrayView<const real> matrices, sources, inverse;
        Runtime::ArrayView<const float> matrices32, sources32, inverse32;
        int modes = 0;
        index quadratures = 0;
        bool raw = false, triangle = false, quantized = false;

        DNDS_DEVICE_CALLABLE index FaceRow(const CartesianReconstructionCellTemplate &cell, index ordinal) const
        {
            const auto offset = groups(cell.raw, 2 * cell.level);
            DNDS_HD_assert(offset > 0);
            return offset - 1 + ordinal;
        }
        DNDS_DEVICE_CALLABLE real Coupling(const CartesianReconstructionCellTemplate &cell, index ordinal, int row, int column) const
        {
            const index face = FaceRow(cell, ordinal), col = row + modes * column;
            return matrices32.data ? real(matrices32(face, col)) : matrices(face, col);
        }
        DNDS_DEVICE_CALLABLE real Source(const CartesianReconstructionCellTemplate &cell, index ordinal, index column) const
        {
            const auto face = FaceRow(cell, ordinal);
            return sources32.data ? real(sources32(face, column)) : sources(face, column);
        }
        DNDS_DEVICE_CALLABLE real Mean(const CartesianReconstructionCellTemplate &cell, index ordinal, int row) const
        {
            return Source(cell, ordinal, row);
        }
        DNDS_DEVICE_CALLABLE real Injection(const CartesianReconstructionCellTemplate &cell, index ordinal, index q, int row) const
        {
            return Source(cell, ordinal, modes * (q + 1) + row);
        }
        DNDS_DEVICE_CALLABLE real Inverse(const CartesianReconstructionCellTemplate &cell, int row, int column) const
        {
            DNDS_HD_assert(raw);
            const auto group = groups(cell.raw, 2 * cell.level + 1) - 1;
            const int high = row > column ? row : column, low = row > column ? column : row;
            const index col = triangle ? high * (high + 1) / 2 + low : row + modes * column;
            return inverse32.data ? real(inverse32(group, col)) : inverse(group, col);
        }
        void ValidateDevice(Runtime::Device device) const;
    };

    class CartesianSweepStorage
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit CartesianSweepStorage(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        class Read
        {
            friend class CartesianSweepStorage;
            std::shared_ptr<const Data> _data;
            Runtime::Array<index>::ReadLease _groups;
            Runtime::Array<real>::ReadLease _matrices, _sources, _inverse;
            Runtime::Array<float>::ReadLease _matrices32, _sources32, _inverse32;
            CartesianSweepView _view;
            Read(std::shared_ptr<const Data> data, Runtime::ExecutionContext context);

        public:
            Read(const Read &) = delete;
            Read(Read &&) noexcept = default;
            const CartesianSweepView &View() const DNDS_LIFETIME_BOUND { return _view; }
            void Complete(const Runtime::Completion &completion);
        };
        template <int dim>
        static CartesianSweepStorage Build(const CartesianReconstructionBankView<dim> &bank,
                                           const CartesianNumericalTopologyView<dim> &topology,
                                           const ReconstructionStorageSettings &storage, bool packRaw);
        CartesianSweepStorage Placed(Runtime::Device device, Runtime::ExecutionContext context,
                                     ReconstructionMatrixPrecision precision) const;
        Read AcquireRead(Runtime::ExecutionContext context = {}) const;
        Runtime::Device Device() const;
        bool Quantized() const;
        bool Raw() const;
        CartesianRegularSweep Regular() const;
        ReconstructionStorageReport StorageReport() const;
    };
}
