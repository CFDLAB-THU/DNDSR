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

    struct ImmersedRows;
    struct CartesianSweepGroup
    {
        CartesianReconstructionCellTemplate entry;
        index first = 0;
        bool interior = false;
    };

    /// Mixed 3D meshes reuse the numerical incidence offsets. A nonnegative
    /// code indexes a shared group. -1 marks an inactive stage slot, and
    /// -2-k denotes immersed row k. Certified uniform grids omit both maps.
    struct CartesianSweepRoutes
    {
        const int32_t *rows = nullptr;
        const uint8_t *ordinals = nullptr;
        const CartesianSweepGroup *groups = nullptr;
        index interiorCount = 0;

        DNDS_HD_INLINE bool Interior(index cell) const
        {
            const auto code = rows[cell];
            return code >= 0 && groups[code].interior;
        }
    };

    /// Sweep maps are interned by requested (raw signature, logical level).
    /// The same maps serve arbitrary solution row layouts and component counts.
    struct CartesianSweepView
    {
        Runtime::ArrayView<const index> groups;
        Runtime::ArrayView<const real> matrices, sources, inverse;
        Runtime::ArrayView<const float> matrices32, sources32, inverse32;
        int modes = 0;
        index quadratures = 0;
        bool raw = false, triangle = false, quantized = false;
        CartesianSweepRoutes routes;

        DNDS_HD_INLINE index FaceRow(const CartesianReconstructionCellTemplate &cell, index ordinal) const
        {
            const auto offset = groups(cell.raw, 2 * cell.level);
            DNDS_HD_assert(offset > 0);
            return offset - 1 + ordinal;
        }
        DNDS_HD_INLINE real Coupling(const CartesianReconstructionCellTemplate &cell, index ordinal, int row, int column) const
        {
            const index face = FaceRow(cell, ordinal), col = row + modes * column;
            return matrices32.data ? real(matrices32(face, col)) : matrices(face, col);
        }
        DNDS_HD_INLINE real Source(const CartesianReconstructionCellTemplate &cell, index ordinal, index column) const
        {
            const auto face = FaceRow(cell, ordinal);
            return sources32.data ? real(sources32(face, column)) : sources(face, column);
        }
        DNDS_HD_INLINE real Mean(const CartesianReconstructionCellTemplate &cell, index ordinal, int row) const
        {
            return Source(cell, ordinal, row);
        }
        DNDS_HD_INLINE real Injection(const CartesianReconstructionCellTemplate &cell, index ordinal, index q, int row) const
        {
            return Source(cell, ordinal, modes * (q + 1) + row);
        }
        DNDS_HD_INLINE real Inverse(const CartesianReconstructionCellTemplate &cell, int row, int column) const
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
            Runtime::Array<int32_t>::ReadLease _rows;
            Runtime::Array<uint8_t>::ReadLease _ordinals;
            Runtime::Array<CartesianSweepGroup>::ReadLease _entries;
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
                                           const ReconstructionStorageSettings &storage, bool packRaw,
                                           const ImmersedRows *immersed = nullptr);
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
