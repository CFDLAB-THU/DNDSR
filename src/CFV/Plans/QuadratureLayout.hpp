#pragma once
#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Config/IndexWidths.hpp"
#include "DNDS/Core/Span.hpp"
#include <limits>
#include <optional>
#include <type_traits>
#include <variant>

namespace DNDS::CFV
{
    /// Checked setup followed by allocation-free CPU/device arithmetic. The
    /// terminal offset fits this CFV index width independently of mesh/Cauchy
    /// widths. Default construction produces an empty unbound descriptor.
    /// Row access assumes 0 <= row < ParentCount(), as with Runtime views.
    template <class Index = LocalIndex>
    class UniformQuadratureView
    {
        static_assert(std::is_integral_v<Index> && std::is_signed_v<Index> && sizeof(Index) <= sizeof(index));
        Index _parents = 0, _pointsPerParent = 1;
        Runtime::Device _device = Runtime::Device::Unspecified();

    public:
        using index_type = Index;
        DNDS_DEVICE_CALLABLE UniformQuadratureView() = default;
        static UniformQuadratureView Create(index parents, index pointsPerParent, Runtime::Device device = Runtime::Device::Host())
        {
            constexpr auto limit = std::numeric_limits<Index>::max();
            DNDS_check_throw_info(parents >= 0 && parents <= limit && pointsPerParent > 0 && pointsPerParent <= limit &&
                                      parents <= limit / pointsPerParent && device.IsValid(),
                                  "invalid uniform quadrature count, terminal offset, or placement");
            UniformQuadratureView result;
            result._parents = Index(parents);
            result._pointsPerParent = Index(pointsPerParent);
            result._device = device;
            return result;
        }
        DNDS_DEVICE_CALLABLE index ParentCount() const { return _parents; }
        DNDS_DEVICE_CALLABLE Index TotalSamples() const { return _parents * _pointsPerParent; }
        DNDS_DEVICE_CALLABLE Index Begin(index row) const { return Index(row) * _pointsPerParent; }
        DNDS_DEVICE_CALLABLE Index End(index row) const { return Index(row + 1) * _pointsPerParent; }
        DNDS_DEVICE_CALLABLE Index RowSize(index) const { return _pointsPerParent; }
        DNDS_DEVICE_CALLABLE Runtime::Device Residency() const { return _device; }
        void ValidateDevice(Runtime::Device expected) const
        {
            DNDS_check_throw_info(expected.IsValid(), "invalid quadrature execution placement");
            if (!_parents && _device == Runtime::Device::Unspecified())
                return;
            DNDS_check_throw_info(_device == expected, "uniform quadrature placement differs");
        }
    };

    /// Borrowed canonical prefix, typed separately from arithmetic layouts.
    /// Producer supplies nonnegative nondecreasing offsets starting at zero,
    /// with a terminal offset representable by Index. Create checks metadata
    /// only; no host scan/dereference of a device prefix occurs. Retain the
    /// enclosing read access and execute pointer operations at Residency().
    /// A zero-length legacy prefix denotes an empty layout.
    template <class Index = LocalIndex>
    class StoredPrefixQuadratureView
    {
        static_assert(std::is_integral_v<Index> && std::is_signed_v<Index> && sizeof(Index) <= sizeof(index));
        const Index *_offsets = nullptr;
        index _prefixLength = 0;
        Runtime::Device _device = Runtime::Device::Unspecified();

    public:
        using index_type = Index;
        DNDS_DEVICE_CALLABLE StoredPrefixQuadratureView() = default;
        static StoredPrefixQuadratureView Create(const Index *offsets, index prefixLength, Runtime::Device device)
        {
            DNDS_check_throw_info(prefixLength >= 0 && (!prefixLength || (offsets && prefixLength - 1 <= std::numeric_limits<Index>::max())) &&
                                      (device.IsValid() || (!prefixLength && device == Runtime::Device::Unspecified())),
                                  "invalid stored quadrature prefix metadata");
            StoredPrefixQuadratureView result;
            result._offsets = offsets;
            result._prefixLength = prefixLength;
            result._device = device;
            return result;
        }
        DNDS_DEVICE_CALLABLE index ParentCount() const { return _prefixLength ? _prefixLength - 1 : 0; }
        DNDS_DEVICE_CALLABLE Index TotalSamples() const { return _prefixLength ? _offsets[_prefixLength - 1] : 0; }
        DNDS_DEVICE_CALLABLE Index Begin(index row) const { return _offsets[row]; }
        DNDS_DEVICE_CALLABLE Index End(index row) const { return _offsets[row + 1]; }
        DNDS_DEVICE_CALLABLE Index RowSize(index row) const { return End(row) - Begin(row); }
        DNDS_DEVICE_CALLABLE Runtime::Device Residency() const { return _device; }
        DNDS_DEVICE_CALLABLE index PrefixLength() const { return _prefixLength; }
        DNDS_DEVICE_CALLABLE const Index *Offsets() const { return _offsets; }
        void ValidateDevice(Runtime::Device expected) const
        {
            DNDS_check_throw_info(expected.IsValid(), "invalid quadrature execution placement");
            if (!_prefixLength && _device == Runtime::Device::Unspecified())
                return;
            DNDS_check_throw_info(_device == expected, "stored quadrature placement differs");
        }
    };

    namespace Detail
    {
        struct QuadratureLayoutData
        {
            std::variant<Runtime::Array<LocalIndex>, UniformQuadratureView<>> payload;
            explicit QuadratureLayoutData(Runtime::Array<LocalIndex> offsets) : payload(std::move(offsets)) {}
            explicit QuadratureLayoutData(UniformQuadratureView<> uniform) : payload(uniform) {}
        };
    }

    class QuadratureLayout;
    /// Retains a stored allocation/read lease or the small uniform owner.
    /// Visit dispatches once before a typed operator; neither row view has a
    /// mesh-kind branch. Join asynchronous work before releasing this scope.
    class QuadratureLayoutReadAccess
    {
        std::shared_ptr<const Detail::QuadratureLayoutData> _data;
        std::optional<Runtime::Array<LocalIndex>::ReadLease> _read;
        explicit QuadratureLayoutReadAccess(std::shared_ptr<const Detail::QuadratureLayoutData> data, Runtime::ExecutionContext context)
            : _data(std::move(data))
        {
            if (const auto *uniform = std::get_if<UniformQuadratureView<>>(&_data->payload))
                uniform->ValidateDevice(context.device);
            else
            {
                const auto &offsets = std::get<Runtime::Array<LocalIndex>>(_data->payload);
                DNDS_check_throw_info(offsets.Layout().Kind() == Runtime::RowLayoutKind::Table && offsets.Layout().Width() == 1 && offsets.Layout().Stride() == 1,
                                      "typed quadrature read requires a contiguous width-one prefix table");
                _read.emplace(offsets.Read(context));
            }
        }
        friend class QuadratureLayout;

    public:
        bool IsUniform() const { return std::holds_alternative<UniformQuadratureView<>>(_data->payload); }
        UniformQuadratureView<> UniformView() const
        {
            DNDS_check_throw_info(IsUniform(), "stored quadrature has no uniform view");
            return std::get<UniformQuadratureView<>>(_data->payload);
        }
        StoredPrefixQuadratureView<> StoredView() const DNDS_LIFETIME_BOUND
        {
            DNDS_check_throw_info(!IsUniform(), "uniform quadrature has no stored prefix view");
            const auto &offsets = std::get<Runtime::Array<LocalIndex>>(_data->payload);
            return StoredPrefixQuadratureView<>::Create(_read->View().data, offsets.RowCount(), offsets.GetDevice());
        }
        template <class Visitor>
        decltype(auto) Visit(Visitor &&visitor) const
        {
            if (IsUniform())
                return std::forward<Visitor>(visitor)(UniformView());
            return std::forward<Visitor>(visitor)(StoredView());
        }
    };

    /// Stored prefix or uniform arithmetic layout. Uniform owns no Runtime
    /// array, prefix, or per-parent metric. Legacy array operations preserve
    /// stored semantics and reject uniform. ParentCount is layout-independent;
    /// legacy RowCount continues to mean prefix length, including default zero.
    class QuadratureLayout
    {
        std::shared_ptr<Detail::QuadratureLayoutData> _data;
        explicit QuadratureLayout(UniformQuadratureView<> uniform) : _data(std::make_shared<Detail::QuadratureLayoutData>(uniform)) {}

    public:
        QuadratureLayout() : QuadratureLayout(Runtime::Array<LocalIndex>(Runtime::RowLayout::Dense(0, 1))) {}
        QuadratureLayout(Runtime::Array<LocalIndex> offsets) : _data(std::make_shared<Detail::QuadratureLayoutData>(std::move(offsets))) {}
        static QuadratureLayout Uniform(index parents, index pointsPerParent, Runtime::Device device = Runtime::Device::Host())
        {
            return QuadratureLayout(UniformQuadratureView<>::Create(parents, pointsPerParent, device));
        }
        bool IsUniform() const { return std::holds_alternative<UniformQuadratureView<>>(_data->payload); }
        const Runtime::Array<LocalIndex> &Offsets() const
        {
            DNDS_check_throw_info(!IsUniform(), "uniform quadrature has no stored prefix array");
            return std::get<Runtime::Array<LocalIndex>>(_data->payload);
        }
        operator const Runtime::Array<LocalIndex> &() const { return Offsets(); }
        auto Read(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const { return Offsets().Read(context); }
        auto Write()
        {
            (void)Offsets();
            return std::get<Runtime::Array<LocalIndex>>(_data->payload).Write();
        }
        auto Layout() const { return Offsets().Layout(); }
        index RowCount() const { return Offsets().RowCount(); }
        index ParentCount() const
        {
            if (IsUniform())
                return UniformView().ParentCount();
            const index prefixes = RowCount();
            return prefixes ? prefixes - 1 : 0;
        }
        Runtime::Device GetDevice() const { return IsUniform() ? UniformView().Residency() : Offsets().GetDevice(); }
        UniformQuadratureView<> UniformView() const
        {
            DNDS_check_throw_info(IsUniform(), "stored quadrature has no uniform view");
            return std::get<UniformQuadratureView<>>(_data->payload);
        }
        QuadratureLayoutReadAccess AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            return QuadratureLayoutReadAccess(_data, context);
        }
        QuadratureLayout To(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            if (IsUniform())
            {
                DNDS_check_throw_info(device.IsValid() && context.device.IsValid() &&
                                          context.device == (device == Runtime::Device::Host() ? GetDevice() : device),
                                      "uniform quadrature placement context differs");
                const auto uniform = UniformView();
                return Uniform(uniform.ParentCount(), uniform.RowSize(0), device);
            }
            return QuadratureLayout(Offsets().To(device, context));
        }
        void SetName(const std::string &name, const Runtime::AllocationSite &site) const
        {
            // Uniform has no Runtime allocation to label.
            if (!IsUniform())
                Offsets().SetName(name, site);
        }
        bool Same(const QuadratureLayout &other) const { return _data == other._data; }
    };

    /// Typed sampled-row adapter. Dispatch the layout once, then pass this
    /// descriptor to the loop. Enclosing scopes pin values and prefix leases.
    template <class T, class LayoutView>
    struct TypedSampledScalarRows
    {
        T *data = nullptr;
        LayoutView layout{};
        Runtime::Device device = Runtime::Device::Unspecified();
        DNDS_DEVICE_CALLABLE index RowCount() const { return layout.ParentCount(); }
        DNDS_DEVICE_CALLABLE index RowSize(index row) const { return layout.RowSize(row); }
        DNDS_DEVICE_CALLABLE T &operator()(index row, index q) const { return data[layout.Begin(row) + q]; }
        DNDS_DEVICE_CALLABLE SpanView<T, false> operator[](index row) const { return {data + layout.Begin(row), RowSize(row)}; }
        void ValidateDevice(Runtime::Device expected) const
        {
            layout.ValidateDevice(expected);
            if (!RowCount() && device == Runtime::Device::Unspecified())
                return;
            DNDS_check_throw_info(device == expected, "quadrature scalar placement differs");
        }
    };
    template <class T, class LayoutView>
    TypedSampledScalarRows<T, LayoutView> MakeSampledScalarRows(T *data, LayoutView layout, Runtime::Device device)
    {
        TypedSampledScalarRows<T, LayoutView> result{data, layout, device};
        result.ValidateDevice(device);
        return result;
    }

    /// Flat sampled scalars and a borrowed canonical prefix. No CSR metadata
    /// belongs to the values array. The enclosing read scope pins both owners.
    template <class T>
    struct SampledScalarRows
    {
        T *data = nullptr;
        const LocalIndex *offsets = nullptr;
        index rows = 0;
        Runtime::Device device = Runtime::Device::Unspecified();
        index uniformWidth = 0;
        DNDS_DEVICE_CALLABLE index RowCount() const { return rows; }
        DNDS_DEVICE_CALLABLE index Begin(index row) const { return offsets ? offsets[row] : row * uniformWidth; }
        DNDS_DEVICE_CALLABLE index RowSize(index row) const { return offsets ? offsets[row + 1] - offsets[row] : uniformWidth; }
        DNDS_DEVICE_CALLABLE T &operator()(index row, index q) const { return data[Begin(row) + q]; }
        DNDS_DEVICE_CALLABLE SpanView<T, false> operator[](index row) const { return {data + Begin(row), RowSize(row)}; }
        void ValidateDevice(Runtime::Device expected) const
        {
            DNDS_check_throw_info(expected.IsValid() && rows >= 0, "invalid quadrature scalar view");
            if (!rows && device == Runtime::Device::Unspecified())
                return;
            DNDS_check_throw_info(device == expected, "quadrature scalar placement differs");
            DNDS_check_throw_info(!rows || (data && (offsets || uniformWidth > 0)), "quadrature scalar addressing is missing");
        }
    };
}
