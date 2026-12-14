// Clang -verify, syntax only. Escapes must warn on the marked line. All other
// calls, including immediate copies and projections of a held view, must pass.
#include "DNDS/Core/Span.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Execution/KernelViews.hpp"
#include "Geom/Access/CellFaceIncidence.hpp"
#include "Geom/Access/EntityField.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Access/RelationAccess.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Compat/LegacyMeshRead.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Plans/QuadratureLayout.hpp"
#include "CFV/Detail/CartesianSweepStorage.hpp"
#include "CFV/Detail/ReconstructionDeviceView.hpp"
#include <array>
#include <vector>

namespace DNDS
{
    namespace R = Runtime;
    namespace C = Geom::Cartesian;

    void CheckSpanConstruction()
    {
        using Storage = std::vector<real>;
        using Fixed = std::array<real, 2>;
        SpanView<const real> expired(Storage{1}.data(), 1); // expected-warning {{destroyed at the end of the full-expression}}
        R::RowSpan<const real> row{Fixed{}.data(), 2};      // expected-warning {{destroyed at the end of the full-expression}}

        Storage retained{1, 2};
        auto sub = SpanView<real>{retained.data(), 2}.Subspan(0, 1);
        R::RowSpan<const real> held = R::RowSpan<real>{retained.data(), 2};
        const auto scalar = SpanView<const real>{Storage{1}.data(), 1}[0];
    }

    SpanView<const real> ReturnExpiredSpan()
    {
        real local[1]{};
        return {local, 1}; // expected-warning {{address of stack memory}}
    }

    R::RowSpan<const real> ReturnExpiredRow()
    {
        real local[1]{};
        return {local, 1}; // expected-warning {{address of stack memory}}
    }

    void CheckRuntime(R::Buffer &buffer, R::Array<real> &a, const R::ArrayPair<real> &pair)
    {
        auto span = buffer.Read().View<real>();                    // expected-warning {{temporary whose address}}
        auto writable = buffer.Write().View<real>();               // expected-warning {{temporary whose address}}
        auto values = a.Read().View();                             // expected-warning {{temporary whose address}}
        auto typed = a.Write().View<R::TableRows>();               // expected-warning {{temporary whose address}}
        auto dynamic = a.Read().DynamicView();                     // expected-warning {{temporary whose address}}
        const real &element = a.Read().At(0, 0);                   // expected-warning {{temporary bound to local reference}}
        auto both = pair.Read().View();                            // expected-warning {{temporary whose address}}
        auto typedPair = pair.ReadCombined().View<R::TableRows>(); // expected-warning {{temporary whose address}}
        auto dynamicPair = pair.Read().DynamicView();              // expected-warning {{temporary whose address}}

        const auto scalar = a.Read().View()(0, 0);
        const auto checked = a.Read().At(0, 0);
        a.Write().At(0, 0) = checked;
        const auto read = buffer.Read();
        auto retained = read.View<real>();
        // A lease owns its pin even when acquired through a temporary handle.
        const auto lease = R::Array<real>(a).Read();
        auto projected = lease.View<R::TableRows>().DynamicView();
        const auto combined = pair.Read();
        auto held = combined.View();
    }

    void CheckHostProjections(R::Buffer &buffer, R::Array<real> &a, const R::ArrayPair<real> &pair)
    {
        auto row = a.Read().BorrowRow(0);                           // expected-warning {{temporary whose address}}
        auto typed = a.Write().BorrowRow<R::FixedRows<2>, true>(0); // expected-warning {{temporary whose address}}
        auto both = pair.ReadCombined().BorrowRow(0);               // expected-warning {{temporary whose address}}
        auto ptr = a.Read().BorrowData();                           // expected-warning {{temporary whose address}}
        auto rowPtr = a.Write().BorrowData(0);                      // expected-warning {{temporary whose address}}
        auto flat = buffer.Read().BorrowData<real>();               // expected-warning {{temporary whose address}}
        auto out = buffer.Write().BorrowData<real>();               // expected-warning {{temporary whose address}}
        const auto &ref = a.Read().BorrowElement(0, 0);             // expected-warning {{temporary bound to local reference}}
        auto &nested = BorrowElement(a.Write().BorrowRow(0), 0);    // expected-warning {{temporary bound to local reference}}

        const auto scalar = BorrowElement(a.Read().BorrowRow(0), 0);
        const auto read = a.Read();
        const auto kept = read.BorrowRow<R::FixedRows<2>, true>(0);
        const auto &item = BorrowElement(read.BorrowRow(0), 0);
        const auto pointer = read.BorrowData(0);
        const auto combined = pair.Read();
        const auto ghost = combined.BorrowRow(1);
        const auto flatRead = buffer.Read();
        const auto data = flatRead.BorrowData<real>();
    }

    void CheckMetadataAndProjections(const R::Array<real> &a, const R::ArrayPair<real> &pair)
    {
        using Metadata = R::MetadataBuffer<index>;
        const std::vector<index> indices{1, 2};
        const auto device = R::Device::Host();
        const auto &offsets = R::RowLayout::Ragged({1, 2}).Offsets();         // expected-warning {{temporary bound to local reference}}
        const auto &sizes = R::RowLayout::Padded({1, 2}, 2).Sizes();          // expected-warning {{temporary bound to local reference}}
        const auto &provider = R::StreamEvent{}.Provider();                   // expected-warning {{temporary bound to local reference}}
        auto projected = R::ProjectKernelView<R::TableRows>(a.Read().View()); // expected-warning {{temporary whose address}}
        auto planes = R::ProjectKernelPair<R::TableRows>(pair.Read().View()); // expected-warning {{temporary whose address}}

        const Metadata metadata(indices);
        // A temporary shallow copy can share storage with a retained publication.
        const auto pinned = Metadata(metadata).HostView();
        const auto owner = R::RowLayout::Ragged({1, 2}).Offsets();
        const auto eventOwner = R::StreamEvent{}.Provider();
        const auto scalar = Metadata(indices)[0];
        const auto span = metadata.HostView();
        const auto published = R::MetadataArrayView(Metadata(metadata), device);
        const auto lease = a.Read();
        const auto both = pair.Read();
        auto table = R::ProjectKernelView<R::TableRows>(lease.View());
        auto held = R::ProjectKernelPair<R::TableRows>(both.View());

        // A named intermediate exposes the actual owner to stock Clang.
        auto row = a.Read().BorrowRow(0); // expected-warning {{temporary whose address}}
        auto it = row.begin();
        auto typed = a.Read().View<R::TableRows>(); // expected-warning {{temporary whose address}}
        auto erased = typed.DynamicView();
        auto valid = lease.BorrowRow(0).begin();
    }

    auto ReturnExpiredRowView(const R::Array<real> &a)
    {
        const auto lease = a.Read();
        return lease.BorrowRow(0); // expected-warning {{address of stack memory}}
    }

    auto ReturnExpiredPointer(const R::Array<real> &a)
    {
        const auto lease = a.Read();
        return lease.BorrowData(); // expected-warning {{address of stack memory}}
    }

    auto ReturnExpiredView(const R::Array<real> &a)
    {
        const auto lease = a.Read();
        return lease.View(); // expected-warning {{address of stack memory}}
    }

    void CheckMesh(Geom::UnstructuredMesh &mesh, const Geom::MeshFacade &facade,
                   const Geom::CellFaceIncidenceStorage &incidence, const Geom::MeshAdjacency &adjacency,
                   Geom::EntityField<real> &field, const Geom::EntitySpace &space)
    {
        auto host = mesh.AcquireRead().HostView();                              // expected-warning {{temporary whose address}}
        auto device = mesh.AcquireRead().DeviceView();                          // expected-warning {{temporary whose address}}
        auto legacy = mesh.AcquireRead().LegacyHostView();                      // expected-warning {{temporary whose address}}
        auto legacyDevice = mesh.AcquireRead().LegacyDeviceView();              // expected-warning {{temporary whose address}}
        const auto &readHost = mesh.AcquireLegacyRead().HostView();             // expected-warning {{temporary bound to local reference}}
        const auto &readDevice = mesh.AcquireLegacyRead().DeviceView();         // expected-warning {{temporary bound to local reference}}
        auto ptr = mesh.AcquireLegacyRead().operator->();                       // expected-warning {{temporary whose address}}
        auto faces = incidence.AcquireRead().View();                            // expected-warning {{temporary whose address}}
        auto relation = adjacency.Read().View();                                // expected-warning {{temporary whose address}}
        auto values = field.Read(space).View();                                 // expected-warning {{temporary whose address}}
        auto writable = field.Write(space).View();                              // expected-warning {{temporary whose address}}
        auto readRow = field.Read(space).BorrowRow(0);                          // expected-warning {{temporary whose address}}
        auto writeRow = field.Write(space).BorrowRow<R::FixedRows<2>, true>(0); // expected-warning {{temporary whose address}}
        auto unified = facade.AcquireRead().HostView();                         // expected-warning {{temporary whose address}}

        const int dimension = mesh.AcquireLegacyRead()->dim;
        const auto read = mesh.AcquireRead();
        auto retained = read.HostView();
        const auto incidenceRead = incidence.AcquireRead();
        auto faceRows = incidenceRead.View();
        const auto facadeRead = facade.AcquireRead();
        auto meshView = facadeRead.HostView();
        const auto links = adjacency.Read();
        auto connected = links.View();
        const auto rows = field.Read(space);
        auto held = rows.View();
        auto boundRow = rows.BorrowRow(0);
    }

    void CheckCartesian(const C::CartesianTreeMesh<3> &tree, const C::CellActivity &activity,
                        const C::CartesianSolidMask<3> &solid)
    {
        auto kernel = tree.AcquireRead().View();           // expected-warning {{temporary whose address}}
        auto host = tree.AcquireRead().HostView();         // expected-warning {{temporary whose address}}
        auto device = tree.AcquireRead().DeviceView();     // expected-warning {{temporary whose address}}
        auto activityView = activity.AcquireRead().View(); // expected-warning {{temporary whose address}}
        auto active = activity.AcquireRead().HostView();   // expected-warning {{temporary whose address}}
        auto solidView = solid.AcquireRead().View();       // expected-warning {{temporary whose address}}
        auto mask = solid.AcquireRead().HostView();        // expected-warning {{temporary whose address}}

        const auto read = tree.AcquireRead();
        auto retained = read.HostView();
        const auto flags = activity.AcquireRead();
        auto activeRows = flags.View();
        const auto solids = solid.AcquireRead();
        auto retainedMask = solids.HostView();
    }

    void CheckMetrics(const CFV::FiniteVolumePlan &fv, const CFV::WallDistanceSamples &wall,
                      const CFV::QuadratureLayout &layout, const CFV::QuadratureLayout &uniformLayout)
    {
        auto topology = fv.AcquireTopologyRead().View();   // expected-warning {{temporary whose address}}
        auto metrics = fv.AcquireRead().View();            // expected-warning {{temporary whose address}}
        auto host = fv.AcquireRead().HostView();           // expected-warning {{temporary whose address}}
        auto solids = fv.AcquireRead().SolidRecords();     // expected-warning {{temporary whose address}}
        auto distance = wall.AcquireRead().View();         // expected-warning {{temporary whose address}}
        auto hostDistance = wall.AcquireRead().HostView(); // expected-warning {{temporary whose address}}
        auto offsets = layout.AcquireRead().StoredView();  // expected-warning {{temporary whose address}}

        const auto read = fv.AcquireRead();
        auto retained = read.HostView();
        const auto topologyRead = fv.AcquireTopologyRead();
        auto faces = topologyRead.View();
        const auto wallRead = wall.AcquireRead();
        auto distances = wallRead.View();
        const auto prefix = layout.AcquireRead();
        auto stored = prefix.StoredView();
        const auto uniform = uniformLayout.AcquireRead().UniformView();
    }

    void CheckReconstruction(const CFV::VariationalReconstructionPlan &vr,
                             const CFV::Detail::CartesianSweepStorage &sweep,
                             const CFV::Detail::CartesianReconstructionBank<3> &bank)
    {
        auto host = vr.AcquireBasisRead().HostView();              // expected-warning {{temporary whose address}}
        const auto &eval = vr.AcquireBasisRead().EvaluationView(); // expected-warning {{temporary bound to local reference}}
        auto placed = vr.AcquireResidentRead().DeviceView();       // expected-warning {{temporary whose address}}
        auto metrics = vr.AcquireResidentRead().MetricView();      // expected-warning {{temporary whose address}}
        auto basis = vr.AcquireResidentRead().BasisView();         // expected-warning {{temporary whose address}}
        auto point = vr.AcquireResidentRead().PointBasisView();    // expected-warning {{temporary whose address}}
        const auto &table = sweep.AcquireRead().View();            // expected-warning {{temporary bound to local reference}}
        const auto &cartesian = bank.AcquireRead().View();         // expected-warning {{temporary bound to local reference}}

        const auto read = vr.AcquireBasisRead();
        const auto &retained = read.EvaluationView();
        const auto resident = vr.AcquireResidentRead();
        auto operands = resident.DeviceView();
        const auto storage = sweep.AcquireRead();
        const auto &rows = storage.View();
        const auto bankRead = bank.AcquireRead();
        const auto &coefficients = bankRead.View();
    }
}
