#include "CartesianSolidBatch.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <sstream>

namespace DNDS::Geom::Cartesian
{
    struct CartesianSolidBatch::Batch : Setup::MeshMember
    {
        using Local = std::variant<CartesianSolidMask<2>::LocalPreparation, CartesianSolidMask<3>::LocalPreparation>;
        Slot::value_type &request;
        Local local;
        std::string inventory;

        explicit Batch(Slot::value_type &input)
            : MeshMember(std::visit([](const auto &job)
                                    { return MPIInfo(job.space.Mesh().Topology().Context()->Communicator()); }, input)),
              request(input)
        {
            std::visit([&](auto &job)
                       { Prepare(job); }, request);
        }
        const std::string &Describe() const { return inventory; }

        template <int dim>
        DNDS_LOCAL_OPERATOR void Prepare(Input<dim> &job)
        {
            using Solid = CartesianSolidMask<dim>;
            DNDS_check_throw_info(job.records ? job.bodies.empty() : !job.certifiedRows,
                                  "prescribed solid records and body certificates are exclusive");
            local.template emplace<typename Solid::LocalPreparation>(
                Solid::PrepareLocal(job.space, job.bodies, job.guards, job.records, job.certifiedRows));
            const auto &mesh = job.space.Mesh();
            mesh.Root().Validate();
            std::ostringstream out;
            auto number = [&](uint64_t value)
            { out << value << ','; };
            auto str = [&](const std::string &value)
            { out << value.size() << ':' << value; };
            number(dim);
            number(mesh.Topology().Generation());
            number(job.guards.generation);
            number(bool(job.records));
            number(job.certifiedRows);
            for (const auto value : mesh.Root().origin)
                number(SolidDetail::Bits(value));
            for (const auto &row : mesh.Root().axes)
                for (const auto value : row)
                    number(SolidDetail::Bits(value));
            number(SolidDetail::Bits(mesh.Root().side));
            number(SolidDetail::Bits(job.guards.maximumHoleVolumeFraction));
            number(SolidDetail::Bits(job.guards.minimumActiveVolumeFraction));
            number(job.bodies.size());
            for (const auto &body : job.bodies)
            {
                number(body.id);
                number(body.zone);
                number(body.version);
                number(bool(body.faceZone));
                for (const auto value : SolidDetail::BoxControl(body.support))
                    number(value);
                str(body.definition);
                str(body.faceZoneDefinition);
            }
            number(job.guards.requiredFluidProbes.size());
            for (const auto &point : job.guards.requiredFluidProbes)
                for (int axis = 0; axis < 3; ++axis)
                    number(SolidDetail::Bits(point[axis]));
            inventory = out.str();
        }

        template <int dim>
        DNDS_LOCAL_OPERATOR static CartesianSolidMask<dim> Publish(Input<dim> &job, typename CartesianSolidMask<dim>::LocalPreparation &local,
                                                                   const Runtime::Array<SolidCellRecord>::ReadLease &ghosts, index offset)
        {
            using Solid = CartesianSolidMask<dim>;
            const auto &space = job.space;
            const auto &cells = space.Cells();
            auto records = Runtime::BuildArrayRows<SolidCellRecord>(size_t(cells.NumLocal()), [](size_t)
                                                                    { return size_t(1); }, [&](size_t row, auto out)
                                                                    { out[0] = index(row) < cells.NumOwned() ? local.records[row] : ghosts.BorrowElement(offset + index(row) - cells.NumOwned(), 0); }, 1);
            records.SetName("Geom/Cartesian/SolidMask/localCellRecords", DNDS_ALLOCATION_SITE());
            auto masks = std::make_shared<const typename Solid::Masks>(space, local.active, std::move(records), std::move(job.bodies), local.summary, job.guards.generation);
            auto active = std::move(local.active);
            active.resize(size_t(cells.NumLocal()));
            for (index row = cells.NumOwned(); row < cells.NumLocal(); ++row)
                active[size_t(row)] = ghosts.BorrowElement(offset + row - cells.NumOwned(), 0).IsActive();
            auto faces = Solid::ClassifyRecords(space, masks, active);
            return Solid(std::make_shared<const typename Solid::State>(std::move(masks), std::move(faces)));
        }
    };

    std::vector<CartesianSolidBatch::Mask> CartesianSolidBatch::Build(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                                                      std::vector<Slot> slots)
    {
        DNDS_check_throw_info(control, "missing solid batch control communicator");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Batch> batch(mpi, control, slots);
        if (slots.empty())
            return {};
        std::vector<Setup::EntityHaloBatch::Space> spaces;
        std::vector<uint64_t> totals;
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(slots.size() <= size_t(INT_MAX) / 6, "too many solid batch slots");
            spaces.resize(slots.size()); totals.resize(slots.size() * 6);
            for (Batch &member : batch.members)
                std::visit([&](auto &job) {
                    spaces[member.slot] = {std::cref(job.space.Cells()), member.mpi.comm};
                    using Solid = CartesianSolidMask<std::decay_t<decltype(job)>::dimension>;
                    const auto &local = std::get<typename Solid::LocalPreparation>(member.local);
                    std::copy(local.summary.cells.begin(), local.summary.cells.end(), totals.begin() + member.slot * 6);
                    std::copy(local.summary.volumeUnits.begin(), local.summary.volumeUnits.end(), totals.begin() + member.slot * 6 + 3);
                }, member.request); });
        if (!totals.empty())
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{totals.data(), totals.size()}, mpi.comm);
        MPI::LocalStage(mpi, [&]
                        {
            for (Batch &member : batch.members)
                std::visit([&](auto &job) {
                    using Solid = CartesianSolidMask<std::decay_t<decltype(job)>::dimension>;
                    auto &local = std::get<typename Solid::LocalPreparation>(member.local);
                    std::copy_n(totals.begin() + member.slot * 6, 3, local.summary.cells.begin());
                    std::copy_n(totals.begin() + member.slot * 6 + 3, 3, local.summary.volumeUnits.begin());
                    Solid::CheckSummary(job.space, job.bodies, job.guards, local.summary);
                }, member.request); });
        const auto route = Setup::EntityHaloBatch::Compile(control, spaces);
        Runtime::Array<SolidCellRecord> source;
        MPI::LocalStage(mpi, [&]
                        {
            source = Runtime::Array<SolidCellRecord>(Runtime::RowLayout::Dense(size_t(route.SourceRows()), 1));
            auto write = source.Write();
            index row = 0;
            for (Batch &member : batch.members)
                std::visit([&](auto &job) {
                    using Solid = CartesianSolidMask<std::decay_t<decltype(job)>::dimension>;
                    const auto &local = std::get<typename Solid::LocalPreparation>(member.local);
                    for (const auto &record : local.records) write.BorrowElement(row++, 0) = record;
                }, member.request);
            DNDS_check_throw_info(row == route.SourceRows(), "solid batch owned row extent mismatch"); });
        const auto ghosts = Setup::Transfer(route, source);
        std::vector<Mask> result;
        MPI::LocalStage(mpi, [&]
                        {
            const auto read = ghosts.Read();
            result.resize(slots.size());
            index offset = 0;
            for (Batch &member : batch.members)
                std::visit([&](auto &job) {
                    using Solid = CartesianSolidMask<std::decay_t<decltype(job)>::dimension>;
                    auto &local = std::get<typename Solid::LocalPreparation>(member.local);
                    result[member.slot].emplace(Batch::Publish(job, local, read, offset));
                    offset += job.space.Cells().NumLocal() - job.space.Cells().NumOwned();
                }, member.request);
            DNDS_check_throw_info(offset == ghosts.RowCount(), "solid batch ghost row extent mismatch"); });
        return result;
    }

    template <int dim>
    CartesianSolidMask<dim> CartesianSolidMask<dim>::PrepareImpl(
        CartesianCellSpace<dim> space, std::vector<SolidBodyCertificate> bodies, SolidGuardSettings guards,
        OptionalRef<const std::vector<SolidCellRecord>> records, bool certifiedRows)
    {
        using Batch = CartesianSolidBatch;
        const auto context = space.Mesh().Topology().Context();
        std::vector<Batch::Slot> slots;
        slots.emplace_back(std::in_place, Batch::Input<dim>{space, std::move(bodies), std::move(guards), records, certifiedRows});
        auto result = Batch::Build(context, std::move(slots));
        return std::get<CartesianSolidMask<dim>>(std::move(*result.front()));
    }
    template CartesianSolidMask<2> CartesianSolidMask<2>::PrepareImpl(CartesianCellSpace<2>, std::vector<SolidBodyCertificate>, SolidGuardSettings, OptionalRef<const std::vector<SolidCellRecord>>, bool);
    template CartesianSolidMask<3> CartesianSolidMask<3>::PrepareImpl(CartesianCellSpace<3>, std::vector<SolidBodyCertificate>, SolidGuardSettings, OptionalRef<const std::vector<SolidCellRecord>>, bool);
}
