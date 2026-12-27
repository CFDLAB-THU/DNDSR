#include "StationaryWallRefinement.hpp"
#include "StationaryWallSupport.hpp"
#include "DNDS/Core/OMP.hpp"
#include "CartesianSolidBatch.hpp"
#include "CartesianSpaceBatch.hpp"
#include "Geom/DyadicTree/ConstructionBatch.hpp"
#include "Geom/DyadicTree/LeafContacts.hpp"

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        template <int dim>
        DNDS_LOCAL_OPERATOR std::vector<SolidCellRecord> RefineCertificates(const CartesianCellSpace<dim> &before,
                                                                            const CartesianCellSpace<dim> &after,
                                                                            const CartesianSolidMask<dim> &certified,
                                                                            const StationaryWallSupport &support)
        {
            const auto &oldTree = before.Mesh().Topology();
            const auto &tree = after.Mesh().Topology();
            const auto &root = after.Mesh().Root();
            const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
            const auto oldRecords = certified.AcquireRead();
            std::vector<SolidCellRecord> records;
            {
                DNDS_check_throw_info(oldTree.Directory().Cuts() == tree.Directory().Cuts(),
                                      "wall certificate refinement changed ownership");
                struct ChildContact
                {
                    index row;
                    real parentSide;
                };
                std::vector<ChildContact> contacts;
                records.resize(size_t(tree.OwnedCount()));
                index childRow = 0;
                const auto old = oldRecords.HostView();
                for (index parentRow = 0; parentRow < oldTree.OwnedCount(); ++parentRow)
                {
                    const auto parent = oldTree.OwnedNode(parentRow);
                    const auto side = oldTree.Topology().Side(parent);
                    const auto inherited = old.Record(parentRow);
                    const auto first = childRow;
                    for (; childRow < tree.OwnedCount(); ++childRow)
                    {
                        const auto child = tree.OwnedNode(childRow);
                        bool covered = child.level >= parent.level;
                        for (int axis = 0; axis < dim; ++axis)
                            covered = covered && child.anchor[axis] >= parent.anchor[axis] &&
                                      child.anchor[axis] < parent.anchor[axis] + side;
                        if (!covered)
                            break;
                        records[size_t(childRow)] = inherited;
                        if (inherited.kind == SolidCellKind::ForcingBand && child != parent)
                            contacts.push_back({childRow, std::ldexp(root.side, -int(parent.level))});
                    }
                    DNDS_check_throw_info(childRow > first, "wall refinement lost an owned parent certificate");
                }
                DNDS_check_throw_info(childRow == tree.OwnedCount(), "refined leaf lacks an owned source certificate");
                OMP::ForSetupRows(0, index(contacts.size()), [&](index i)
                                  {
                    const auto &entry = contacts[size_t(i)];
                    const auto key = tree.OwnedNode(entry.row);
                    auto &record = records[size_t(entry.row)];
                    const auto relation = support.CertifyRefinedBox(geometry.CellBounds(key),
                                                                    geometry.ExactSample(key, 1u << dim), entry.parentSide);
                    if (relation == RegionBoxRelation::Outside) record = {};
                    else if (relation == RegionBoxRelation::Inside) record.kind = SolidCellKind::Hole; });
            }
            return records;
        }
    }

    namespace
    {
        template <int dim>
        struct Lane
        {
            using Input = StationaryRefinementBatch::Input<dim>;
            Input input;
            SolidGuardSettings guards;
            StationaryWallRefinement scan;
            std::optional<DyadicTree::DistributedDyadicTree<dim>> tree;
            DyadicTree::LeafFaceContacts<dim> faces;
            DyadicTree::TreeQueryCounters counters;
            std::vector<uint8_t> marks;
            std::vector<SolidCellRecord> records;
            std::optional<CartesianCellSpace<dim>> next;
            bool active = true, balancing = false;
            unsigned balanceRounds = 0;
            int pass = 0;
            explicit Lane(const Input &r) : input(r)
            {
                const auto &settings = input.settings;
                const auto &tree = input.mesh.space.Mesh().Topology();
                DNDS_check_throw_info(input.mesh.wall && settings.wall.bodies.size() == 1 &&
                                          unsigned(settings.wallRefinement.maximumLevel) <= tree.Topology().Height(),
                                      "stationary IBM wall refinement needs one imported body and a level within the actual tree lattice");
                guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
                guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
                for (const auto &point : settings.requiredFluidProbes)
                    guards.requiredFluidProbes.emplace_back(point[0], point[1], point[2]);
            }
        };
    }

    void StationaryRefinementBatch::Run(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                        const std::vector<Slot> &slots)
    {
        DNDS_check_throw_info(control, "stationary wall refinement needs a control context");
        using Construction = DyadicTree::ConstructionBatch;
        using Contacts = DyadicTree::LeafContacts;
        const MPIInfo mpi(control->Communicator());
        using Local = std::optional<std::variant<Lane<2>, Lane<3>>>;
        std::vector<Local> lanes;
        std::vector<Diagnostics::SetupProgress::Scope> stages;
        MPI::LocalStage(mpi, [&]
                        {
            lanes.resize(slots.size());
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i]) std::visit([&](const auto &r) {
                    if (r.settings.wallRefinement.maximumLevel < 0) return;
                    using Mesh = std::decay_t<decltype(r.mesh)>;
                    constexpr int dim = std::is_same_v<Mesh, StaticMesh<2>> ? 2 : 3;
                    lanes[i].emplace(std::in_place_type<Lane<dim>>, r);
                    stages.emplace_back(r.progress.Stage("mesh/IBM-wall-refinement"));
                }, *slots[i]); });
        for (;;)
        {
            std::vector<StationarySupportBatch::Slot> requests(slots.size());
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                    std::visit([&](auto &l) {
                        if (!l.active) return;
                        constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                        const auto &body = l.input.settings.wall.bodies.front();
                        requests[i].emplace(StationarySupportBatch::Input<dim>{l.input.mesh.space, l.input.mesh.solid,
                            *l.input.mesh.wall, body.id, body.zone, size_t(l.input.settings.wall.maximumFacetsPerRound)});
                    }, *lanes[i]); });
            auto support = StationarySupportBatch::Build(control, requests);
            std::vector<CartesianSolidBatch::Slot> masks(slots.size());
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                    std::visit([&](auto &l) {
                        if (!l.active) return;
                        constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                        masks[i].emplace(CartesianSolidBatch::Input<dim>{l.input.mesh.space, {}, l.guards,
                            std::cref(support[i]->Centers()), false});
                    }, *lanes[i]); });
            auto numerical = CartesianSolidBatch::Build(control, std::move(masks));
            std::vector<index> counts(slots.size() * 4);
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                    std::visit([&](auto &l) {
                        if (!l.active) return;
                        constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                        const auto &s = l.input.settings;
                        l.scan = support[i]->MarkFacesForRefinementLocal(l.input.mesh.space,
                            std::get<CartesianSolidMask<dim>>(*numerical[i]), unsigned(s.wallRefinement.maximumLevel),
                            s.wallRefinement.fluxOrder, s.wallRefinement.reconstructionOrder, s.wall.requireInteriorFaceVisibility);
                        counts[4*i] = l.input.mesh.space.Mesh().Topology().OwnedCount();
                        counts[4*i+1] = l.scan.failedFaces;
                        counts[4*i+2] = l.scan.atMaximumLevel;
                        counts[4*i+3] = index(std::count(l.scan.owned.begin(), l.scan.owned.end(), uint8_t(1)));
                    }, *lanes[i]); });
            if (!counts.empty())
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{counts.data(), counts.size()}, mpi.comm);
            int pending = 0;
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                    std::visit([&](auto &l) {
                        if (!l.active) return;
                        const auto &refine = l.input.settings.wallRefinement;
                        const auto &tree = l.input.mesh.space.Mesh().Topology();
                        if (!tree.Rank()) log() << "IBM wall refinement pass " << l.pass << ": leaves=" << counts[4*i]
                            << " failed-face checks=" << counts[4*i+1] << " at maximum level=" << counts[4*i+2]
                            << " marked leaves=" << counts[4*i+3] << std::endl;
                        if (!counts[4*i+1]) { l.active = false; return; }
                        DNDS_check_throw_info(counts[4*i+2] == 0 && counts[4*i+3] > 0 && l.pass < refine.maximumPasses,
                            "stationary IBM face checks still fail at the allowed refinement limit" +
                            (l.scan.firstFailure.empty() ? std::string{} : ": " + l.scan.firstFailure));
                        l.tree.emplace(tree); l.marks = l.scan.owned; l.balancing = true; l.balanceRounds = 0; pending = 1;
                    }, *lanes[i]); });
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(pending, mpi.comm))
                return;
            auto split = [&]
            {
                std::vector<Construction::Slot> jobs(slots.size());
                MPI::LocalStage(mpi, [&]
                                {
                    for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                        std::visit([&](auto &l) {
                            if (!l.balancing) return;
                            constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                            DyadicTree::ConstructionPolicy policy; policy.mode = DyadicTree::ConstructionMode::Never;
                            jobs[i].emplace(Construction::Request<dim>{*l.tree, l.marks, policy});
                        }, *lanes[i]); });
                auto result = Construction::Split(control, jobs);
                MPI::LocalStage(mpi, [&]
                                {
                    for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i] && result[i])
                        std::visit([&](auto &l) {
                            constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                            l.tree = std::get<DyadicTree::DistributedDyadicTree<dim>>(std::move(result[i]->tree));
                        }, *lanes[i]); });
            };
            split();
            for (;;)
            {
                std::vector<Contacts::Slot> jobs(slots.size());
                MPI::LocalStage(mpi, [&]
                                {
                    for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                        std::visit([&](auto &l) {
                            if (!l.balancing) return;
                            constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                            l.faces = {};
                            jobs[i].emplace(Contacts::Input<dim>{*l.tree, StaticBalance(l.input.settings), 0, 65536,
                                l.counters, l.marks, std::ref(l.faces)});
                        }, *lanes[i]); });
                Contacts::Build(control, jobs);
                std::vector<index> changes(slots.size());
                MPI::LocalStage(mpi, [&]
                                {
                    for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                        std::visit([&](auto &l) { if (l.balancing) changes[i] = std::count(l.marks.begin(), l.marks.end(), uint8_t(1)); }, *lanes[i]); });
                if (!changes.empty())
                    MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{changes.data(), changes.size()}, mpi.comm);
                pending = 0;
                MPI::LocalStage(mpi, [&]
                                {
                    for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                        std::visit([&](auto &l) {
                            if (!l.balancing) return;
                            if (!changes[i]) { l.balancing = false; return; }
                            DNDS_check_throw_info(l.balanceRounds++ < l.tree->Topology().Height(), "tree balance did not converge within the declared round budget");
                            pending = 1;
                        }, *lanes[i]); });
                if (!MPI::AllreduceValue<MPI::Reduction::Max>(pending, mpi.comm))
                    break;
                split();
            }
            // The old rebuild checked periodic face balance separately after
            // the nonperiodic repair. Preserve that admission and retain the
            // resulting face contacts for fresh space publication.
            std::vector<Contacts::Slot> finalContacts(slots.size());
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                    std::visit([&](auto &l) {
                        if (!l.active) return;
                        constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                        l.faces = {};
                        finalContacts[i].emplace(Contacts::Input<dim>{*l.tree, DyadicTree::BalanceMode::Face,
                            l.input.mesh.space.Mesh().Periodic().Mask(), 65536, l.counters, l.marks, std::ref(l.faces)});
                    }, *lanes[i]); });
            Contacts::Build(control, finalContacts);
            MPI::LocalStage(mpi, [&]
                            {
                for (auto &lane : lanes) if (lane)
                    std::visit([&](auto &l) {
                        if (l.active) DNDS_check_throw_info(std::count(l.marks.begin(), l.marks.end(), uint8_t(1)) == 0,
                            "tree balance did not converge within the declared round budget");
                    }, *lane); });
            std::vector<CartesianSpaceBatch::FreshSlot> fresh(slots.size());
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                    std::visit([&](auto &l) {
                        if (!l.active) return;
                        constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                        const auto &old = l.input.mesh.space.Mesh();
                        fresh[i].emplace(CartesianSpaceBatch::Fresh<dim>{*l.tree, old.Root(), old.BoundaryZones(), old.Periodic(), l.faces});
                    }, *lanes[i]); });
            auto spaces = CartesianSpaceBatch::BuildFresh(control, fresh);
            masks.clear();
            masks.resize(slots.size());
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                    std::visit([&](auto &l) {
                        if (!l.active) return;
                        constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                        l.next.emplace(std::get<CartesianCellSpace<dim>>(std::move(*spaces[i])));
                        l.guards.generation = l.input.mesh.solid.Generation() + 1;
                        l.records = RefineCertificates(l.input.mesh.space, *l.next, l.input.mesh.solid, *support[i]);
                        masks[i].emplace(CartesianSolidBatch::Input<dim>{*l.next, {}, l.guards, std::cref(l.records), true});
                    }, *lanes[i]); });
            auto certified = CartesianSolidBatch::Build(control, std::move(masks));
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < lanes.size(); ++i) if (lanes[i])
                    std::visit([&](auto &l) {
                        if (!l.active) return;
                        constexpr int dim = std::is_same_v<std::decay_t<decltype(l)>, Lane<2>> ? 2 : 3;
                        l.input.mesh.solid = std::get<CartesianSolidMask<dim>>(std::move(*certified[i]));
                        l.input.mesh.space = std::move(*l.next); l.next.reset(); l.tree.reset(); ++l.pass;
                    }, *lanes[i]); });
        }
    }

    template <int dim>
    void RefineStationaryWall(StaticMesh<dim> &mesh, const CartesianInput::CartesianMeshSettings &settings,
                              Diagnostics::SetupProgress progress)
    {
        StationaryRefinementBatch::Run(mesh.space.Mesh().Topology().Context(),
                                       {StationaryRefinementBatch::Input<dim>{mesh, settings, progress}});
    }

    template void RefineStationaryWall(StaticMesh<2> &, const CartesianInput::CartesianMeshSettings &, Diagnostics::SetupProgress);
    template void RefineStationaryWall(StaticMesh<3> &, const CartesianInput::CartesianMeshSettings &, Diagnostics::SetupProgress);
}
