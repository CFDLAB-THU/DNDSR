#include "CartesianArchiveBatch.hpp"
#include "Geom/DyadicTree/ConstructionBatch.hpp"
#include "Geom/DyadicTree/LeafContacts.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        namespace D = DyadicTree;
        using Archive = CartesianArchiveBatch;
        using Trees = D::ConstructionBatch;
        using Contacts = D::LeafContacts;

        template <int dim>
        Archive::Image<dim> ReadImage(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                      const Serializer::SerializerBaseSSP &serializer, Serializer::ArrayGlobalOffset partition,
                                      D::BalanceMode minimum)
        {
            auto rows = TreeArchiveDetail::ReadRows<dim>(MPIInfo(context->Communicator()), serializer, "cartesian_tree", partition);
            auto solid = CartesianSolidSnapshot<dim>::ReadArchive(context, serializer, "cartesian_solid", partition);
            return {context, std::move(rows), std::move(solid), minimum};
        }

        template <int dim>
        struct Replay
        {
            Archive::Image<dim> &input;
            D::LeafFaceContacts<dim> faces;
            D::TreeQueryCounters counters;
            std::vector<uint8_t> marks;
            explicit Replay(Archive::Image<dim> &input) : input(input) {}

            DNDS_LOCAL_OPERATOR void Validate(Trees::OwnedSlot &keys)
            {
                const auto &rows = input.rows;
                DNDS_check_throw_info(input.minimum >= D::BalanceMode::Face && input.minimum <= D::BalanceMode::Full,
                                      "invalid requested tree balance");
                DNDS_check_throw_info(rows.holes.RowCount() == input.solid.NumOwned(), "tree and solid archive row counts differ");
                const auto holeRead = rows.holes.Read();
                const auto records = input.solid.Records().Read();
                const auto holeView = holeRead.View();
                const auto recordView = records.View();
                OMP::ForSetupRows(0, rows.holes.RowCount(), [&](index row)
                                  { DNDS_check_throw_info(holeView(row, 0) == !recordView(row, 0).IsActive(),
                                                          "tree archive hole flag disagrees with the complete solid record"); });
                keys.emplace(Trees::Owned{input.context, dim, rows.height, rows.order, rows.generation, std::move(input.rows.keys)});
            }

            DNDS_LOCAL_OPERATOR void Scan(const Trees::Tree &tree, Contacts::Slot &slot)
            {
                const auto &rows = input.rows;
                slot.emplace(Contacts::Input<dim>{std::get<D::DistributedDyadicTree<dim>>(tree), std::max(rows.mode, input.minimum),
                                                  rows.periodic.Mask(), 65536, counters, marks, std::ref(faces)});
            }

            DNDS_LOCAL_OPERATOR void Accept(const Trees::Tree &tree, CartesianSpaceBatch::FreshSlot &slot,
                                            CartesianSolidSnapshotBatch::Snapshot &image)
            {
                DNDS_check_throw_info(std::none_of(marks.begin(), marks.end(), [](uint8_t mark)
                                                   { return mark != 0; }),
                                      "Cartesian archive fails declared or requested 2:1 balance");
                const auto &rows = input.rows;
                slot.emplace(CartesianSpaceBatch::Fresh<dim>{std::get<D::DistributedDyadicTree<dim>>(tree),
                                                             rows.root, rows.zones, rows.periodic, faces});
                image.emplace(std::move(input.solid));
            }
        };
    }

    CartesianArchiveBatch::Slot CartesianArchiveBatch::Read(
        int dimension, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const Serializer::SerializerBaseSSP &serializer, Serializer::ArrayGlobalOffset partition, D::BalanceMode minimum)
    {
        DNDS_check_throw_info(context && (dimension == 2 || dimension == 3), "invalid Cartesian archive input");
        if (dimension == 2)
            return ReadImage<2>(context, serializer, partition, minimum);
        return ReadImage<3>(context, serializer, partition, minimum);
    }

    void CartesianArchiveBatch::Round::Submit(
        const std::shared_ptr<Runtime::CommunicationContext> &control, std::vector<Slot> inputs,
        std::vector<CartesianSpaceBatch::FreshSlot> destinations)
    {
        DNDS_check_throw_info(control, "Cartesian archive requires a control context");
        const MPIInfo mpi(control->Communicator());
        std::vector<std::optional<std::variant<Replay<2>, Replay<3>>>> jobs;
        std::vector<Trees::OwnedSlot> keys;
        std::vector<Contacts::Slot> scans;
        _control = control;
        const bool hasImages = std::any_of(inputs.begin(), inputs.end(), [](const auto &slot)
                                           { return bool(slot); });
        std::array<int, 2> flags{hasImages, destinations.size() != inputs.size()};
        MPI::AllreduceInPlace<MPI::Reduction::Max>(flags, mpi.comm);
        DNDS_check_throw_info(!flags[1], "Cartesian archive and input slot counts differ");
        // The contact objects and trees own the references used by the
        // fresh slots. Keep both until Submit has detached their contents.
        std::vector<std::optional<Trees::Tree>> trees;
        if (flags[0])
        {
            MPI::LocalStage(mpi, [&]
                            {
                keys.resize(inputs.size());
                jobs.resize(inputs.size());
                scans.resize(inputs.size());
                _images.resize(inputs.size());
                for (size_t i = 0; i < inputs.size(); ++i)
                    if (inputs[i])
                        std::visit([&](auto &in) {
                            DNDS_check_throw_info(!destinations[i], "Cartesian slot has both archive and fresh inputs");
                            constexpr int dim = std::decay_t<decltype(in)>::dimension;
                            auto &job = jobs[i].emplace(std::in_place_type<Replay<dim>>, in);
                            std::get<Replay<dim>>(job).Validate(keys[i]);
                        }, *inputs[i]); });
            trees = Trees::Restore(control, std::move(keys));
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < jobs.size(); ++i)
                    if (jobs[i])
                        std::visit([&](auto &job) { job.Scan(*trees[i], scans[i]); }, *jobs[i]); });
            Contacts::Build(control, scans);
            MPI::LocalStage(mpi, [&]
                            {
                for (size_t i = 0; i < jobs.size(); ++i)
                    if (jobs[i])
                        std::visit([&](auto &job) { job.Accept(*trees[i], destinations[i], _images[i]); }, *jobs[i]); });
        }
        _spaces.Submit(control, destinations);
    }

    CartesianArchiveBatch::Output CartesianArchiveBatch::Round::Wait()
    {
        auto spaces = _spaces.Wait();
        if (_images.empty())
        {
            std::vector<CartesianSolidSnapshotBatch::Mask> masks(spaces.size());
            return {std::move(spaces), std::move(masks)};
        }
        // Preserve the strict exact-key and membership test for replay.
        std::vector<CartesianSpaceBatch::Result> archived;
        MPI::LocalStage(MPIInfo(_control->Communicator()), [&]
                        {
            archived.resize(spaces.size());
            for (size_t i = 0; i < spaces.size(); ++i)
                if (_images[i]) archived[i] = spaces[i]; });
        auto masks = CartesianSolidSnapshotBatch::ReplayTargets(_control, archived, _images);
        _images.clear();
        return {std::move(spaces), std::move(masks)};
    }

    CartesianArchiveBatch::Output CartesianArchiveBatch::Restore(
        const std::shared_ptr<Runtime::CommunicationContext> &control, std::vector<Slot> inputs)
    {
        Round round;
        std::vector<CartesianSpaceBatch::FreshSlot> fresh(inputs.size());
        round.Submit(control, std::move(inputs), std::move(fresh));
        return round.Wait();
    }
}
