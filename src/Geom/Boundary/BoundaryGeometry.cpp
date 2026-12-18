#include "BoundaryGeometryData.hpp"
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <limits>
#include <cmath>
#include <set>

namespace DNDS::Geom
{
    BoundaryGeometry BoundaryGeometry::FromOwnedPatchUnion(
        int dimension, Runtime::Array<real> coordinates,
        std::shared_ptr<Runtime::CommunicationContext> context)
    {
        DNDS_check_throw_info(context, "owned boundary patches require a common communication context");
        context->LocalStage([&]
                            { DNDS_check_throw_info((dimension == 2 || dimension == 3) && coordinates.IsValid() &&
                                                        coordinates.GetDevice() == Runtime::Device::Host() &&
                                                        coordinates.Layout().Kind() == Runtime::RowLayoutKind::Table &&
                                                        coordinates.Layout().Width() == 3 * dimension,
                                                    "owned boundary patches require compact xyz Line2/Tri3 rows"); });
        Setup::AgreeControl(context, std::array<uint64_t, 1>{uint64_t(dimension)});
        const MPIInfo mpi(context->Communicator());
        const auto counts = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{uint64_t(coordinates.RowCount())});
        index first = 0, total = 0;
        context->LocalStage([&]
                            {
            for (int rank = 0; rank < mpi.size; ++rank)
            {
                DNDS_check_throw_info(counts[size_t(rank)][0] <= uint64_t(INT64_MAX - total), "boundary patch count overflow");
                if (rank == mpi.rank) first = total;
                total += index(counts[size_t(rank)][0]);
            } });
        std::array<real, 3> lower, upper;
        lower.fill(std::numeric_limits<real>::infinity());
        upper.fill(-std::numeric_limits<real>::infinity());
        std::shared_ptr<Detail::BoundaryGeometryData> data;
        context->LocalStage([&]
                            {
            data = std::make_shared<Detail::BoundaryGeometryData>();
            data->dimension = dimension;
            data->supportsClassification = false;
            data->distribution = context;
            data->globalPrimitives = data->globalSourceElements = total;
            data->coordinates = std::move(coordinates);
            const index rows = data->coordinates.RowCount();
            data->records = Runtime::Array<index>(Runtime::RowLayout::Dense(rows, 7));
            data->errors = Runtime::Array<real>(Runtime::RowLayout::Dense(rows, 1));
            const auto points = data->coordinates.Read();
            auto records = data->records.Write();
            auto errors = data->errors.Write();
            for (index row = 0; row < rows; ++row)
            {
                auto record = records.BorrowRow(row);
                record[0] = record[1] = first + row;
                record[2] = record[3] = record[4] = 0;
                record[5] = dimension == 2 ? Elem::Line2 : Elem::Tri3;
                record[6] = 0;
                errors.View()(row, 0) = 0;
                for (int node = 0; node < dimension; ++node)
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const real value = points.View()(row, 3 * node + axis);
                        DNDS_check_throw_info(std::isfinite(value), "nonfinite owned boundary coordinate");
                        lower[size_t(axis)] = std::min(lower[size_t(axis)], value);
                        upper[size_t(axis)] = std::max(upper[size_t(axis)], value);
                    }
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<real>{lower.data(), 3}, mpi.comm);
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{upper.data(), 3}, mpi.comm);
        std::optional<BoundaryGeometry> result;
        context->LocalStage([&]
                            {
            BoundaryBody body;
            body.id = 0;
            body.name = "owned patch union";
            body.primitives = total;
            for (int axis = 0; axis < 3; ++axis)
            {
                body.lower[axis] = total ? lower[size_t(axis)] : 0;
                body.upper[axis] = total ? upper[size_t(axis)] : 0;
            }
            data->bodies.push_back(std::move(body));
            result.emplace(Detail::BoundaryGeometryBuilder::Publish(std::move(data))); });
        return std::move(*result);
    }

    BoundaryGeometry Detail::BoundaryGeometryBuilder::Publish(std::shared_ptr<BoundaryGeometryData> data)
    {
        DNDS_check_throw_info(data && (data->dimension == 2 || data->dimension == 3), "invalid boundary physical dimension");
        const index rows = data->records.RowCount();
        DNDS_check_throw_info(data->globalPrimitives >= rows && data->globalSourceElements >= 0 &&
                                  data->records.GetDevice() == Runtime::Device::Host() &&
                                  data->coordinates.GetDevice() == Runtime::Device::Host() && data->errors.GetDevice() == Runtime::Device::Host() &&
                                  data->records.Layout().Kind() == Runtime::RowLayoutKind::Table && data->records.Layout().Width() == 7 &&
                                  data->coordinates.Layout().Kind() == Runtime::RowLayoutKind::Table && data->coordinates.Layout().Width() == 3 * data->dimension &&
                                  data->errors.Layout().Kind() == Runtime::RowLayoutKind::Table && data->errors.Layout().Width() == 1 &&
                                  data->coordinates.RowCount() == rows && data->errors.RowCount() == rows,
                              "invalid boundary Runtime record shapes");
        data->recordRead.emplace(data->records.Read());
        data->coordinateRead.emplace(data->coordinates.Read());
        data->errorRead.emplace(data->errors.Read());
        const auto records = data->recordRead->View();
        const auto errors = data->errorRead->View();
        std::set<index> ids;
        for (index row = 0; row < rows; ++row)
        {
            DNDS_check_throw_info(records(row, 0) >= 0 && records(row, 0) < data->globalPrimitives && ids.insert(records(row, 0)).second,
                                  "duplicate or out-of-range boundary primitive ID");
            DNDS_check_throw_info(std::isfinite(errors(row, 0)) && errors(row, 0) >= 0, "invalid boundary representation error");
            const auto measure = ElementsGeometry::SurfaceSimplexMeasure(
                ElementsGeometry::P1GeometryView(data->dimension == 2 ? Elem::Line2 : Elem::Tri3,
                                                 data->coordinateRead->View()[row].data(), data->dimension));
            DNDS_check_throw_info(std::isfinite(measure.upper) && measure.upper > 0,
                                  "degenerate or unrepresentable boundary primitive measure");
        }
        return BoundaryGeometry(std::move(data));
    }

    bool BoundaryGeometry::SupportsClassification() const { return _data->supportsClassification; }
    int BoundaryGeometry::PhysicalDimension() const { return _data->dimension; }
    index BoundaryGeometry::Size() const { return _data->records.RowCount(); }
    index BoundaryGeometry::GlobalPrimitiveCount() const { return _data->globalPrimitives; }
    index BoundaryGeometry::GlobalSourceElementCount() const { return _data->globalSourceElements; }
    const std::vector<BoundaryLabel> &BoundaryGeometry::Labels() const { return _data->labels; }
    const std::vector<BoundaryBody> &BoundaryGeometry::Bodies() const { return _data->bodies; }
    BoundaryPrimitive BoundaryGeometry::Primitive(index row) const
    {
        DNDS_check_throw_info(row >= 0 && row < Size(), "boundary row outside snapshot");
        const auto values = _data->recordRead->BorrowRow(row);
        return {values[0], values[1], values[2], values[3], values[4], Elem::ElemType(values[5]), values[6]};
    }
    ElementGeometryView BoundaryGeometry::Geometry(index row) const
    {
        DNDS_check_throw_info(row >= 0 && row < Size(), "boundary row outside snapshot");
        return {_data->dimension == 2 ? Elem::Line2 : Elem::Tri3, _data->coordinateRead->View()[row].data(), _data->dimension};
    }
    real BoundaryGeometry::RepresentationError(index row) const
    {
        DNDS_check_throw_info(row >= 0 && row < Size(), "boundary row outside snapshot");
        return _data->errorRead->View()(row, 0);
    }
    const Runtime::Array<index> &BoundaryGeometry::Records() const { return _data->records; }
    const Runtime::Array<real> &BoundaryGeometry::Coordinates() const { return _data->coordinates; }
    const Runtime::Array<real> &BoundaryGeometry::RepresentationErrors() const { return _data->errors; }
    bool BoundaryGeometry::IsDistributed() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return bool(_data->distribution);
    }
    std::shared_ptr<const void> BoundaryGeometry::Publication() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return _data;
    }
    std::shared_ptr<Runtime::CommunicationContext> BoundaryGeometry::DistributionContext() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return _data->distribution;
    }
    void BoundaryGeometry::ValidateDistributedFor(const Runtime::CommunicationContext &context) const
    {
        DNDS_check_throw_info(_data && _data->distribution, "distributed boundary queries require collectively assigned owned rows, not serial or replicated input");
        int relation = MPI_UNEQUAL;
        DNDS_check_throw_info(MPI_Comm_compare(_data->distribution->Communicator(), context.Communicator(), &relation) == MPI_SUCCESS &&
                                  (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                              "boundary ownership context has different ranks or ordering");
    }
}
