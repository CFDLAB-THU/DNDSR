#include "CFV/Detail/PrepareImmersedRows.hpp"
#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV::Detail
{
    namespace
    {
        template <class Coordinate>
        Geom::tPoint World(const Coordinate &x)
        {
            Geom::tPoint p = Geom::tPoint::Zero();
            std::copy(x.begin(), x.end(), p.data());
            return p;
        }

        template <int dim, class Visitor>
        ImmersedRows Owners(const CartesianNumericalTopologyView<dim> &topology,
                            const ImmersedConstraints &wall, const char *path, Visitor &&visit)
        {
            static_assert(2 * dim * (1 << (dim - 1)) <= 32);
            const index cells = topology.mesh.ownedCells;
            const index parts = std::min(index(OMP::DistributedThreads()), std::max(cells, index(1)));
            const index stride = cells / parts, remainder = cells % parts;
            std::vector<ImmersedRowBuilder> blocks(static_cast<size_t>(parts));
            OMP::ForSetupRows(0, parts, [&](index part)
                              {
                const index first = part * stride + std::min(part, remainder);
                const index last = first + stride + (part < remainder);
                auto &builder = blocks[size_t(part)];
                for (index cell = first; cell < last; ++cell)
                {
                    ImmersedRow row;
                    row.cell = cell;
                    row.gamma = wall.gamma;
                    const auto count = topology.FaceCount(cell);
                    for (int slot = 0; slot < count; ++slot)
                    {
                        const auto link = topology.FaceInfo(cell, slot);
                        if (link.neighbor != UnInitIndex)
                            continue;
                        const auto it = wall.zones.find(link.zone);
                        if (it == wall.zones.end())
                            continue;
                        DNDS_check_throw_info(topology.RawOther(cell, link.face, slot) != UnInitIndex,
                                              "immersed reconstruction zone on an exterior side");
                        const auto &bc = it->second;
                        DNDS_check_throw_info(!row.wallSlots || (row.law == bc.law && row.rt == bc.gasConstantTimesTemperature),
                                              "refine the gap between distinct immersed boundary laws");
                        row.law = bc.law;
                        row.rt = bc.gasConstantTimesTemperature;
                        row.wallSlots |= 1u << slot;
                    }
                    if (row.wallSlots)
                        visit(builder, row, World(topology.mesh.CellCenter(cell)), topology.mesh.CellSide(cell), count);
                } });
            auto &builder = blocks.front();
            for (index part = 1; part < parts; ++part)
                builder.AppendBlock(std::move(blocks[size_t(part)]));
            auto result = builder.Finish();
            result.rows.SetName(std::string(path) + "/rows", DNDS_ALLOCATION_SITE());
            result.maps.SetName(std::string(path) + "/maps", DNDS_ALLOCATION_SITE());
            return result;
        }
    }

    template <int dim>
    ImmersedRows PrepareImmersedGradient(const CartesianNumericalTopologyView<dim> &topology,
                                         const ImmersedConstraints &wall, real relative, real areaPower,
                                         real distancePower, const std::vector<int> &excluded)
    {
        const auto &mesh = topology.mesh;
        return Owners(topology, wall, "CFV/gradient/Cartesian/immersed", [&](ImmersedRowBuilder &builder, ImmersedRow row, const Geom::tPoint &center, real h, index count)
                      {
            std::vector<ImmersedObservation> sites(count);
            for (int i=0;i<count;++i)
            {
                const auto link = topology.FaceInfo(row.cell,i);
                const unsigned side = link.back ? 0 : 1;
                const auto face = World(mesh.FacePointInParent(link.face,side,{}));
                auto point = face;
                auto &s = sites[i];
                if (link.neighbor != UnInitIndex)
                    point = World(mesh.MapNeighborPoint(link.face,side,mesh.CellCenter(link.neighbor)));
                const real length = (point-center).norm()/h;
                const real area = std::pow(mesh.FaceSide(link.face)/h,dim-1);
                s.weight = std::pow(length,distancePower)*std::pow(area,areaPower);
                if (row.OnWall(i))
                {
                    const auto intercept = wall.project(link.zone,face,center,h);
                    s.wall = true;
                    point = intercept.point;
                    s.normal = intercept.normal;
                }
                else if (link.neighbor == UnInitIndex && std::binary_search(excluded.begin(),excluded.end(),link.zone))
                    s.weight = 0;
                s.basis = ((point-center)/h).head(dim);
            }
            builder.Direct(row,sites,h,relative,wall.absoluteCutoff); });
    }

    template <int dim>
    ImmersedRows PrepareImmersedModal(const CartesianNumericalTopologyView<dim> &topology,
                                      const ImmersedConstraints &wall, const CartesianReconstructionBankView<dim> &bank,
                                      real relative, real absolute)
    {
        const auto &mesh = topology.mesh;
        Geom::tGPoint axes = Geom::tGPoint::Identity();
        for (int i = 0; i < dim; ++i)
            for (int j = 0; j < dim; ++j)
                axes(i, j) = mesh.root.axes[i][j];
        const auto basis = Math::MakeCartesianTaylorBasis(dim, bank.degree, axes);
        return Owners(topology, wall, "CFV/reconstruction/Cartesian/immersed", [&](ImmersedRowBuilder &builder, ImmersedRow row, const Geom::tPoint &center, real h, index count)
                      {
            const auto entry = bank.Select(topology,row.cell);
            Eigen::MatrixXd diagonal(bank.modes,bank.modes);
            for (int j=0;j<bank.modes;++j)
                for (int i=0;i<bank.modes;++i)
                    diagonal(i,j) = bank.Matrix(entry,i,j);
            std::vector<ImmersedObservation> sites;
            for (int slot=0;slot<count;++slot)
            {
                if (!row.OnWall(slot)) continue;
                const auto link = topology.FaceInfo(row.cell,slot);
                const real area = std::pow(mesh.FaceSide(link.face),dim-1);
                for (index q=0;q<bank.rule.RowCount();++q)
                {
                    Geom::Cartesian::Point<dim-1> xi;
                    for (int i=0;i<dim-1;++i) xi[i] = bank.rule(q,i);
                    const auto face = World(mesh.FacePointInParent(link.face,link.back ? 0 : 1,xi));
                    const auto sample = wall.project(link.zone,face,center,h);
                    auto &s = sites.emplace_back();
                    s.normal = sample.normal;
                    s.weight = area*bank.rule(q,3);
                    s.wall = true;
                    DNDS_check_throw_info(s.weight>=0, "immersed penalty requires nonnegative face quadrature weights");
                    const auto &b = sample.point;
                    const auto point = basis.template Point<false>({b.x(),b.y(),b.z()},{center.x(),center.y(),center.z()},.5*h);
                    s.basis.resize(bank.modes);
                    for (int i=0;i<bank.modes;++i) s.basis[i] = basis.template ReconstructionDerivative<false>(0,i,point);
                }
            }
            builder.Modal(row,sites,diagonal,wall.multiplier*entry.measure,relative,absolute); });
    }

    template ImmersedRows PrepareImmersedGradient(const CartesianNumericalTopologyView<2> &, const ImmersedConstraints &, real, real, real, const std::vector<int> &);
    template ImmersedRows PrepareImmersedGradient(const CartesianNumericalTopologyView<3> &, const ImmersedConstraints &, real, real, real, const std::vector<int> &);
    template ImmersedRows PrepareImmersedModal(const CartesianNumericalTopologyView<2> &, const ImmersedConstraints &, const CartesianReconstructionBankView<2> &, real, real);
    template ImmersedRows PrepareImmersedModal(const CartesianNumericalTopologyView<3> &, const ImmersedConstraints &, const CartesianReconstructionBankView<3> &, real, real);
}
