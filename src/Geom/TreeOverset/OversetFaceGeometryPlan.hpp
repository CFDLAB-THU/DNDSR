#pragma once

#include "VolumeDonorPlan.hpp"

namespace DNDS::Geom::TreeOverset
{
    struct FacialSamplePoint
    {
        bool center = true;
        tPoint reference = tPoint::Zero();
        /// Consumer-defined positive quadrature coefficient. Center-only
        /// layouts use one. Geom does not infer a flux integration order.
        real weight = 1;
    };
    struct FacialSample
    {
        uint32_t domain;
        ActiveFaceReceiver receiver;
        index sample;
        ElementsGeometry::GeometryPoint referencePoint;
        real weight;
    };

    /// A complete face sampling layout on one fixed active assembly. Reference
    /// points are retained exactly in FG material coordinates or BG world
    /// coordinates. Every receiver has at least one sample. Original element
    /// face slots supply FG coordinates, including periodic cell images.
    template <int dim>
    class FaceSamplingLayout
    {
        struct State
        {
            ActiveAssembly<dim> active;
            uint64_t id;
            std::vector<FacialSample> samples;
            State(ActiveAssembly<dim> source, uint64_t version) : active(std::move(source)), id(version) {}
        };
        std::shared_ptr<const State> _state;
        explicit FaceSamplingLayout(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        using Rule = std::function<std::vector<FacialSamplePoint>(uint32_t, const ActiveFaceReceiver &, Elem::ElemType)>;
        /// A missing rule selects one exact center per receiver. A rule is
        /// local/read-only and may depend on the face. Its explicit layout ID
        /// belongs to the consumer; a changed rule requires a new layout.
        static FaceSamplingLayout Build(ActiveAssembly<dim> active, uint64_t layoutId, Rule rule = {}, bool meshFaceOrder = false)
        {
            const auto &epoch = active.AssemblyEpoch();
            const auto &overlay = epoch.Masks().Overlay();
            const auto context = overlay.Tree().Context();
            Setup::AgreeControl(context, std::array<uint64_t, 4>{epoch.Id(), layoutId, bool(rule), meshFaceOrder});
            std::shared_ptr<State> result;
            context->LocalStage([&]
                                {
                active.Validate();
                result=std::make_shared<State>(active,layoutId);
                const auto bodies=active.Foreground().size();
                const RootGeometry<dim> root(overlay.Root(),overlay.Tree().Topology().Height());
                for (size_t domain=0;domain<=bodies;++domain)
                {
                    if (domain<bodies && !active.Foreground()[domain]) continue;
                    const auto &cells=domain==bodies ? active.Background() : *active.Foreground()[domain];
                    std::optional<MeshReadAccess> meshRead;
                    if (meshFaceOrder && domain<bodies)
                        meshRead.emplace(epoch.Foreground()[domain].mesh->AcquireRead(MeshReadRequirements::CellFlux()));
                    const auto read=cells.AcquireRead();
                    const auto view=read.HostView();
                    const auto bgRead=epoch.Background().AcquireRead();
                    const auto bg=bgRead.HostView();
                    for (index row=0;row<cells.NumReceivers();++row)
                    {
                        const auto receiver=view.receivers(row,0);
                        tSmallCoords coordinates;
                        Elem::ElemType faceType;
                        if (meshRead)
                        {
                            // CFV orders quadrature in the stored face frame, even on parent one.
                            const auto view=meshRead->HostView();
                            faceType=view.GetFaceElement(receiver.incidence.face).type;
                            view.GetCoordsOnFace(receiver.incidence.face,coordinates);
                        }
                        else if (domain<bodies)
                        {
                            const auto &cell=epoch.Snapshots()[domain]->cells.at(size_t(receiver.cell));
                            Elem::Element element{cell.type};
                            faceType=element.ObtainFace(receiver.incidence.slot).type;
                            const auto count=Elem::Element{faceType}.GetNumNodes();
                            std::array<index,8> nodeIds{0,1,2,3,4,5,6,7},faceIds{};
                            element.ExtractFaceNodes(receiver.incidence.slot,nodeIds,faceIds);
                            coordinates.resize(3,count);
                            const auto original=cell.Geometry().Coordinates();
                            for (index node=0;node<count;++node) coordinates.col(node)=original.col(faceIds[size_t(node)]);
                        }
                        else faceType=dim==2 ? Elem::Line2 : Elem::Quad4;
                        const auto points=rule ? rule(uint32_t(domain),receiver,faceType) : std::vector<FacialSamplePoint>{{}};
                        DNDS_check_throw_info(!points.empty(),"facial layout omitted a required active receiver");
                        for (size_t sample=0;sample<points.size();++sample)
                        {
                            const auto &point=points[sample];
                            DNDS_check_throw_info(std::isfinite(point.weight) && point.weight>0 && point.reference.allFinite(),
                                                  "invalid facial quadrature coefficient or reference point");
                            const auto position=[&]
                            {
                                if (domain<bodies)
                                {
                                    const ElementsGeometry::P1GeometryView face(faceType,coordinates.data(),coordinates.cols());
                                    return point.center ? face.NodeAverage() : face.FacePoint(point.reference);
                                }
                                // Construct in the exact dyadic root frame;
                                // the physical affine transform is applied only
                                // after the sample has been formed exactly.
                                const auto face=bg.IntegrationFaceKeyInParent(receiver.incidence.face,receiver.incidence.back ? 0u : 1u);
                                tPoint reference=point.center ? tPoint::Zero().eval() : point.reference;
                                return root.ExactFacePoint(face,reference);
                            }();
                            result->samples.push_back({uint32_t(domain),receiver,index(sample),position,point.weight});
                        }
                    }
                } });
            return FaceSamplingLayout(std::move(result));
        }
        const ActiveAssembly<dim> &Active() const { return _state->active; }
        uint64_t Id() const { return _state->id; }
        const auto &Samples() const { return _state->samples; }
        std::vector<VolumeQuery> QueriesAt(real lambda) const
        {
            _state->active.Validate();
            const auto poses = _state->active.AssemblyEpoch().Motion().Poses(lambda);
            std::vector<VolumeQuery> result;
            result.reserve(_state->samples.size());
            for (size_t row = 0; row < _state->samples.size(); ++row)
            {
                const auto &sample = _state->samples[row];
                auto point = sample.domain < poses.size() ? poses[sample.domain].Apply(sample.referencePoint) : sample.referencePoint;
                result.push_back({index(row), sample.domain, std::move(point)});
            }
            return result;
        }
        std::shared_ptr<const void> Publication() const { return _state; }
    };

    template <int dim>
    class OversetFaceGeometryPlan
    {
        FaceSamplingLayout<dim> _layout;
        VolumeDonorPlan<dim> _donors;
        OversetFaceGeometryPlan(FaceSamplingLayout<dim> layout, VolumeDonorPlan<dim> donors)
            : _layout(std::move(layout)), _donors(std::move(donors)) {}

    public:
        static OversetFaceGeometryPlan Prepare(FaceSamplingLayout<dim> layout, real lambda, uint64_t timeId, size_t pointByteLimit = 65536, bool buildRoutes = true)
        {
            const auto context = layout.Active().AssemblyEpoch().Masks().Overlay().Tree().Context();
            std::vector<VolumeQuery> queries;
            context->LocalStage([&]
                                { queries = layout.QueriesAt(lambda); });
            auto donors = VolumeDonorPlan<dim>::Prepare(layout.Active(), std::move(queries), lambda, timeId, layout.Id(), pointByteLimit, buildRoutes);
            return OversetFaceGeometryPlan(std::move(layout), std::move(donors));
        }
        const auto &Layout() const { return _layout; }
        const auto &Donors() const { return _donors; }
        void ValidateFor(const FaceSamplingLayout<dim> &layout, real lambda, uint64_t timeId) const
        {
            DNDS_check_throw_info(layout.Publication() == _layout.Publication(), "facial geometry plan uses another sampling layout");
            _donors.ValidateFor(layout.Active(), lambda, timeId, layout.Id());
        }
    };
}
