#pragma once

#include "P1Queries.hpp"
#include "DNDS/Core/CheckedSize.hpp"

namespace DNDS::Geom::ElementsGeometry
{
    struct QuadFaceApproximationSettings
    {
        real maximumDeviation = 0;
        unsigned maximumLevel = 8;
        size_t maximumTriangles = 4096;
    };

    /// Owning exact vertices and compact triangles for a declared bilinear
    /// face approximation. Uniform reference subdivision and center fans are
    /// invariant under the eight rotations/reflections of a Quad4 face.
    /// Persistent face identity and ownership remain the mesh's responsibility.
    /// This is not an inner-volume or whole mapped-cell certificate.
    class QuadFaceApproximation
    {
        struct Data
        {
            BilinearFaceCertificate certificate;
            QueryBox originalBounds;
            unsigned level = 0;
            std::vector<GeometryPoint> vertices;
            std::vector<tPoint> referenceVertices;
            std::vector<std::array<size_t, 3>> triangles;
        };
        std::shared_ptr<const Data> _data;
        explicit QuadFaceApproximation(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static QuadFaceApproximation Prepare(const P1GeometryView &face,
                                             QuadFaceApproximationSettings settings)
        {
            // Validate the numerical budget in the strict-arithmetic kernel,
            // including when a downstream caller is compiled with fast-math.
            (void)NonnegativeSumUpper(settings.maximumDeviation, 0);
            DNDS_check_throw_info(settings.maximumLevel <= 30 && settings.maximumTriangles >= 4,
                                  "invalid bilinear face error/subdivision contract");
            auto data = std::make_shared<Data>();
            data->originalBounds = face.Bounds();
            size_t triangleCount = 4;
            for (;;)
            {
                data->certificate = CertifyBilinearFace(face, data->level);
                if (data->certificate.status != QueryStatus::Inside)
                    return QuadFaceApproximation(std::move(data));
                if (data->certificate.parameterDeviation.upper <= settings.maximumDeviation)
                    break;
                if (data->level == settings.maximumLevel || triangleCount > settings.maximumTriangles / 4)
                {
                    data->certificate.status = QueryStatus::Uncertain;
                    return QuadFaceApproximation(std::move(data));
                }
                ++data->level;
                triangleCount *= 4;
            }
            const size_t side = size_t(1) << data->level;
            const size_t gridCount = CheckedSize::Multiply(side + 1, side + 1);
            const auto vertexCount = CheckedSize::Add(gridCount, CheckedSize::Multiply(side, side));
            data->vertices.reserve(vertexCount);
            data->referenceVertices.reserve(vertexCount);
            data->triangles.reserve(triangleCount);
            auto append = [&](real u, real v)
            {
                const tPoint reference{u, v, 0};
                data->vertices.push_back(face.FacePoint(reference));
                data->referenceVertices.push_back(reference);
            };
            // All reference coordinates are exactly representable dyadics at
            // the admitted depth. FacePoint evaluates their physical image
            // exactly, retaining errors only when a consumer exports to fp64.
            for (size_t v = 0; v <= side; ++v)
                for (size_t u = 0; u <= side; ++u)
                    append(real(2 * u) / real(side) - 1, real(2 * v) / real(side) - 1);
            for (size_t v = 0; v < side; ++v)
                for (size_t u = 0; u < side; ++u)
                {
                    const auto center = data->vertices.size();
                    append(real(2 * u + 1) / real(side) - 1, real(2 * v + 1) / real(side) - 1);
                    const auto lower = v * (side + 1) + u;
                    const std::array<size_t, 4> corners{lower, lower + 1, lower + side + 2, lower + side + 1};
                    for (size_t edge = 0; edge < 4; ++edge)
                        data->triangles.push_back({corners[edge], corners[(edge + 1) % 4], center});
                }
            return QuadFaceApproximation(std::move(data));
        }
        static QuadFaceApproximation Prepare(const PosedGeometryView &face,
                                             QuadFaceApproximationSettings settings)
        {
            const auto material = Prepare(face.Reference(), settings);
            auto data = std::make_shared<Data>(*material._data);
            data->originalBounds = face.Bounds();
            for (auto &vertex : data->vertices)
                vertex = face.Pose().Apply(vertex);
            // An exact isometry preserves both deviation and projected area.
            return QuadFaceApproximation(std::move(data));
        }
        const BilinearFaceCertificate &Certificate() const { return _data->certificate; }
        unsigned Level() const { return _data->level; }
        const QueryBox &OriginalBounds() const { return _data->originalBounds; }
        const auto &Vertices() const { return _data->vertices; }
        const auto &ReferenceVertices() const { return _data->referenceVertices; }
        const auto &Triangles() const { return _data->triangles; }
        std::shared_ptr<const void> Publication() const { return _data; }
    };
}
