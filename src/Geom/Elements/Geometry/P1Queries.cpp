#include "P1Queries.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "MappedP1Geometry.hpp"
#include "P1VolumeCoverage.hpp"
#include "P1BoundaryQueries.hpp"
#include "SimplexBoxContact.hpp"
#ifdef DNDS_GEOM_EXACT_GMP
#    include <boost/multiprecision/gmp.hpp>
#else
#    include <boost/multiprecision/cpp_int.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <limits>
#include <optional>
#include <functional>
#include <map>

namespace DNDS::Geom::ElementsGeometry
{
    const char *ExactArithmeticBackend()
    {
#ifdef DNDS_GEOM_EXACT_GMP
        return "GMP rational";
#else
        return "Boost C++ rational";
#endif
    }
    namespace
    {
        // Exact rational evaluation of represented binary input, with eager
        // expressions so stored intermediates never retain dangling operands.
#ifdef DNDS_GEOM_EXACT_GMP
        using RationalBackend = boost::multiprecision::backends::gmp_rational;
#else
        using RationalBackend = boost::multiprecision::cpp_rational_backend;
#endif
        using Rational = boost::multiprecision::number<RationalBackend,
                                                       boost::multiprecision::et_off>;
        using ExactPoint = std::array<Rational, 3>;
        using Polygon = std::vector<ExactPoint>;
        struct Polyhedron
        {
            std::vector<Polygon> faces;
        };
        struct Plane
        {
            ExactPoint normal;
            Rational offset;
        };

        ExactPoint Exact(const tPoint &point) { return {Rational(point[0]), Rational(point[1]), Rational(point[2])}; }
        ExactPoint Subtract(const ExactPoint &a, const ExactPoint &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
        ExactPoint Cross(const ExactPoint &a, const ExactPoint &b)
        {
            return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        }
        Rational Dot(const ExactPoint &a, const ExactPoint &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
        Rational Determinant(const ExactPoint &a, const ExactPoint &b, const ExactPoint &c, const ExactPoint &d)
        {
            return Dot(Subtract(b, a), Cross(Subtract(c, a), Subtract(d, a)));
        }
        Rational Evaluate(const Plane &plane, const ExactPoint &point) { return Dot(plane.normal, point) + plane.offset; }
        Plane Negate(const Plane &plane) { return {{-plane.normal[0], -plane.normal[1], -plane.normal[2]}, -plane.offset}; }

        ScalarInterval Enclose(const Rational &value)
        {
            if (value == 0)
                return {};
            const real infinity = std::numeric_limits<real>::infinity();
            const real approximate = value.convert_to<real>();
            if (std::isinf(approximate))
                return approximate > 0 ? ScalarInterval{std::numeric_limits<real>::max(), infinity}
                                       : ScalarInterval{-infinity, -std::numeric_limits<real>::max()};
            real lower = approximate, upper = approximate;
            while (std::isfinite(lower) && Rational(lower) > value)
                lower = std::nextafter(lower, -infinity);
            while (std::isfinite(upper) && Rational(upper) < value)
                upper = std::nextafter(upper, infinity);
            return {lower, upper};
        }
        bool GradualUnderflow()
        {
            // A caller can change the floating-point environment per thread.
            // Force both a subnormal result and an arithmetic read of it.
            volatile real minimum = std::numeric_limits<real>::min();
            volatile real half = minimum * .5;
            return half > 0;
        }
        ScalarInterval EncloseSum(real a, real b)
        {
            // Knuth TwoSum: sum + residual is exact in round-to-nearest.
            // Only move the endpoint on the side of the rounding error.
            const real sum = a + b;
            if (std::fegetround() != FE_TONEAREST || !std::isfinite(sum))
                return Enclose(Rational(a) + Rational(b));
            const real part = sum - a;
            if (!std::isfinite(part))
                return Enclose(Rational(a) + Rational(b));
            const real residual = (a - (sum - part)) + (b - part);
            const auto inf = std::numeric_limits<real>::infinity();
            return {residual < 0 ? std::nextafter(sum, -inf) : sum,
                    residual > 0 ? std::nextafter(sum, inf) : sum};
        }
        ScalarInterval SquareRoot(const Rational &value)
        {
            DNDS_check_throw_info(value >= 0, "negative exact squared measure");
            const auto bounds = Enclose(value);
            real lower = std::sqrt(std::max(bounds.lower, real(0))), upper = std::sqrt(bounds.upper);
            while (Rational(lower) * Rational(lower) > value)
                lower = std::nextafter(lower, real(0));
            while (std::isfinite(upper) && Rational(upper) * Rational(upper) < value)
                upper = std::nextafter(upper, std::numeric_limits<real>::infinity());
            return {lower, upper};
        }
        std::vector<ExactPoint> Nodes(const P1GeometryView &cell)
        {
            std::vector<ExactPoint> nodes;
            const auto coordinates = cell.Coordinates();
            nodes.reserve(size_t(coordinates.cols()));
            for (index node = 0; node < coordinates.cols(); ++node)
                nodes.push_back(Exact(coordinates.col(node)));
            return nodes;
        }
        void AppendUnique(Polygon &polygon, const ExactPoint &point)
        {
            if (polygon.empty() || polygon.back() != point)
                polygon.push_back(point);
        }
        Polygon ClipPolygon(const Polygon &input, const Plane &plane, OptionalRef<Polygon> crossings = {})
        {
            Polygon output;
            if (input.empty())
                return output;
            output.reserve(input.size() + 1);
            auto previous = input.back();
            auto previousValue = Evaluate(plane, previous);
            for (const auto &point : input)
            {
                const auto value = Evaluate(plane, point);
                if ((value >= 0) != (previousValue >= 0))
                {
                    const Rational fraction = previousValue / (previousValue - value);
                    ExactPoint crossing;
                    for (int axis = 0; axis < 3; ++axis)
                        crossing[axis] = previous[axis] + fraction * (point[axis] - previous[axis]);
                    AppendUnique(output, crossing);
                    if (crossings)
                        crossings->push_back(crossing);
                }
                if (value >= 0)
                    AppendUnique(output, point);
                previous = point;
                previousValue = value;
            }
            if (output.size() > 1 && output.front() == output.back())
                output.pop_back();
            return output;
        }
        Polygon CapHull(Polygon points, const Plane &plane)
        {
            unsigned axis = 0;
            while (axis < 3 && plane.normal[axis] == 0)
                ++axis;
            DNDS_check_throw_info(axis < 3, "zero clipping plane normal");
            const unsigned a = (axis + 1) % 3, b = (axis + 2) % 3;
            auto less = [=](const ExactPoint &x, const ExactPoint &y)
            { return x[a] != y[a] ? x[a] < y[a] : x[b] < y[b]; };
            std::sort(points.begin(), points.end(), less);
            points.erase(std::unique(points.begin(), points.end()), points.end());
            if (points.size() < 3)
                return points;
            auto turn = [=](const ExactPoint &x, const ExactPoint &y, const ExactPoint &z)
            { return (y[a] - x[a]) * (z[b] - x[b]) - (y[b] - x[b]) * (z[a] - x[a]); };
            Polygon hull;
            hull.reserve(2 * points.size());
            for (const auto &point : points)
            {
                while (hull.size() >= 2 && turn(hull[hull.size() - 2], hull.back(), point) <= 0)
                    hull.pop_back();
                hull.push_back(point);
            }
            const auto lower = hull.size();
            for (size_t i = points.size() - 1; i-- > 0;)
            {
                while (hull.size() > lower && turn(hull[hull.size() - 2], hull.back(), points[i]) <= 0)
                    hull.pop_back();
                hull.push_back(points[i]);
            }
            hull.pop_back();
            // Projected CCW normal has a positive axis component; retained
            // halfspace has inward normal, so the cap points oppositely.
            if (plane.normal[axis] > 0)
                std::reverse(hull.begin(), hull.end());
            return hull;
        }
        Polyhedron Clip(const Polyhedron &input, const Plane &plane, int dimension)
        {
            Polyhedron result;
            Polygon crossings;
            result.faces.reserve(input.faces.size() + 1);
            for (const auto &face : input.faces)
            {
                auto clipped = ClipPolygon(face, plane, dimension == 3 ? OptionalRef(crossings) : nullptr);
                if (!clipped.empty())
                    result.faces.push_back(std::move(clipped));
            }
            if (dimension == 3 && !crossings.empty())
                result.faces.push_back(CapHull(std::move(crossings), plane));
            return result;
        }
        ExactPoint AreaVector(const Polygon &polygon)
        {
            ExactPoint result{};
            if (polygon.size() < 3)
                return result;
            for (size_t i = 1; i + 1 < polygon.size(); ++i)
            {
                const auto cross = Cross(Subtract(polygon[i], polygon[0]), Subtract(polygon[i + 1], polygon[0]));
                for (int axis = 0; axis < 3; ++axis)
                    result[axis] += cross[axis] / 2;
            }
            return result;
        }
        Rational Volume(const Polyhedron &polyhedron)
        {
            Rational volume = 0;
            for (const auto &face : polyhedron.faces)
                for (size_t i = 1; i + 1 < face.size(); ++i)
                    volume += Dot(face[0], Cross(face[i], face[i + 1])) / 6;
            return volume < 0 ? -volume : volume;
        }
        bool PositiveMeasure(const Polyhedron &polyhedron, int dimension)
        {
            if (dimension == 3)
                return Volume(polyhedron) > 0;
            return !polyhedron.faces.empty() && AreaVector(polyhedron.faces.front())[2] != 0;
        }
        Rational Measure(const Polyhedron &polyhedron, int dimension)
        {
            if (dimension == 3)
                return Volume(polyhedron);
            if (polyhedron.faces.empty())
                return 0;
            const auto value = AreaVector(polyhedron.faces.front())[2];
            return value < 0 ? -value : value;
        }
        std::vector<Plane> BoxPlanes(const QueryBox &box, int dimension = 3)
        {
            std::vector<Plane> planes;
            for (int axis = 0; axis < dimension; ++axis)
            {
                ExactPoint normal{};
                normal[axis] = 1;
                planes.push_back({normal, -Rational(box.lower[axis])});
                normal[axis] = -1;
                planes.push_back({normal, Rational(box.upper[axis])});
            }
            return planes;
        }
        Polyhedron Tetrahedron(const std::vector<ExactPoint> &nodes)
        {
            Polyhedron result;
            for (unsigned opposite = 0; opposite < 4; ++opposite)
            {
                Polygon face;
                for (unsigned vertex = 0; vertex < 4; ++vertex)
                    if (vertex != opposite)
                        face.push_back(nodes[vertex]);
                if (Dot(Cross(Subtract(face[1], face[0]), Subtract(face[2], face[0])), Subtract(nodes[opposite], face[0])) > 0)
                    std::swap(face[1], face[2]);
                result.faces.push_back(std::move(face));
            }
            return result;
        }
        std::vector<Plane> SimplexPlanes(const std::vector<ExactPoint> &nodes, int dimension)
        {
            std::vector<Plane> planes;
            if (dimension == 2)
            {
                const auto orientation = Cross(Subtract(nodes[1], nodes[0]), Subtract(nodes[2], nodes[0]))[2];
                for (size_t edge = 0; edge < nodes.size(); ++edge)
                {
                    const auto delta = Subtract(nodes[(edge + 1) % nodes.size()], nodes[edge]);
                    Plane plane{{-delta[1], delta[0], 0}, delta[1] * nodes[edge][0] - delta[0] * nodes[edge][1]};
                    planes.push_back(orientation > 0 ? plane : Negate(plane));
                }
            }
            else
                for (const auto &face : Tetrahedron(nodes).faces)
                {
                    const auto normal = Cross(Subtract(face[2], face[0]), Subtract(face[1], face[0]));
                    planes.push_back({normal, -Dot(normal, face[0])});
                }
            return planes;
        }
        Polyhedron BoxPolyhedron(const QueryBox &box, int dimension)
        {
            std::array<ExactPoint, 8> corners;
            for (unsigned code = 0; code < 8; ++code)
                for (unsigned axis = 0; axis < 3; ++axis)
                    corners[code][axis] = (code & (1u << axis)) ? box.upper[axis] : box.lower[axis];
            if (dimension == 2)
                return {{{corners[0], corners[1], corners[3], corners[2]}}};
            Polyhedron result;
            const std::array<std::array<unsigned, 4>, 6> faces{{{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}}};
            for (const auto &face : faces)
                result.faces.push_back({corners[face[0]], corners[face[1]], corners[face[2]], corners[face[3]]});
            return result;
        }
    }

    void QueryBox::Validate() const
    {
        DNDS_check_throw_info(lower.allFinite() && upper.allFinite() && (lower.array() <= upper.array()).all(), "invalid geometry query box");
    }
    QueryBox QueryBox::Expanded(real radius) const
    {
        Validate();
        DNDS_check_throw_info(GradualUnderflow(), "certified box expansion requires gradual underflow");
        DNDS_check_throw_info(radius >= 0 && std::isfinite(radius), "invalid geometric sweep/padding radius");
        if (radius == 0)
            return *this;
        QueryBox result;
        for (int axis = 0; axis < 3; ++axis)
        {
            result.lower[axis] = EncloseSum(lower[axis], -radius).lower;
            result.upper[axis] = EncloseSum(upper[axis], radius).upper;
        }
        result.Validate();
        return result;
    }
    real QueryBox::DiameterUpper() const
    {
        Validate();
        Rational squared = 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const Rational width = Rational(upper[axis]) - Rational(lower[axis]);
            squared += width * width;
        }
        return SquareRoot(squared).upper;
    }
    bool QueryBox::CertifiedInsideBall(const tPoint &center, real radius) const
    {
        Validate();
        DNDS_check_throw_info(center.allFinite() && std::isfinite(radius) && radius >= 0, "invalid support ball");
        if (!GradualUnderflow())
            return false;
        const real inf = std::numeric_limits<real>::infinity();
        real upperSquared = 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const real farthest = std::max(std::abs(lower[axis] - center[axis]), std::abs(upper[axis] - center[axis]));
            const real distance = std::nextafter(farthest, inf);
            upperSquared = std::nextafter(upperSquared + std::nextafter(distance * distance, inf), inf);
        }
        return upperSquared <= std::nextafter(radius * radius, -inf);
    }
    QueryStatus CenteredBallBox(const QueryBox &box, int dimension, real radius)
    {
        box.Validate();
        DNDS_check_throw_info(dimension >= 1 && dimension <= 3 && std::isfinite(radius) && radius > 0,
                              "invalid centered-ball query");
        for (int axis = dimension; axis < 3; ++axis)
            DNDS_check_throw_info(box.lower[axis] == 0 && box.upper[axis] == 0,
                                  "centered-ball query has nonzero inactive coordinates");
        // Directed rounding handles boxes strictly inside or outside the
        // sphere. Retain exact comparisons for the two boundary thresholds.
        if (GradualUnderflow())
        {
            constexpr real inf = std::numeric_limits<real>::infinity();
            real nearLower = 0, nearUpper = 0, farLower = 0, farUpper = 0;
            for (int axis = 0; axis < dimension; ++axis)
            {
                const real lo = box.lower[axis], hi = box.upper[axis];
                const real a = std::max({lo, -hi, real(0)}), b = std::max(-lo, hi);
                nearLower = std::nextafter(std::fma(a, a, nearLower), -inf);
                nearUpper = std::nextafter(std::fma(a, a, nearUpper), inf);
                farLower = std::nextafter(std::fma(b, b, farLower), -inf);
                farUpper = std::nextafter(std::fma(b, b, farUpper), inf);
            }
            const real low = std::nextafter(radius * radius, -inf), high = std::nextafter(radius * radius, inf);
            if (farUpper <= low)
                return QueryStatus::Covered;
            if (nearLower > high)
                return QueryStatus::Outside;
            if (farLower > high && nearUpper <= low)
                return QueryStatus::Intersects;
        }
        Rational minimum = 0, maximum = 0;
        for (int axis = 0; axis < dimension; ++axis)
        {
            const real nearest = box.lower[axis] > 0 ? box.lower[axis] : box.upper[axis] < 0 ? box.upper[axis]
                                                                                             : 0;
            const real farthest = std::abs(box.lower[axis]) > std::abs(box.upper[axis]) ? box.lower[axis] : box.upper[axis];
            const Rational nearValue(nearest), farValue(farthest);
            minimum += nearValue * nearValue;
            maximum += farValue * farValue;
        }
        const Rational threshold = Rational(radius) * Rational(radius);
        if (maximum <= threshold)
            return QueryStatus::Covered;
        if (minimum > threshold)
            return QueryStatus::Outside;
        return QueryStatus::Intersects;
    }

    GeometryCapabilities Capabilities(Elem::ElemType type)
    {
        DNDS_check_throw_info(type > Elem::UnknownElem && type < Elem::ElemType_NUM, "unknown Elements type in geometry query");
        return Elem::DispatchElementType(type, [](auto traits)
                                         { return GeometryQueryTraits<decltype(traits)::elemType>::Capabilities(); });
    }

    namespace
    {
        using ExactMatrix = std::array<ExactPoint, 3>;
        QueryBox AffineBounds(const QueryBox &box, const ExactMatrix &matrix, const ExactPoint &offset)
        {
            box.Validate();
            QueryBox result;
            for (int row = 0; row < 3; ++row)
            {
                Rational lower = offset[row], upper = offset[row];
                for (int col = 0; col < 3; ++col)
                {
                    const Rational a = matrix[row][col] * Rational(box.lower[col]);
                    const Rational b = matrix[row][col] * Rational(box.upper[col]);
                    lower += std::min(a, b);
                    upper += std::max(a, b);
                }
                result.lower[row] = Enclose(lower).lower;
                result.upper[row] = Enclose(upper).upper;
            }
            result.Validate();
            return result;
        }
        ExactMatrix Matrix(const tGPoint &matrix)
        {
            DNDS_check_throw_info(matrix.allFinite(), "nonfinite affine matrix");
            ExactMatrix result;
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    result[row][col] = Rational(matrix(row, col));
            return result;
        }
    }

    QueryBox AffineImageBounds(const QueryBox &box, const tGPoint &matrix, const tPoint &offset)
    {
        DNDS_check_throw_info(offset.allFinite(), "nonfinite affine offset");
        if ((matrix.array() == tGPoint::Identity().array()).all() && GradualUnderflow())
        {
            box.Validate();
            QueryBox result;
            for (int axis = 0; axis < 3; ++axis)
            {
                result.lower[axis] = EncloseSum(box.lower[axis], offset[axis]).lower;
                result.upper[axis] = EncloseSum(box.upper[axis], offset[axis]).upper;
            }
            result.Validate();
            return result;
        }
        return AffineBounds(box, Matrix(matrix), Exact(offset));
    }

    real NonnegativeSumUpper(real a, real b)
    {
        DNDS_check_throw_info(GradualUnderflow(), "certified margin arithmetic requires gradual underflow");
        DNDS_check_throw_info(std::isfinite(a) && std::isfinite(b) && a >= 0 && b >= 0, "invalid nonnegative margin");
        const real result = EncloseSum(a, b).upper;
        DNDS_check_throw_info(std::isfinite(result), "margin addition overflow");
        return result;
    }

    namespace
    {
        ExactMatrix InverseExactMatrix(ExactMatrix a)
        {
            ExactMatrix inverse{};
            for (int axis = 0; axis < 3; ++axis)
                inverse[axis][axis] = 1;
            for (int col = 0; col < 3; ++col)
            {
                int pivot = col;
                while (pivot < 3 && a[pivot][col] == 0)
                    ++pivot;
                DNDS_check_throw_info(pivot < 3, "singular affine matrix");
                std::swap(a[col], a[pivot]);
                std::swap(inverse[col], inverse[pivot]);
                const Rational scale = a[col][col];
                for (int j = 0; j < 3; ++j)
                {
                    a[col][j] /= scale;
                    inverse[col][j] /= scale;
                }
                for (int row = 0; row < 3; ++row)
                    if (row != col)
                    {
                        const Rational factor = a[row][col];
                        for (int j = 0; j < 3; ++j)
                        {
                            a[row][j] -= factor * a[col][j];
                            inverse[row][j] -= factor * inverse[col][j];
                        }
                    }
            }
            return inverse;
        }
        ExactMatrix InverseMatrix(const tGPoint &matrix) { return InverseExactMatrix(Matrix(matrix)); }
    }
    QueryBox AffinePreimageBounds(const QueryBox &box, const tGPoint &matrix, const tPoint &offset)
    {
        DNDS_check_throw_info(offset.allFinite(), "nonfinite affine offset");
        if ((matrix.array() == tGPoint::Identity().array()).all())
            return AffineImageBounds(box, matrix, -offset);
        const auto inverse = InverseMatrix(matrix);
        ExactPoint translated{};
        const auto exactOffset = Exact(offset);
        for (int row = 0; row < 3; ++row)
            translated[row] = -Dot(inverse[row], exactOffset);
        return AffineBounds(box, inverse, translated);
    }
    P1GeometryView::P1GeometryView(Elem::ElemType type, const real *coordinates, index nodes)
        : _type(type), _coordinates(coordinates), _nodes(nodes)
    {
        const auto capabilities = GetCapabilities();
        DNDS_check_throw_info(capabilities.firstOrder && coordinates && nodes == capabilities.nodes,
                              "geometry queries require supported first-order nodal coordinates; P2 is refused");
        DNDS_check_throw_info(Coordinates().allFinite(), "nonfinite P1 geometry coordinates");
    }
    QueryBox P1GeometryView::Bounds() const
    {
        QueryBox result;
        result.lower = Coordinates().rowwise().minCoeff();
        result.upper = Coordinates().rowwise().maxCoeff();
        return result;
    }
    ScalarInterval P1GeometryView::Diameter() const
    {
        const auto nodes = Nodes(*this);
        Rational squared = 0;
        for (size_t i = 0; i < nodes.size(); ++i)
            for (size_t j = 0; j < i; ++j)
            {
                const auto difference = Subtract(nodes[i], nodes[j]);
                squared = std::max(squared, Dot(difference, difference));
            }
        return SquareRoot(squared);
    }
    tPoint P1GeometryView::ReferenceMap(const tPoint &reference) const
    {
        DNDS_check_throw_info(reference.allFinite(), "nonfinite geometry reference coordinate");
        Elem::tD01Nj shape;
        Elem::Element{_type}.GetD01Nj(reference, shape);
        return Elem::PPhysicsCoordD01Nj(Coordinates(), shape);
    }
    tGPoint P1GeometryView::Jacobian(const tPoint &reference) const
    {
        DNDS_check_throw_info(reference.allFinite(), "nonfinite geometry reference coordinate");
        Elem::tD01Nj shape;
        Elem::Element{_type}.GetD01Nj(reference, shape);
        return Elem::ShapeJacobianCoordD01Nj(Coordinates(), shape);
    }

    ScalarInterval SurfaceSimplexMeasure(const P1GeometryView &face)
    {
        DNDS_check_throw_info(face.Type() == Elem::Line2 || face.Type() == Elem::Tri3,
                              "surface measure supports Line2 and spatial Tri3");
        const auto nodes = Nodes(face);
        const auto edge = Subtract(nodes[1], nodes[0]);
        if (face.Type() == Elem::Line2)
            return SquareRoot(Dot(edge, edge));
        const auto normal = Cross(edge, Subtract(nodes[2], nodes[0]));
        return SquareRoot(Dot(normal, normal) / 4);
    }

    struct OrientedBoundaryMeasure::Data
    {
        int dimension;
        ExactPoint origin;
        Rational measure = 0;
        Data(int dim, ExactPoint point) : dimension(dim), origin(std::move(point)) {}
    };
    OrientedBoundaryMeasure::OrientedBoundaryMeasure(int dimension, const tPoint &origin)
    {
        DNDS_check_throw_info((dimension == 2 || dimension == 3) && origin.allFinite() &&
                                  (dimension == 3 || origin[2] == 0),
                              "invalid oriented boundary measure frame");
        _data = std::make_unique<Data>(dimension, Exact(origin));
    }
    OrientedBoundaryMeasure::~OrientedBoundaryMeasure() = default;
    OrientedBoundaryMeasure::OrientedBoundaryMeasure(OrientedBoundaryMeasure &&) noexcept = default;
    OrientedBoundaryMeasure &OrientedBoundaryMeasure::operator=(OrientedBoundaryMeasure &&) noexcept = default;
    void OrientedBoundaryMeasure::Add(const P1GeometryView &face)
    {
        DNDS_check_throw_info(_data && face.Type() == (_data->dimension == 2 ? Elem::Line2 : Elem::Tri3),
                              "oriented boundary simplex dimension differs");
        const auto nodes = Nodes(face);
        const auto a = Subtract(nodes[0], _data->origin), b = Subtract(nodes[1], _data->origin);
        if (_data->dimension == 2)
        {
            DNDS_check_throw_info(a[2] == 0 && b[2] == 0, "2D oriented boundary must stay in XY");
            _data->measure += (a[0] * b[1] - a[1] * b[0]) / 2;
        }
        else
            _data->measure += Dot(a, Cross(b, Subtract(nodes[2], _data->origin))) / 6;
    }
    int OrientedBoundaryMeasure::Sign() const
    {
        DNDS_check_throw_info(_data, "oriented boundary measure was moved");
        return _data->measure > 0 ? 1 : _data->measure < 0 ? -1
                                                           : 0;
    }
    ScalarInterval OrientedBoundaryMeasure::Measure() const
    {
        DNDS_check_throw_info(_data, "oriented boundary measure was moved");
        return Enclose(_data->measure);
    }
    ScalarInterval OrientedBoundaryMeasure::AbsoluteMeasure() const
    {
        DNDS_check_throw_info(_data, "oriented boundary measure was moved");
        return Enclose(_data->measure < 0 ? -_data->measure : _data->measure);
    }

    BilinearFaceCertificate CertifyBilinearFace(const P1GeometryView &face, unsigned level)
    {
        DNDS_check_throw_info(level <= 30, "bilinear face depth exceeds reference-coordinate contract");
        BilinearFaceCertificate result;
        if (face.Type() != Elem::Quad4)
        {
            result.status = QueryStatus::Unsupported;
            return result;
        }
        const auto nodes = Nodes(face);
        const auto standard = Elem::GetStandardCoord(Elem::Quad4);
        ExactPoint b{}, c{}, d{};
        for (size_t node = 0; node < nodes.size(); ++node)
            for (int axis = 0; axis < 3; ++axis)
            {
                b[axis] += Rational(standard(0, node)) * nodes[node][axis] / 4;
                c[axis] += Rational(standard(1, node)) * nodes[node][axis] / 4;
                d[axis] += Rational(standard(0, node)) * Rational(standard(1, node)) * nodes[node][axis] / 4;
            }
        // F(u,v)=a+b*u+c*v+d*u*v. In a center fan the scalar error
        // |u*v-linear(u*v)| is at most 1/4, attained halfway along a
        // center-to-corner edge. Each refinement divides this by four.
        Rational divisor = 16;
        for (unsigned step = 0; step < level; ++step)
            divisor *= 16;
        result.parameterDeviation = SquareRoot(Dot(d, d) / divisor);
        const auto centerNormal = Cross(b, c);
        const auto normalSquared = Dot(centerNormal, centerNormal);
        if (normalSquared == 0)
        {
            result.status = QueryStatus::Degenerate;
            return result;
        }
        Rational minimum = normalSquared;
        for (int u : {-1, 1})
            for (int v : {-1, 1})
            {
                auto du = b, dv = c;
                for (int axis = 0; axis < 3; ++axis)
                {
                    du[axis] += v * d[axis];
                    dv[axis] += u * d[axis];
                }
                const auto projected = Dot(centerNormal, Cross(du, dv));
                minimum = std::min(minimum, projected);
            }
        // The projected Jacobian is affine in u,v: d cross d is zero.
        // Its corner minimum therefore bounds the whole square. Positivity
        // gives a nonfolded convex planar projection; the surface is its graph.
        // A failed projection test need not mean an arbitrary 3D face folds.
        if (minimum <= 0)
        {
            result.status = QueryStatus::Uncertain;
            return result;
        }
        result.minimumProjectedJacobian = SquareRoot(minimum * minimum / normalSquared);
        result.status = QueryStatus::Inside;
        return result;
    }
    namespace
    {
        Rational OrientXY(const ExactPoint &a, const ExactPoint &b, const ExactPoint &c)
        {
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        }
        bool InXY(const std::vector<ExactPoint> &nodes)
        {
            return std::all_of(nodes.begin(), nodes.end(), [](const ExactPoint &node)
                               { return node[2] == 0; });
        }
        QueryStatus ValidatePlanarQuad(const std::vector<ExactPoint> &nodes)
        {
            if (InXY(nodes))
            {
                const auto orientation = OrientXY(nodes[0], nodes[1], nodes[3]);
                if (orientation == 0)
                    return QueryStatus::Degenerate;
                for (size_t i = 1; i < 4; ++i)
                {
                    const auto turn = OrientXY(nodes[i], nodes[(i + 1) % 4], nodes[i - 1]);
                    if (turn == 0)
                        return QueryStatus::Degenerate;
                    if ((turn > 0) != (orientation > 0))
                        return QueryStatus::Inverted;
                }
                return QueryStatus::Inside;
            }
            const auto normal = Cross(Subtract(nodes[1], nodes[0]), Subtract(nodes[3], nodes[0]));
            if (Dot(normal, normal) == 0)
                return QueryStatus::Degenerate;
            if (Dot(normal, Subtract(nodes[2], nodes[0])) != 0)
                return QueryStatus::Unsupported;
            for (size_t corner = 0; corner < 4; ++corner)
            {
                const auto value = Dot(normal, Cross(Subtract(nodes[(corner + 1) % 4], nodes[corner]),
                                                     Subtract(nodes[(corner + 3) % 4], nodes[corner])));
                if (value < 0)
                    return QueryStatus::Inverted;
                if (value == 0)
                    return QueryStatus::Degenerate;
            }
            return QueryStatus::Inside;
        }
        // The inverse of a strictly convex planar bilinear map has one root
        // in [-1,1] for each oriented parameter-line equation. Return exactly
        // the dyadic bracket produced by 64 bisections (or an exact grid root).
        std::array<Rational, 2> QuadRootBracket(const Rational &left, const Rational &center,
                                                const Rational &right, unsigned &iterations)
        {
            DNDS_check_throw_info(left >= 0 && right <= 0, "convex Quad4 inverse failed exact bracketing");
            if (left == 0)
                return {-1, -1};
            if (right == 0)
                return {1, 1};
            const Rational linear = (right - left) / 2;
            const Rational quadratic = (left + right) / 2 - center;
            if (quadratic == 0)
            {
                const Rational root = -center / linear;
                return {root, root};
            }
            const auto evaluate = [&](const Rational &x)
            { return (quadratic * x + linear) * x + center; };
            // The decreasing root uses the cancellation-free conjugate.
            // A floating guess only nominates a bin. One rational Newton
            // step usually resolves all 64 bits even on a double-only host.
            const real a = quadratic.convert_to<real>(), b = linear.convert_to<real>(), c = center.convert_to<real>();
            const real scale = std::max({std::abs(a), std::abs(b), std::abs(c)});
            const auto nominate = [&]() -> std::optional<std::array<Rational, 2>>
            {
                if (!(scale > 0 && std::isfinite(scale)))
                    return {};
                const real A = a / scale, B = b / scale, C = c / scale;
                const real discriminant = B * B - 4 * A * C;
                const real divisor = discriminant >= 0 ? std::sqrt(discriminant) - B : 0;
                if (!(divisor > 0))
                    return {};
                const real guess = 2 * C / divisor;
                if (!(guess >= -1 && guess <= 1))
                    return {};
                const Rational x(guess), derivative = 2 * quadratic * x + linear;
                if (derivative == 0)
                    return {};
                const Rational next = x - evaluate(x) / derivative;
                if (next < -1 || next >= 1)
                    return {};
                constexpr uint64_t binsPerUnit = uint64_t(1) << 63;
                const Rational scaled = (next + 1) * binsPerUnit;
                const auto bin = (numerator(scaled) / denominator(scaled)).convert_to<uint64_t>();
                const Rational lo = Rational(bin) / binsPerUnit - 1, hi = lo + Rational(1) / binsPerUnit;
                const auto loSign = evaluate(lo), hiSign = evaluate(hi);
                if (loSign == 0)
                    return std::array<Rational, 2>{lo, lo};
                if (hiSign == 0)
                    return std::array<Rational, 2>{hi, hi};
                if (loSign > 0 && hiSign < 0)
                    return std::array<Rational, 2>{lo, hi};
                return {};
            };
            if (auto bracket = nominate())
                return *bracket;
            Rational lo = -1, hi = 1;
            for (unsigned i = 0; i < 64; ++i)
            {
                ++iterations;
                const Rational mid = (lo + hi) / 2, sign = evaluate(mid);
                if (sign == 0)
                    return {mid, mid};
                if (sign > 0)
                    lo = mid;
                else
                    hi = mid;
            }
            return {lo, hi};
        }
        PointCellResult PointPlanarQuad(const std::vector<ExactPoint> &nodes, const ExactPoint &query)
        {
            PointCellResult result;
            const bool xy = InXY(nodes);
            ExactPoint normal{};
            if (xy)
                normal[2] = OrientXY(nodes[0], nodes[1], nodes[3]);
            else
                normal = Cross(Subtract(nodes[1], nodes[0]), Subtract(nodes[3], nodes[0]));
            if (xy ? query[2] != 0 : Dot(normal, Subtract(query, nodes[0])) != 0)
            {
                result.status = QueryStatus::Outside;
                return result;
            }
            const auto side = [&](size_t i, size_t j)
            {
                if (xy)
                    return normal[2] * OrientXY(query, nodes[i], nodes[j]);
                return Dot(normal, Cross(Subtract(nodes[i], query), Subtract(nodes[j], query)));
            };
            result.status = QueryStatus::Inside;
            std::array<Rational, 4> edge;
            for (size_t i = 0; i < 4; ++i)
            {
                edge[i] = side(i, (i + 1) % 4);
                if (edge[i] < 0)
                {
                    result.status = QueryStatus::Outside;
                    return result;
                }
                if (edge[i] == 0)
                    result.status = QueryStatus::Boundary;
            }
            // Constant-u and constant-v lines at +/-1 are the four edges.
            // At zero they join opposite edge midpoints. Expand those two
            // determinants by bilinearity, reusing the four containment signs.
            const auto d02 = side(0, 2), d13 = side(1, 3);
            std::array<std::array<Rational, 2>, 2> bounds;
            bounds[0] = QuadRootBracket(edge[3] / 2, (edge[3] - edge[1] - d02 - d13) / 8, -edge[1] / 2, result.inverseIterations);
            bounds[1] = QuadRootBracket(edge[0] / 2, (edge[0] - edge[2] + d02 - d13) / 8, -edge[2] / 2, result.inverseIterations);
            for (int axis = 0; axis < 2; ++axis)
            {
                const auto &[lower, upper] = bounds[axis];
                result.referenceBounds[axis] = {Enclose(lower).lower, Enclose(upper).upper};
                result.reference[axis] = ((lower + upper) / 2).convert_to<real>();
            }
            result.count = 4;
            const auto standard = Elem::GetStandardCoord(Elem::Quad4);
            for (int node = 0; node < 4; ++node)
            {
                Rational lower = 1, upper = 1;
                for (int axis = 0; axis < 2; ++axis)
                {
                    const bool positive = standard(axis, node) > 0;
                    lower *= positive ? 1 + bounds[axis][0] : 1 - bounds[axis][1];
                    upper *= positive ? 1 + bounds[axis][1] : 1 - bounds[axis][0];
                }
                result.weights[node] = {Enclose(lower / 4).lower, Enclose(upper / 4).upper};
            }
            return result;
        }
        QueryStatus ValidateNodes(Elem::ElemType type, const std::vector<ExactPoint> &nodes)
        {
            if (!Capabilities(type).pointCell)
                return QueryStatus::Unsupported;
            if (type == Elem::Line2)
                return nodes[0] == nodes[1] ? QueryStatus::Degenerate : QueryStatus::Inside;
            if (type == Elem::Tri3)
            {
                if (InXY(nodes))
                    return OrientXY(nodes[0], nodes[1], nodes[2]) == 0 ? QueryStatus::Degenerate : QueryStatus::Inside;
                const auto normal = Cross(Subtract(nodes[1], nodes[0]), Subtract(nodes[2], nodes[0]));
                return Dot(normal, normal) == 0 ? QueryStatus::Degenerate : QueryStatus::Inside;
            }
            if (type == Elem::Quad4)
                return ValidatePlanarQuad(nodes);
            const auto determinant = Determinant(nodes[0], nodes[1], nodes[2], nodes[3]);
            return determinant > 0 ? QueryStatus::Inside : determinant < 0 ? QueryStatus::Inverted
                                                                           : QueryStatus::Degenerate;
        }
        PointCellResult PointCellNodes(Elem::ElemType type, const std::vector<ExactPoint> &nodes, const ExactPoint &query,
                                       QueryStatus validated = QueryStatus::Uncertain)
        {
            PointCellResult result;
            result.status = validated == QueryStatus::Uncertain ? ValidateNodes(type, nodes) : validated;
            if (result.status != QueryStatus::Inside)
                return result;
            if (type == Elem::Quad4)
                return PointPlanarQuad(nodes, query);
            std::array<Rational, 4> weights{};
            if (type == Elem::Line2)
            {
                const auto direction = Subtract(nodes[1], nodes[0]), delta = Subtract(query, nodes[0]);
                const auto perpendicular = Cross(direction, delta);
                if (Dot(perpendicular, perpendicular) != 0)
                {
                    result.status = QueryStatus::Outside;
                    return result;
                }
                weights[1] = Dot(direction, delta) / Dot(direction, direction);
                weights[0] = 1 - weights[1];
                result.reference[0] = (2 * weights[1] - 1).convert_to<real>();
                result.referenceBounds[0] = Enclose(2 * weights[1] - 1);
            }
            else if (type == Elem::Tri3)
            {
                const auto a = Subtract(nodes[1], nodes[0]), b = Subtract(nodes[2], nodes[0]), delta = Subtract(query, nodes[0]);
                const auto normal = Cross(a, b);
                if (Dot(normal, delta) != 0)
                {
                    result.status = QueryStatus::Outside;
                    return result;
                }
                const auto scale = Dot(normal, normal);
                weights[1] = Dot(Cross(delta, b), normal) / scale;
                weights[2] = Dot(Cross(a, delta), normal) / scale;
                weights[0] = 1 - weights[1] - weights[2];
                result.reference[0] = weights[1].convert_to<real>();
                result.reference[1] = weights[2].convert_to<real>();
                result.referenceBounds[0] = Enclose(weights[1]);
                result.referenceBounds[1] = Enclose(weights[2]);
            }
            else
            {
                const auto determinant = Determinant(nodes[0], nodes[1], nodes[2], nodes[3]);
                weights[0] = Determinant(query, nodes[1], nodes[2], nodes[3]) / determinant;
                weights[1] = Determinant(nodes[0], query, nodes[2], nodes[3]) / determinant;
                weights[2] = Determinant(nodes[0], nodes[1], query, nodes[3]) / determinant;
                weights[3] = Determinant(nodes[0], nodes[1], nodes[2], query) / determinant;
                for (int axis = 0; axis < 3; ++axis)
                {
                    result.reference[axis] = weights[size_t(axis + 1)].convert_to<real>();
                    result.referenceBounds[axis] = Enclose(weights[size_t(axis + 1)]);
                }
            }
            result.count = Capabilities(type).nodes;
            for (int node = 0; node < result.count; ++node)
            {
                result.weights[size_t(node)] = Enclose(weights[size_t(node)]);
                if (weights[size_t(node)] < 0)
                    result.status = QueryStatus::Outside;
                else if (weights[size_t(node)] == 0 && result.status == QueryStatus::Inside)
                    result.status = QueryStatus::Boundary;
            }
            return result;
        }
        PointCellResult PointCellExact(const P1GeometryView &cell, const ExactPoint &query)
        {
            return PointCellNodes(cell.Type(), Nodes(cell), query);
        }
    }
    QueryStatus P1GeometryView::ValidateGeometry() const
    {
        return ValidateNodes(_type, Nodes(*this));
    }
    PointCellResult P1GeometryView::PointCell(const tPoint &point) const
    {
        DNDS_check_throw_info(point.allFinite(), "nonfinite point-cell query");
        return PointCellExact(*this, Exact(point));
    }

    namespace
    {
        ExactMatrix QuaternionMatrix(const Rational &w, const ExactPoint &q)
        {
            const Rational norm2 = Dot(q, q), denominator = w * w + norm2;
            DNDS_check_throw_info(denominator > 0, "zero rigid orientation");
            ExactMatrix result{};
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    result[row][col] = ((row == col ? Rational(w * w - norm2) : Rational(0)) + 2 * q[row] * q[col]) / denominator;
            result[0][1] -= 2 * w * q[2] / denominator;
            result[1][0] += 2 * w * q[2] / denominator;
            result[0][2] += 2 * w * q[1] / denominator;
            result[2][0] -= 2 * w * q[1] / denominator;
            result[1][2] -= 2 * w * q[0] / denominator;
            result[2][1] += 2 * w * q[0] / denominator;
            return result;
        }
        ExactMatrix RelativeRotation(const RigidCayleyPath &path, real lambda)
        {
            path.Validate();
            DNDS_check_throw_info(std::isfinite(lambda) && lambda >= 0 && lambda <= 1, "motion time is outside the admitted interval");
            const auto start = Exact(path.q0), finish = Exact(path.q1);
            ExactPoint q;
            for (int axis = 0; axis < 3; ++axis)
                q[axis] = start[axis] + Rational(lambda) * (finish[axis] - start[axis]);
            const auto a = QuaternionMatrix(1, q), b = QuaternionMatrix(1, start);
            ExactMatrix result{};
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    for (int axis = 0; axis < 3; ++axis)
                        result[row][col] += a[row][axis] * b[col][axis];
            return result;
        }
        ExactPoint PosedPoint(const RigidCayleyPath &path, const tPoint &point, real lambda, bool inverse)
        {
            DNDS_check_throw_info(point.allFinite(), "nonfinite rigid point");
            const auto matrix = RelativeRotation(path, lambda);
            const auto center = Exact(path.center), shift = Exact(path.translation);
            auto input = Subtract(Exact(point), center);
            ExactPoint result = center;
            for (int axis = 0; axis < 3; ++axis)
                if (inverse)
                    input[axis] -= Rational(lambda) * shift[axis];
                else
                    result[axis] += Rational(lambda) * shift[axis];
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    result[row] += (inverse ? matrix[col][row] : matrix[row][col]) * input[col];
            return result;
        }
        QueryBox EnclosePoint(const ExactPoint &point)
        {
            QueryBox result;
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto interval = Enclose(point[axis]);
                result.lower[axis] = interval.lower;
                result.upper[axis] = interval.upper;
            }
            result.Validate();
            return result;
        }
    }
    struct GeometryPoint::Data
    {
        ExactPoint coordinates;
        explicit Data(ExactPoint point) : coordinates(std::move(point)) {}
    };

    struct AffinePreimageMap::Data
    {
        const ExactMatrix inverse;
        const ExactPoint offset;
        const tPoint originalOffset;
        const bool identity, diagonal;
        ExactPoint translated{};

        Data(const tGPoint &matrix, const tPoint &translation)
            : inverse(InverseMatrix(matrix)), offset(Exact(translation)), originalOffset(translation),
              identity((matrix.array() == tGPoint::Identity().array()).all()),
              diagonal((matrix.array() == matrix.diagonal().asDiagonal().toDenseMatrix().array()).all())
        {
            for (int row = 0; row < 3; ++row)
                translated[row] = -Dot(inverse[row], offset);
        }
    };

    AffinePreimageMap::AffinePreimageMap(const tGPoint &matrix, const tPoint &offset)
    {
        DNDS_check_throw_info(offset.allFinite(), "nonfinite affine offset");
        _data = std::make_shared<const Data>(matrix, offset);
    }

    GeometryPoint AffinePreimageMap::Point(const GeometryPoint &world) const
    {
        DNDS_check_throw_info(_data && world._data, "affine map or point was moved");
        if (_data->identity && (_data->originalOffset.array() == 0).all())
            return world;
        auto point = Subtract(world._data->coordinates, _data->offset);
        if (!_data->identity)
        {
            if (_data->diagonal)
                for (int row = 0; row < 3; ++row)
                    point[row] *= _data->inverse[row][row];
            else
            {
                const auto delta = point;
                for (int row = 0; row < 3; ++row)
                    point[row] = Dot(_data->inverse[row], delta);
            }
        }
        return GeometryPoint(std::make_shared<const GeometryPoint::Data>(std::move(point)));
    }

    QueryBox AffinePreimageMap::Bounds(const QueryBox &world) const
    {
        DNDS_check_throw_info(_data, "affine map was moved");
        if (_data->identity)
            return AffineImageBounds(world, tGPoint::Identity(), -_data->originalOffset);
        return AffineBounds(world, _data->inverse, _data->translated);
    }

    BoundaryQueryCapabilities BoundaryCapabilities(Elem::ElemType type)
    {
        DNDS_check_throw_info(type > Elem::UnknownElem && type < Elem::ElemType_NUM, "unknown Elements type in boundary query");
        return Elem::DispatchElementType(type, [](auto traits)
                                         { return BoundaryGeometryQueryTraits<decltype(traits)::elemType>::Capabilities(); });
    }

    struct PreparedBoundarySimplex::Data
    {
        Elem::ElemType type;
        int count;
        std::array<ExactPoint, 3> nodes;
        std::array<tPoint, 3> vertices;
        ExactPoint edge0, edge1, normal;
        Rational squared0, squared1, product, determinant;
        QueryBox bounds;
        explicit Data(const P1GeometryView &face)
            : type(face.Type()), count(int(face.Coordinates().cols())), bounds(face.Bounds())
        {
            // The borrowed source may have changed since its view construction.
            DNDS_check_throw_info(face.Coordinates().allFinite(), "nonfinite boundary simplex coordinates");
            for (int node = 0; node < count; ++node)
            {
                vertices[size_t(node)] = face.Coordinates().col(node);
                nodes[size_t(node)] = Exact(vertices[size_t(node)]);
            }
            edge0 = Subtract(nodes[1], nodes[0]);
            squared0 = Dot(edge0, edge0);
            DNDS_check_throw_info(squared0 > 0, "degenerate boundary simplex edge");
            if (count == 3)
            {
                edge1 = Subtract(nodes[2], nodes[0]);
                squared1 = Dot(edge1, edge1);
                product = Dot(edge0, edge1);
                normal = Cross(edge0, edge1);
                determinant = Dot(normal, normal);
                DNDS_check_throw_info(determinant > 0, "degenerate boundary triangle");
            }
        }
        Rational Oriented(const ExactPoint &point) const
        {
            const auto delta = Subtract(point, nodes[0]);
            if (count == 3)
                return Dot(normal, delta);
            DNDS_check_throw_info(nodes[0][2] == 0 && nodes[1][2] == 0 && point[2] == 0,
                                  "oriented line test requires XY geometry");
            return edge0[1] * delta[0] - edge0[0] * delta[1];
        }
        bool Contains(const ExactPoint &point) const
        {
            const auto delta = Subtract(point, nodes[0]);
            if (count == 2)
            {
                const auto perpendicular = Cross(edge0, delta);
                const auto projection = Dot(delta, edge0);
                return Dot(perpendicular, perpendicular) == 0 && projection >= 0 && projection <= squared0;
            }
            if (Dot(normal, delta) != 0)
                return false;
            const auto first = Dot(Cross(delta, edge1), normal);
            const auto second = Dot(Cross(edge0, delta), normal);
            return first >= 0 && second >= 0 && first + second <= determinant;
        }

        bool ContainsScaledInPlane(const ExactPoint &delta, const Rational &scale) const
        {
            // delta is the displacement from the first vertex multiplied
            // by scale > 0. The caller already certified its plane contact.
            if (count == 2)
            {
                const auto projection = Dot(delta, edge0);
                return projection >= 0 && projection <= scale * squared0;
            }
            const auto first = Dot(Cross(delta, edge1), normal);
            const auto second = Dot(Cross(edge0, delta), normal);
            return first >= 0 && second >= 0 && first + second <= scale * determinant;
        }
    };
    struct BoundaryClosestWitness::Data
    {
        ExactPoint point;
        Rational squared;
        std::array<Rational, 3> weights;
        int nodes;
        Data(ExactPoint position, Rational distanceSquared, std::array<Rational, 3> barycentric, int count)
            : point(std::move(position)), squared(std::move(distanceSquared)), weights(std::move(barycentric)), nodes(count) {}
    };
    PreparedBoundarySimplex PreparedBoundarySimplex::Prepare(const P1GeometryView &face)
    {
        return Elem::DispatchElementType(face.Type(), [&](auto traits)
                                         {
            constexpr auto capabilities = BoundaryGeometryQueryTraits<decltype(traits)::elemType>::Capabilities();
            DNDS_check_throw_info(capabilities.closestPoint, "boundary queries require represented P1 Line2 or Tri3; no implicit triangulation or P2 demotion");
            return PreparedBoundarySimplex(std::make_shared<const Data>(face)); });
    }
    Elem::ElemType PreparedBoundarySimplex::Type() const
    {
        DNDS_check_throw_info(_data, "boundary simplex was moved");
        return _data->type;
    }
    QueryBox PreparedBoundarySimplex::Bounds() const
    {
        DNDS_check_throw_info(_data, "boundary simplex was moved");
        return _data->bounds;
    }
    int PreparedBoundarySimplex::OrientedSide(const GeometryPoint &point) const
    {
        DNDS_check_throw_info(_data && point._data, "boundary simplex or point was moved");
        const auto side = _data->Oriented(point._data->coordinates);
        return int(side > 0) - int(side < 0);
    }

    BoundarySegmentContact PreparedBoundarySimplex::Segment(const GeometryPoint &from, const GeometryPoint &to) const
    {
        using Hit = BoundarySegmentContact;
        DNDS_check_throw_info(_data && from._data && to._data, "boundary simplex or segment was moved");
        const auto &a = from._data->coordinates;
        const auto &b = to._data->coordinates;
        const auto sa = _data->Oriented(a), sb = _data->Oriented(b);
        if (sa != 0 || sb != 0)
        {
            if (sa == 0)
                return _data->Contains(a) ? Hit::Start : Hit::None;
            if (sb == 0)
                return _data->Contains(b) ? Hit::End : Hit::None;
            if ((sa < 0) == (sb < 0))
                return Hit::None;
            // Test the same exact intersection in homogeneous form. The
            // positive denominator cancels in the edge and barycentric tests.
            const Rational wa = sb < 0 ? -sb : sb;
            const Rational wb = sa < 0 ? -sa : sa;
            ExactPoint delta;
            for (int i = 0; i < 3; ++i)
                delta[i] = wa * (a[i] - _data->nodes[0][i]) + wb * (b[i] - _data->nodes[0][i]);
            return _data->ContainsScaledInPlane(delta, wa + wb) ? Hit::Interior : Hit::None;
        }
        // Coplanar. Clip the closed parameter interval by each simplex
        // half-space. This includes a segment along a shared triangle edge.
        if (a == b)
            return _data->Contains(a) ? Hit::Start : Hit::None;
        Rational lower = 0, upper = 1;
        for (int i = 0; i < _data->count; ++i)
        {
            const auto &x = _data->nodes[i];
            const auto edge = Subtract(_data->nodes[(i + 1) % _data->count], x);
            const auto inward = _data->count == 2 ? edge : Cross(_data->normal, edge);
            const auto first = Dot(inward, Subtract(a, x)), last = Dot(inward, Subtract(b, x));
            if (first < 0 && last < 0)
                return Hit::None;
            if (first < 0)
                lower = std::max(lower, Rational(first / (first - last)));
            if (last < 0)
                upper = std::min(upper, Rational(first / (first - last)));
            if (upper < lower)
                return Hit::None;
        }
        if (lower < upper)
            return Hit::Overlap;
        return lower == 0 ? Hit::Start : lower == 1 ? Hit::End
                                                    : Hit::Interior;
    }

    real PreparedBoundarySimplex::SquaredDistanceLower(const QueryBox &query) const
    {
        DNDS_check_throw_info(_data, "boundary simplex was moved");
        query.Validate();
        if (!GradualUnderflow())
            return 0;

        // Find a useful direction d. Even an inaccurate projection or
        // a wrong feature here cannot invalidate the bound below.
        const auto &v = _data->vertices;
        const auto &x = query.lower;
        tPoint d = x - v[0];
        if (_data->count == 3)
        {
            const tPoint a = v[1] - v[0], b = v[2] - v[0];
            const tPoint n = a.cross(b);
            const real norm2 = n.squaredNorm();
            const real u = d.cross(b).dot(n), w = a.cross(d).dot(n);
            if (u >= 0 && w >= 0 && u + w <= norm2 && norm2 > 0)
                d = n * (d.dot(n) / norm2);
            else
                d.setConstant(std::numeric_limits<real>::infinity());
        }
        if (_data->count == 2 || !d.allFinite())
            for (int i = 0; i < (_data->count == 2 ? 1 : 3); ++i)
            {
                const tPoint e = v[(i + 1) % _data->count] - v[i], z = x - v[i];
                const real n = e.squaredNorm();
                if (n > 0)
                {
                    const tPoint candidate = z - e * std::clamp(z.dot(e) / n, real(0), real(1));
                    if (candidate.squaredNorm() < d.squaredNorm())
                        d = candidate;
                }
            }
        // |x-y|^2 >= 2 d.(x-y) - |d|^2 for every d. Minimize the
        // affine RHS over the point box and the simplex vertices. Round
        // each operation outwards. Touching or tied facets must survive.
        const real inf = std::numeric_limits<real>::infinity();
        const tPoint twice = 2 * d;
        if (!twice.allFinite())
            return 0;
        real base = 0;
        for (int axis = 0; axis < 3; ++axis)
            base = std::nextafter(std::fma(-d[axis], d[axis], base), -inf);
        real lower = inf;
        for (int i = 0; i < _data->count; ++i)
        {
            real bound = base;
            for (int axis = 0; axis < 3; ++axis)
            {
                const bool positive = d[axis] >= 0;
                const real end = positive ? query.lower[axis] : query.upper[axis];
                const real delta = std::nextafter(end - v[i][axis], positive ? -inf : inf);
                bound = std::nextafter(std::fma(twice[axis], delta, bound), -inf);
            }
            if (!std::isfinite(bound) || bound <= 0)
                return 0;
            lower = std::min(lower, bound);
        }
        return lower;
    }
    BoundaryClosestWitness PreparedBoundarySimplex::ClosestPoint(const GeometryPoint &point) const
    {
        DNDS_check_throw_info(_data && point._data, "boundary simplex or query point was moved");
        const auto &query = point._data->coordinates;
        std::array<Rational, 3> weights{};
        auto witness = [&](std::array<Rational, 3> barycentric)
        {
            ExactPoint nearest{};
            for (int node = 0; node < _data->count; ++node)
                for (int axis = 0; axis < 3; ++axis)
                    nearest[axis] += barycentric[size_t(node)] * _data->nodes[size_t(node)][axis];
            const auto delta = Subtract(query, nearest);
            return BoundaryClosestWitness::Data(std::move(nearest), Dot(delta, delta), std::move(barycentric), _data->count);
        };
        if (_data->count == 3)
        {
            const auto delta = Subtract(query, _data->nodes[0]);
            const auto first = Dot(delta, _data->edge0), second = Dot(delta, _data->edge1);
            weights[1] = (_data->squared1 * first - _data->product * second) / _data->determinant;
            weights[2] = (_data->squared0 * second - _data->product * first) / _data->determinant;
            weights[0] = 1 - weights[1] - weights[2];
            if (weights[0] >= 0 && weights[1] >= 0 && weights[2] >= 0)
                return BoundaryClosestWitness(std::make_shared<const BoundaryClosestWitness::Data>(witness(std::move(weights))));
        }
        std::optional<BoundaryClosestWitness::Data> best;
        const int edges = _data->count == 2 ? 1 : 3;
        for (int edge = 0; edge < edges; ++edge)
        {
            const int next = (edge + 1) % _data->count;
            const auto direction = Subtract(_data->nodes[size_t(next)], _data->nodes[size_t(edge)]);
            const Rational fraction = std::clamp(Dot(Subtract(query, _data->nodes[size_t(edge)]), direction) / Dot(direction, direction), Rational(0), Rational(1));
            weights = {};
            weights[size_t(edge)] = 1 - fraction;
            weights[size_t(next)] = fraction;
            auto candidate = witness(weights);
            if (!best || candidate.squared < best->squared)
                best = std::move(candidate);
        }
        return BoundaryClosestWitness(std::make_shared<const BoundaryClosestWitness::Data>(std::move(*best)));
    }
    GeometryPoint BoundaryClosestWitness::Point() const
    {
        DNDS_check_throw_info(_data, "closest witness was moved");
        return GeometryPoint(std::make_shared<const GeometryPoint::Data>(_data->point));
    }
    ScalarInterval BoundaryClosestWitness::SquaredDistance() const
    {
        DNDS_check_throw_info(_data, "closest witness was moved");
        return Enclose(_data->squared);
    }
    ScalarInterval BoundaryClosestWitness::Distance() const
    {
        DNDS_check_throw_info(_data, "closest witness was moved");
        return SquareRoot(_data->squared);
    }
    int BoundaryClosestWitness::CompareDistance(const BoundaryClosestWitness &other) const
    {
        DNDS_check_throw_info(_data && other._data, "closest witness was moved");
        return _data->squared < other._data->squared ? -1 : _data->squared > other._data->squared ? 1
                                                                                                  : 0;
    }
    bool BoundaryClosestWitness::WithinDistance(real radius) const
    {
        DNDS_check_throw_info(_data && std::isfinite(radius) && radius >= 0, "closest-witness radius must be finite and nonnegative");
        return _data->squared <= Rational(radius) * Rational(radius);
    }
    int BoundaryClosestWitness::FeatureDimension() const
    {
        DNDS_check_throw_info(_data, "closest witness was moved");
        return int(std::count_if(_data->weights.begin(), _data->weights.end(), [](const Rational &weight)
                                 { return weight > 0; })) -
               1;
    }
    int BoundaryClosestWitness::Nodes() const
    {
        DNDS_check_throw_info(_data, "closest witness was moved");
        return _data->nodes;
    }
    std::array<ScalarInterval, 3> BoundaryClosestWitness::BarycentricWeights() const
    {
        DNDS_check_throw_info(_data, "closest witness was moved");
        return {Enclose(_data->weights[0]), Enclose(_data->weights[1]), Enclose(_data->weights[2])};
    }
    namespace
    {
        // Sign of a degree-two formal polynomial for positive infinitesimal
        // epsilon. No numerical epsilon, geometry tolerance or retry exists.
        int InfinitesimalSign(const std::array<Rational, 3> &polynomial)
        {
            for (const auto &coefficient : polynomial)
                if (coefficient != 0)
                    return coefficient > 0 ? 1 : -1;
            return 0;
        }
    }
    BoundaryRayContribution PreparedBoundarySimplex::RayParity(const GeometryPoint &point, int dimension, unsigned axis, int direction) const
    {
        DNDS_check_throw_info(_data && point._data, "boundary simplex or query point was moved");
        DNDS_check_throw_info(dimension == _data->count && axis < unsigned(dimension), "parity ray dimension or axis differs from boundary simplex");
        DNDS_check_throw_info(direction == 1 || direction == -1, "parity ray direction must be +1 or -1");
        const auto &query = point._data->coordinates;
        if (dimension == 2)
        {
            DNDS_check_throw_info(query[2] == 0 && _data->nodes[0][2] == 0 && _data->nodes[1][2] == 0,
                                  "Line2 parity requires geometry and query in the XY plane");
        }
        if (_data->Contains(query))
            return {true, false};
        if (dimension == 2)
        {
            const unsigned transverse = 1 - axis;
            const auto &a = _data->nodes[0], &b = _data->nodes[1];
            const int aSide = InfinitesimalSign({a[transverse] - query[transverse], Rational(-1), Rational(0)});
            const int bSide = InfinitesimalSign({b[transverse] - query[transverse], Rational(-1), Rational(0)});
            if (aSide == bSide)
                return {};
            const Rational denominator = b[transverse] - a[transverse];
            const auto delta = Subtract(b, a);
            const std::array<Rational, 3> distanceNumerator{
                denominator * (a[axis] - query[axis]) + delta[axis] * (query[transverse] - a[transverse]),
                delta[axis], Rational(0)};
            return {false, InfinitesimalSign(distanceNumerator) == direction * (denominator > 0 ? 1 : -1)};
        }
        const Rational denominator = _data->normal[axis];
        if (denominator == 0)
            return {}; // Formal transverse displacement misses a parallel plane.
        const int orientation = denominator > 0 ? 1 : -1;
        const unsigned first = (axis + 1) % 3, second = (axis + 2) % 3;
        std::array<Rational, 3> distanceNumerator{};
        for (int vertex = 0; vertex < 3; ++vertex)
        {
            const auto &a = _data->nodes[size_t((vertex + 1) % 3)];
            const auto &b = _data->nodes[size_t((vertex + 2) % 3)];
            const Rational u = b[first] - a[first], v = b[second] - a[second];
            const std::array<Rational, 3> numerator{
                u * (query[second] - a[second]) - v * (query[first] - a[first]), -v, u};
            if (InfinitesimalSign(numerator) != orientation)
                return {};
            for (unsigned degree = 0; degree < 3; ++degree)
                distanceNumerator[degree] += numerator[degree] * (_data->nodes[size_t(vertex)][axis] - query[axis]);
        }
        return {false, InfinitesimalSign(distanceNumerator) == direction * orientation};
    }

    GeometryPoint GeometryPoint::FromCoordinates(const tPoint &point)
    {
        DNDS_check_throw_info(point.allFinite(), "nonfinite exact geometry point");
        return GeometryPoint(std::make_shared<const Data>(Exact(point)));
    }
    std::string GeometryPoint::CanonicalEncoding() const
    {
        std::string result;
        for (const auto &value : _data->coordinates)
            result += value.str() + '\n';
        return result;
    }
    GeometryPoint GeometryPoint::FromCanonicalEncoding(const std::string &encoded, size_t maximumBytes)
    {
        DNDS_check_throw_info(!encoded.empty() && encoded.size() <= maximumBytes, "exact point payload exceeds its configured byte cap");
        ExactPoint point;
        size_t begin = 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto end = encoded.find('\n', begin);
            DNDS_check_throw_info(end != std::string::npos && end > begin, "incomplete exact point encoding");
            const auto token = encoded.substr(begin, end - begin);
            // Parse only integer or integer/positive-integer syntax; do not
            // admit a backend's decimal, exponent or nonfinite extensions.
            size_t digit = token[0] == '-' ? 1 : 0;
            DNDS_check_throw_info(digit < token.size(), "invalid exact point numerator");
            bool slash = false, hasDigit = false;
            for (; digit < token.size(); ++digit)
            {
                const auto c = token[digit];
                if (c == '/' && !slash && hasDigit)
                {
                    slash = true;
                    hasDigit = false;
                }
                else
                {
                    DNDS_check_throw_info(c >= '0' && c <= '9', "invalid exact point rational syntax");
                    hasDigit = true;
                }
            }
            DNDS_check_throw_info(hasDigit, "missing exact point denominator");
            const auto separator = token.find('/');
            if (separator != std::string::npos)
                DNDS_check_throw_info(token.find_first_not_of('0', separator + 1) != std::string::npos, "zero exact point denominator");
            // Some rational backends preserve a string numerator/denominator
            // verbatim. Parse canonical integer operands and perform division
            // so the resulting value is normalized on both supported backends.
            point[axis] = separator == std::string::npos ? Rational(token) : Rational(token.substr(0, separator)) / Rational(token.substr(separator + 1));
            DNDS_check_throw_info(point[axis].str() == token, "noncanonical exact point rational");
            begin = end + 1;
        }
        DNDS_check_throw_info(begin == encoded.size(), "trailing exact point payload");
        return GeometryPoint(std::make_shared<const Data>(std::move(point)));
    }
    QueryBox GeometryPoint::Bounds() const { return EnclosePoint(_data->coordinates); }
    tPoint GeometryPoint::Rounded() const
    {
        tPoint value;
        for (int axis = 0; axis < 3; ++axis)
            value[axis] = _data->coordinates[axis].convert_to<real>();
        DNDS_check_throw_info(value.allFinite(), "geometry point conversion overflow");
        return value;
    }
    PointApproximation GeometryPoint::Approximate() const
    {
        PointApproximation result;
        result.value = Rounded();
        const auto delta = Subtract(_data->coordinates, Exact(result.value));
        result.errorUpper = SquareRoot(Dot(delta, delta)).upper;
        DNDS_check_throw_info(std::isfinite(result.errorUpper), "geometry point error conversion overflow");
        return result;
    }
    bool GeometryPoint::InBox(const QueryBox &box) const
    {
        box.Validate();
        for (int axis = 0; axis < 3; ++axis)
            if (_data->coordinates[axis] < Rational(box.lower[axis]) || _data->coordinates[axis] > Rational(box.upper[axis]))
                return false;
        return true;
    }
    GeometryPoint GeometryPoint::AffineImage(const tGPoint &matrix, const tPoint &offset) const
    {
        DNDS_check_throw_info(offset.allFinite(), "nonfinite affine point offset");
        const auto coefficients = Matrix(matrix);
        auto point = Exact(offset);
        for (int axis = 0; axis < 3; ++axis)
            point[axis] += Dot(coefficients[axis], _data->coordinates);
        return GeometryPoint(std::make_shared<const Data>(std::move(point)));
    }
    GeometryPoint GeometryPoint::AffinePreimage(const tGPoint &matrix, const tPoint &offset) const
    {
        DNDS_check_throw_info(offset.allFinite(), "nonfinite affine point offset");
        const auto inverse = InverseMatrix(matrix);
        const auto delta = Subtract(_data->coordinates, Exact(offset));
        ExactPoint point{};
        for (int axis = 0; axis < 3; ++axis)
            point[axis] = Dot(inverse[axis], delta);
        return GeometryPoint(std::make_shared<const Data>(std::move(point)));
    }
    GeometryPoint P1GeometryView::NodeAverage() const
    {
        const auto nodes = Nodes(*this);
        ExactPoint point{};
        for (const auto &node : nodes)
            for (int axis = 0; axis < 3; ++axis)
                point[axis] += node[axis];
        for (auto &value : point)
            value /= nodes.size();
        return GeometryPoint(std::make_shared<const GeometryPoint::Data>(std::move(point)));
    }
    GeometryPoint P1GeometryView::FacePoint(const tPoint &reference) const
    {
        DNDS_check_throw_info(reference.allFinite(), "nonfinite facial reference point");
        const auto p = Exact(reference);
        std::array<Rational, 4> weights{};
        if (_type == Elem::Line2)
        {
            DNDS_check_throw_info(p[0] >= -1 && p[0] <= 1 && p[1] == 0 && p[2] == 0, "point outside Line2 reference face");
            weights[0] = (1 - p[0]) / 2;
            weights[1] = (1 + p[0]) / 2;
        }
        else if (_type == Elem::Tri3)
        {
            DNDS_check_throw_info(p[0] >= 0 && p[1] >= 0 && p[0] + p[1] <= 1 && p[2] == 0, "point outside Tri3 reference face");
            weights[0] = 1 - p[0] - p[1];
            weights[1] = p[0];
            weights[2] = p[1];
        }
        else
        {
            DNDS_check_throw_info(_type == Elem::Quad4, "exact facial map requires Line2, Tri3 or Quad4");
            DNDS_check_throw_info(p[0] >= -1 && p[0] <= 1 && p[1] >= -1 && p[1] <= 1 && p[2] == 0, "point outside Quad4 reference face");
            const auto standard = Elem::GetStandardCoord(_type);
            for (int node = 0; node < 4; ++node)
                weights[node] = (1 + Rational(standard(0, node)) * p[0]) * (1 + Rational(standard(1, node)) * p[1]) / 4;
        }
        const auto nodes = Nodes(*this);
        ExactPoint point{};
        for (size_t node = 0; node < nodes.size(); ++node)
            for (int axis = 0; axis < 3; ++axis)
                point[axis] += weights[node] * nodes[node][axis];
        return GeometryPoint(std::make_shared<const GeometryPoint::Data>(std::move(point)));
    }
    PointCellResult P1GeometryView::PointCell(const GeometryPoint &point) const
    {
        return PointCellExact(*this, point._data->coordinates);
    }

    void RigidCayleyPath::Validate() const
    {
        DNDS_check_throw_info(dimension == 2 || dimension == 3, "rigid path needs dimension 2 or 3");
        DNDS_check_throw_info(center.allFinite() && q0.allFinite() && q1.allFinite() && translation.allFinite(), "nonfinite rigid path");
        if (dimension == 2)
            DNDS_check_throw_info(center[2] == 0 && translation[2] == 0 && q0[0] == 0 && q0[1] == 0 && q1[0] == 0 && q1[1] == 0,
                                  "2D rigid path must preserve the XY plane");
    }
    real RigidCayleyPath::DisplacementUpper(real radius) const
    {
        Validate();
        DNDS_check_throw_info(std::isfinite(radius) && radius >= 0, "invalid rigid support radius");
        const auto delta = Subtract(Exact(q1), Exact(q0)), shift = Exact(translation);
        const Rational result = 2 * Rational(SquareRoot(Dot(delta, delta)).upper) * Rational(radius) +
                                Rational(SquareRoot(Dot(shift, shift)).upper);
        const real bound = Enclose(result).upper;
        DNDS_check_throw_info(std::isfinite(bound), "rigid motion bound overflow");
        return bound;
    }
    bool RigidCayleyPath::ReferenceBallContains(const tPoint &point, real radius) const
    {
        Validate();
        DNDS_check_throw_info(point.allFinite() && std::isfinite(radius) && radius >= 0, "invalid rigid support point/radius");
        const auto delta = Subtract(Exact(point), Exact(center));
        return Dot(delta, delta) <= Rational(radius) * Rational(radius);
    }
    QueryBox RigidCayleyPath::PointBounds(const tPoint &referencePoint, real lambda) const
    {
        return EnclosePoint(PosedPoint(*this, referencePoint, lambda, false));
    }
    QueryBox RigidCayleyPath::InversePointBounds(const tPoint &worldPoint, real lambda) const
    {
        return EnclosePoint(PosedPoint(*this, worldPoint, lambda, true));
    }
    QueryBox RigidCayleyPath::CellBounds(const P1GeometryView &referenceCell, real lambda) const
    {
        QueryBox result;
        result.lower.setConstant(std::numeric_limits<real>::infinity());
        result.upper.setConstant(-std::numeric_limits<real>::infinity());
        for (index node = 0; node < referenceCell.Coordinates().cols(); ++node)
        {
            const auto box = PointBounds(referenceCell.Coordinates().col(node), lambda);
            result.lower = result.lower.cwiseMin(box.lower);
            result.upper = result.upper.cwiseMax(box.upper);
        }
        return result;
    }
    PointCellResult RigidCayleyPath::PointCell(const P1GeometryView &referenceCell, const tPoint &worldPoint, real lambda) const
    {
        DNDS_check_throw_info(referenceCell.GetCapabilities().dimension == dimension, "rigid donor dimension mismatch");
        return PointCellExact(referenceCell, PosedPoint(*this, worldPoint, lambda, true));
    }

    struct RigidPose::Data
    {
        ExactMatrix matrix{};
        ExactPoint offset{};
        bool identity = false;
        bool IsIdentity() const
        {
            for (int row = 0; row < 3; ++row)
            {
                if (offset[row] != 0)
                    return false;
                for (int col = 0; col < 3; ++col)
                    if (matrix[row][col] != (row == col ? 1 : 0))
                        return false;
            }
            return true;
        }
        ExactPoint Apply(const ExactPoint &point) const
        {
            if (identity)
                return point;
            auto result = offset;
            for (int axis = 0; axis < 3; ++axis)
                result[axis] += Dot(matrix[axis], point);
            return result;
        }
        ExactPoint Inverse(const ExactPoint &point) const
        {
            if (identity)
                return point;
            const auto delta = Subtract(point, offset);
            ExactPoint result{};
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    result[row] += matrix[col][row] * delta[col];
            return result;
        }
        std::vector<ExactPoint> Transform(const P1GeometryView &cell) const
        {
            auto result = Nodes(cell);
            if (identity)
                return result;
            for (auto &node : result)
                node = Apply(node);
            return result;
        }
    };
    RigidPose::RigidPose(std::shared_ptr<const Data> data) : _data(std::move(data)) {}
    RigidPose::RigidPose()
    {
        // All default poses share one immutable exact identity.
        static const auto identity = []
        {
            auto data = std::make_shared<Data>();
            for (int axis = 0; axis < 3; ++axis)
                data->matrix[axis][axis] = 1;
            data->identity = true;
            return std::shared_ptr<const Data>(std::move(data));
        }();
        _data = identity;
    }
    RigidPose RigidPose::At(const RigidCayleyPath &path, real lambda)
    {
        auto data = std::make_shared<Data>();
        data->matrix = RelativeRotation(path, lambda);
        const auto center = Exact(path.center), shift = Exact(path.translation);
        for (int axis = 0; axis < 3; ++axis)
            data->offset[axis] = center[axis] + Rational(lambda) * shift[axis] - Dot(data->matrix[axis], center);
        data->identity = data->IsIdentity();
        return RigidPose(std::move(data));
    }
    RigidPose RigidPose::FromQuaternion(const std::array<real, 4> &orientation, const tPoint &offset)
    {
        for (real v : orientation)
            DNDS_check_throw_info(std::isfinite(v), "nonfinite rigid orientation");
        DNDS_check_throw_info(offset.allFinite(), "nonfinite rigid offset");
        auto data = std::make_shared<Data>();
        data->matrix = QuaternionMatrix(Rational(orientation[0]), Exact(tPoint(orientation[1], orientation[2], orientation[3])));
        data->offset = Exact(offset);
        data->identity = data->IsIdentity();
        return RigidPose(std::move(data));
    }
    RigidPose RigidPose::Then(const RigidPose &after) const
    {
        if (after._data->identity)
            return *this;
        if (_data->identity)
            return after;
        auto data = std::make_shared<Data>();
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                for (int axis = 0; axis < 3; ++axis)
                    data->matrix[row][col] += after._data->matrix[row][axis] * _data->matrix[axis][col];
        data->offset = after._data->Apply(_data->offset);
        data->identity = data->IsIdentity();
        return RigidPose(std::move(data));
    }
    bool RigidPose::IsIdentity() const { return _data->identity; }
    bool RigidPose::PreservesXY() const
    {
        return _data->matrix[2][0] == 0 && _data->matrix[2][1] == 0 && _data->offset[2] == 0;
    }
    tGPoint RigidPose::Rotation() const
    {
        tGPoint result;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                result(i, j) = _data->matrix[i][j].convert_to<real>();
        return result;
    }
    std::string RigidPose::CanonicalEncoding() const
    {
        std::string result;
        for (const auto &row : _data->matrix)
            for (const auto &value : row)
                result += value.str() + '\n';
        for (const auto &value : _data->offset)
            result += value.str() + '\n';
        return result;
    }
    QueryBox RigidPose::PointBounds(const tPoint &point) const
    {
        DNDS_check_throw_info(point.allFinite(), "nonfinite posed point");
        return EnclosePoint(_data->Apply(Exact(point)));
    }
    QueryBox RigidPose::InversePointBounds(const tPoint &point) const
    {
        DNDS_check_throw_info(point.allFinite(), "nonfinite posed point");
        return EnclosePoint(_data->Inverse(Exact(point)));
    }
    QueryBox RigidPose::ReferencePointFrom(const RigidPose &source, const tPoint &point) const
    {
        DNDS_check_throw_info(point.allFinite(), "nonfinite source point");
        return EnclosePoint(_data->Inverse(source._data->Apply(Exact(point))));
    }
    bool RigidPose::PointInBall(const tPoint &point, const tPoint &center, real radius) const
    {
        DNDS_check_throw_info(point.allFinite() && center.allFinite() && std::isfinite(radius) && radius >= 0,
                              "invalid posed support point/radius");
        const auto delta = Subtract(_data->Apply(Exact(point)), Exact(center));
        return Dot(delta, delta) <= Rational(radius) * Rational(radius);
    }
    GeometryPoint RigidPose::Apply(const GeometryPoint &point) const
    {
        return GeometryPoint(std::make_shared<const GeometryPoint::Data>(_data->Apply(point._data->coordinates)));
    }
    GeometryPoint RigidPose::Inverse(const GeometryPoint &point) const
    {
        return GeometryPoint(std::make_shared<const GeometryPoint::Data>(_data->Inverse(point._data->coordinates)));
    }
    QueryBox PosedGeometryView::Bounds() const
    {
        if (_pose._data->identity)
            return _reference.Bounds();
        QueryBox result;
        result.lower.setConstant(std::numeric_limits<real>::infinity());
        result.upper.setConstant(-std::numeric_limits<real>::infinity());
        for (const auto &node : _pose._data->Transform(_reference))
        {
            const auto bounds = EnclosePoint(node);
            result.lower = result.lower.cwiseMin(bounds.lower);
            result.upper = result.upper.cwiseMax(bounds.upper);
        }
        result.Validate();
        return result;
    }
    PointCellResult PosedGeometryView::PointCell(const tPoint &worldPoint) const
    {
        DNDS_check_throw_info(worldPoint.allFinite(), "nonfinite posed query point");
        return PointCellExact(_reference, _pose._data->Inverse(Exact(worldPoint)));
    }
    PointCellResult PosedGeometryView::PointCell(const GeometryPoint &worldPoint) const
    {
        return PointCellExact(_reference, _pose._data->Inverse(worldPoint._data->coordinates));
    }
    QueryBox PosedGeometryView::NodeAverageBounds() const
    {
        return NodeAverage().Bounds();
    }
    PointCellResult PosedGeometryView::PointCellFrom(const RigidPose &source, const tPoint &point) const
    {
        DNDS_check_throw_info(point.allFinite(), "nonfinite source query point");
        return PointCellExact(_reference, _pose._data->Inverse(source._data->Apply(Exact(point))));
    }

    namespace
    {
        ClipResult ClipNodesBox(Elem::ElemType type, const std::vector<ExactPoint> &nodes, const QueryBox &box,
                                QueryStatus validated = QueryStatus::Uncertain)
        {
            box.Validate();
            const auto status = validated == QueryStatus::Uncertain ? ValidateNodes(type, nodes) : validated;
            ClipResult result{status, {}, Capabilities(type).dimension};
            if (status != QueryStatus::Inside)
                return result;
            bool contact = false;
            if (type == Elem::Line2)
            {
                Rational lower = 0, upper = 1;
                const auto delta = Subtract(nodes[1], nodes[0]);
                for (int axis = 0; axis < 3; ++axis)
                {
                    if (delta[axis] == 0)
                    {
                        if (nodes[0][axis] < Rational(box.lower[axis]) || nodes[0][axis] > Rational(box.upper[axis]))
                        {
                            result.status = QueryStatus::Outside;
                            return result;
                        }
                        continue;
                    }
                    Rational a = (Rational(box.lower[axis]) - nodes[0][axis]) / delta[axis];
                    Rational b = (Rational(box.upper[axis]) - nodes[0][axis]) / delta[axis];
                    if (a > b)
                        std::swap(a, b);
                    lower = std::max(lower, a);
                    upper = std::min(upper, b);
                }
                contact = lower <= upper;
                if (contact)
                    result.measure = SquareRoot((upper - lower) * (upper - lower) * Dot(delta, delta));
            }
            else
            {
                Polyhedron clipped = type == Elem::Tet4 ? Tetrahedron(nodes) : Polyhedron{{nodes}};
                for (const auto &plane : BoxPlanes(box))
                    clipped = Clip(clipped, plane, result.dimension);
                contact = !clipped.faces.empty();
                if (contact)
                {
                    if (type == Elem::Tet4)
                        result.measure = Enclose(Volume(clipped));
                    else
                    {
                        const auto area = AreaVector(clipped.faces.front());
                        result.measure = SquareRoot(Dot(area, area));
                    }
                }
            }
            result.status = contact ? QueryStatus::Intersects : QueryStatus::Outside;
            if (contact)
            {
                bool covered = true;
                for (unsigned code = 0; code < 8 && covered; ++code)
                {
                    tPoint corner;
                    for (unsigned axis = 0; axis < 3; ++axis)
                        corner[axis] = code & (1u << axis) ? box.upper[axis] : box.lower[axis];
                    covered = PointCellNodes(type, nodes, Exact(corner)).Contained();
                }
                if (covered)
                    result.status = QueryStatus::Covered;
            }
            return result;
        }
    }
    ClipResult P1GeometryView::ClipCellBox(const QueryBox &box) const
    {
        return ClipNodesBox(_type, Nodes(*this), box);
    }
    ClipResult PosedGeometryView::ClipCellBox(const QueryBox &box) const
    {
        return ClipNodesBox(_reference.Type(), _pose._data->Transform(_reference), box);
    }

    struct PreparedSimplex::Data
    {
        Elem::ElemType type;
        QueryStatus status;
        bool materialXY = true, worldXY = true;
        std::unique_ptr<Detail::SimplexBoxContact> contact;
        std::vector<ExactPoint> reference, posed;
        std::vector<Plane> referencePlanes;
        QueryBox bounds;
        std::shared_ptr<const RigidPose::Data> pose;
        const auto &WorldNodes() const { return posed.empty() ? reference : posed; }
        Rational WholeMeasure() const
        {
            if (type == Elem::Tet4)
                return Determinant(reference[0], reference[1], reference[2], reference[3]) / 6;
            const auto &nodes = materialXY ? reference : WorldNodes();
            Rational area = OrientXY(nodes[0], nodes[1], nodes[2]);
            if (nodes.size() == 4)
                area += OrientXY(nodes[0], nodes[2], nodes[3]);
            area /= 2;
            return area < 0 ? -area : area;
        }
        QueryStatus ClassifyXY(const ExactPoint &world) const
        {
            const auto point = pose ? pose->Inverse(world) : world;
            if (point[2] != 0)
                return QueryStatus::Outside;
            auto side = QueryStatus::Inside;
            for (const auto &plane : referencePlanes)
            {
                const auto sign = Evaluate(plane, point);
                if (sign < 0)
                    return QueryStatus::Outside;
                if (sign == 0)
                    side = QueryStatus::Boundary;
            }
            return side;
        }
    };
    struct PreparedSimplex::VertexCache::Data
    {
        struct Vertex
        {
            ExactPoint point;
            QueryBox enclosure;
        };
        using Vertices = std::map<std::array<real, 3>, Vertex>;
        // Pin each pose while its vertex table is in use.
        std::map<std::shared_ptr<const void>, Vertices> byPose;
    };
    PreparedSimplex::VertexCache::VertexCache() : _data(std::make_unique<Data>()) {}
    PreparedSimplex::VertexCache::~VertexCache() = default;

    PreparedSimplex::PreparedSimplex(P1GeometryView reference, const RigidPose *pose, VertexCache *cache)
    {
        auto data = std::make_shared<Data>();
        data->type = reference.Type();
        data->reference = Nodes(reference);
        data->status = ValidateNodes(data->type, data->reference);
        if (pose)
            data->pose = pose->_data;
        data->materialXY = InXY(data->reference);
        if (!data->pose || data->pose->identity)
        {
            data->worldXY = data->materialXY;
            data->bounds = reference.Bounds();
            if (data->type == Elem::Tet4 || (data->type == Elem::Tri3 && !data->worldXY))
            {
                data->contact = std::make_unique<Detail::SimplexBoxContact>();
                for (index i = 0; i < reference.Coordinates().cols(); ++i)
                    data->contact->vertices[i] = reference.Coordinates().col(i);
            }
        }
        else
        {
            data->posed.reserve(data->reference.size());
            data->bounds.lower.setConstant(std::numeric_limits<real>::infinity());
            data->bounds.upper.setConstant(-std::numeric_limits<real>::infinity());
            auto *vertices = cache ? &cache->_data->byPose[data->pose] : nullptr;
            const auto coordinates = reference.Coordinates();
            for (size_t i = 0; i < data->reference.size(); ++i)
            {
                QueryBox enclosure;
                if (vertices)
                {
                    const std::array<real, 3> key{coordinates(0, i), coordinates(1, i), coordinates(2, i)};
                    auto it = vertices->lower_bound(key);
                    if (it == vertices->end() || it->first != key)
                    {
                        auto point = data->pose->Apply(data->reference[i]);
                        const auto bounds = EnclosePoint(point);
                        it = vertices->emplace_hint(it, key, VertexCache::Data::Vertex{std::move(point), bounds});
                    }
                    data->posed.push_back(it->second.point);
                    enclosure = it->second.enclosure;
                }
                else
                {
                    data->posed.push_back(data->pose->Apply(data->reference[i]));
                    enclosure = EnclosePoint(data->posed.back());
                }
                data->worldXY &= data->posed.back()[2] == 0;
                data->bounds.lower = data->bounds.lower.cwiseMin(enclosure.lower);
                data->bounds.upper = data->bounds.upper.cwiseMax(enclosure.upper);
            }
            data->bounds.Validate();
        }
        if (data->status == QueryStatus::Inside && (data->type == Elem::Tri3 || data->type == Elem::Quad4 || data->type == Elem::Tet4))
        {
            const int dimension = data->type == Elem::Tet4 ? 3 : 2;
            if (dimension == 3 || data->materialXY)
                data->referencePlanes = SimplexPlanes(data->reference, dimension);
        }
        _data = std::move(data);
    }
    QueryStatus PreparedSimplex::ValidateGeometry() const { return _data->status; }
    QueryBox PreparedSimplex::Bounds() const { return _data->bounds; }
    QueryStatus PreparedSimplex::ClassifyPoint(const GeometryPoint &point) const
    {
        if (_data->status == QueryStatus::Inside && _data->materialXY &&
            (_data->type == Elem::Tri3 || _data->type == Elem::Quad4))
            return _data->ClassifyXY(point._data->coordinates);
        if (_data->type == Elem::Tet4 && _data->status == QueryStatus::Inside && _data->contact &&
            std::fegetround() == FE_TONEAREST && GradualUnderflow())
        {
            tPoint x;
            for (int d = 0; d < 3; ++d)
            {
                x[d] = point._data->coordinates[d].convert_to<real>();
                if (!std::isfinite(x[d]) || Rational(x[d]) != point._data->coordinates[d])
                    return PointCell(point).status;
            }
            return _data->contact->ClassifyTetrahedron(x);
        }
        return PointCell(point).status;
    }
    PointCellResult PreparedSimplex::PointCell(const tPoint &point) const
    {
        DNDS_check_throw_info(point.allFinite(), "nonfinite prepared simplex query point");
        const auto exact = Exact(point);
        return PointCellNodes(_data->type, _data->reference, _data->pose ? _data->pose->Inverse(exact) : exact, _data->status);
    }
    PointCellResult PreparedSimplex::PointCell(const GeometryPoint &point) const
    {
        const auto &exact = point._data->coordinates;
        return PointCellNodes(_data->type, _data->reference, _data->pose ? _data->pose->Inverse(exact) : exact, _data->status);
    }
    bool PreparedSimplex::HasBoxContact(const QueryBox &box) const
    {
        if (_data->status == QueryStatus::Inside)
        {
            box.Validate();
            if ((_data->bounds.lower.array() > box.upper.array()).any() ||
                (_data->bounds.upper.array() < box.lower.array()).any())
                return false;
            if ((_data->bounds.lower.array() >= box.lower.array()).all() &&
                (_data->bounds.upper.array() <= box.upper.array()).all())
                return true;
            if (_data->contact && (box.upper.array() > box.lower.array()).all() &&
                std::fegetround() == FE_TONEAREST && GradualUnderflow())
                return _data->contact->Intersects(box, _data->type == Elem::Tet4);
        }
        if (_data->status != QueryStatus::Inside || !_data->worldXY ||
            (_data->type != Elem::Tri3 && _data->type != Elem::Quad4))
            return ClipCellBox(box).HasContact();
        box.Validate();
        if (box.lower[2] > 0 || box.upper[2] < 0)
            return false;
        // Separating axes of a convex polygon and an axis-aligned box.
        // The rounded bounds alone cannot certify contact on a box axis.
        const auto &nodes = _data->WorldNodes();
        const auto lower = Exact(box.lower), upper = Exact(box.upper);
        for (int axis = 0; axis < 2; ++axis)
        {
            bool below = true, above = true;
            for (const auto &node : nodes)
            {
                below &= node[axis] < lower[axis];
                above &= node[axis] > upper[axis];
            }
            if (above || below)
                return false;
        }
        const bool ccw = OrientXY(nodes[0], nodes[1], nodes[2]) > 0;
        for (size_t edge = 0; edge < nodes.size(); ++edge)
        {
            const auto &a = nodes[edge], &b = nodes[(edge + 1) % nodes.size()];
            const auto &x = ((b[1] < a[1]) == ccw) ? upper[0] : lower[0];
            const auto &y = ((b[0] > a[0]) == ccw) ? upper[1] : lower[1];
            const auto side = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
            if (ccw ? side < 0 : side > 0)
                return false;
        }
        return true;
    }
    ClipResult PreparedSimplex::ClipCellBox(const QueryBox &box) const
    {
        return ClipNodesBox(_data->type, _data->WorldNodes(), box, _data->status);
    }

    struct PlanarCoverIndex::Data
    {
        static constexpr size_t absent = std::numeric_limits<size_t>::max();
        struct Edge
        {
            QueryBox bounds;
            size_t opposite = absent;
        };
        struct Cell
        {
            std::shared_ptr<const PreparedSimplex::Data> geometry;
            std::array<Edge, 4> edges;
            uint64_t stamp = 0;
        };
        std::vector<Cell> cells;
        uint64_t stamp = 0;
    };

    PlanarCoverIndex::PlanarCoverIndex(const std::vector<std::optional<PreparedSimplex>> &cells)
        : _data(std::make_unique<Data>())
    {
        _data->cells.resize(cells.size());
        std::map<const void *, size_t, std::less<>> poses;
        std::map<std::pair<size_t, std::array<real, 2>>, size_t> vertices;
        std::vector<QueryBox> vertexBounds;
        struct Occurrence
        {
            size_t row, edge;
            bool forward, paired = false;
        };
        std::map<std::pair<size_t, size_t>, Occurrence> edges;
        for (size_t row = 0; row < cells.size(); ++row)
        {
            if (!cells[row])
                continue;
            const auto &geometry = *cells[row]->_data;
            if (geometry.status != QueryStatus::Inside || !geometry.worldXY || !geometry.materialXY ||
                (geometry.type != Elem::Tri3 && geometry.type != Elem::Quad4))
                continue;
            auto &cell = _data->cells[row];
            cell.geometry = cells[row]->_data;
            const auto pose = poses.try_emplace(geometry.pose.get(), poses.size()).first->second;
            // Reference coordinates are the exact binary input. Matching the
            // pose publication as well makes a shared endpoint exact in world space.
            std::array<size_t, 4> ids{};
            const auto count = geometry.reference.size();
            for (size_t i = 0; i < count; ++i)
            {
                const auto &p = geometry.reference[i];
                const std::array<real, 2> xy{p[0].convert_to<real>(), p[1].convert_to<real>()};
                const auto [it, inserted] = vertices.try_emplace(std::make_pair(pose, xy), vertices.size());
                ids[i] = it->second;
                if (inserted)
                    vertexBounds.push_back(EnclosePoint(geometry.WorldNodes()[i]));
            }
            const bool ccw = OrientXY(geometry.reference[0], geometry.reference[1], geometry.reference[2]) > 0;
            for (size_t i = 0; i < count; ++i)
            {
                const size_t a = ids[i], b = ids[(i + 1) % count];
                auto &edge = cell.edges[i];
                edge.bounds.lower = vertexBounds[a].lower.cwiseMin(vertexBounds[b].lower);
                edge.bounds.upper = vertexBounds[a].upper.cwiseMax(vertexBounds[b].upper);
                const bool forward = (a < b) == ccw;
                const auto [it, inserted] = edges.try_emplace(std::minmax(a, b), Occurrence{row, i, forward});
                // Any one opposite pair cancels. Additional copies remain
                // residual edges, so duplicates and nonmanifold data are safe.
                auto &other = it->second;
                if (!inserted && !other.paired && forward != other.forward)
                {
                    edge.opposite = other.row;
                    _data->cells[other.row].edges[other.edge].opposite = row;
                    other.paired = true;
                }
            }
        }
    }
    PlanarCoverIndex::~PlanarCoverIndex() = default;

    namespace
    {
        // The two box axes and the segment normal are a complete separating
        // set. Equality counts as contact, including a single box corner.
        bool SegmentMeetsBoxXY(const ExactPoint &a, const ExactPoint &b, const QueryBox &box)
        {
            const auto lower = Exact(box.lower), upper = Exact(box.upper);
            for (int axis = 0; axis < 2; ++axis)
                if (std::max(a[axis], b[axis]) < lower[axis] || std::min(a[axis], b[axis]) > upper[axis])
                    return false;
            const auto dx = b[0] - a[0], dy = b[1] - a[1];
            const auto &loX = dy > 0 ? upper[0] : lower[0];
            const auto &loY = dx < 0 ? upper[1] : lower[1];
            const auto &hiX = dy > 0 ? lower[0] : upper[0];
            const auto &hiY = dx < 0 ? lower[1] : upper[1];
            return dx * (loY - a[1]) - dy * (loX - a[0]) <= 0 &&
                   dx * (hiY - a[1]) - dy * (hiX - a[0]) >= 0;
        }
    }

    QueryStatus PlanarCoverIndex::Classify(const std::vector<size_t> &rows, const QueryBox &box)
    {
        box.Validate();
        DNDS_check_throw_info(box.lower[2] == 0 && box.upper[2] == 0 && box.lower[0] < box.upper[0] &&
                                  box.lower[1] < box.upper[1],
                              "planar coverage needs a positive-area XY box");
        if (++_data->stamp == 0)
        {
            for (auto &cell : _data->cells)
                cell.stamp = 0;
            ++_data->stamp;
        }
        for (const auto row : rows)
        {
            auto &cell = _data->cells.at(row);
            if (!cell.geometry || cell.stamp == _data->stamp)
                return QueryStatus::Uncertain;
            cell.stamp = _data->stamp;
        }
        for (const auto row : rows)
        {
            const auto &cell = _data->cells[row];
            for (size_t i = 0; i < cell.geometry->reference.size(); ++i)
            {
                const auto &edge = cell.edges[i];
                if (edge.opposite != Data::absent && _data->cells[edge.opposite].stamp == _data->stamp)
                    continue;
                const auto &nodes = cell.geometry->WorldNodes();
                if ((edge.bounds.lower.array() <= box.upper.array()).all() &&
                    (box.lower.array() <= edge.bounds.upper.array()).all() &&
                    SegmentMeetsBoxXY(nodes[i], nodes[(i + 1) % nodes.size()], box))
                    return QueryStatus::Uncertain;
            }
        }
        // No uncancelled edge meets the box. The sum of polygon winding
        // numbers is constant there off the edges. A strict interior witness
        // of multiplicity one gives a single cover, zero gives an empty box.
        const tPoint probe = (box.lower * .5 + box.upper * .5).cwiseMax(box.lower).cwiseMin(box.upper);
        const auto exact = Exact(probe);
        unsigned count = 0;
        for (const auto row : rows)
        {
            const auto &g = *_data->cells[row].geometry;
            if ((probe.array() < g.bounds.lower.array()).any() || (probe.array() > g.bounds.upper.array()).any())
                continue;
            const auto status = g.ClassifyXY(exact);
            if (status == QueryStatus::Outside)
                continue;
            if (status == QueryStatus::Boundary || ++count > 1)
                return QueryStatus::Uncertain;
        }
        return count == 1 ? QueryStatus::Covered : QueryStatus::Outside;
    }

    UnionCoverResult CertifySimplexUnionBox(const std::vector<PreparedSimplex> &cells,
                                            const QueryBox &box, int dimension, size_t maxPieces)
    {
        box.Validate();
        DNDS_check_throw_info((dimension == 2 || dimension == 3) && maxPieces > 0, "invalid union coverage dimension/resource bound");
        for (int axis = 0; axis < dimension; ++axis)
            DNDS_check_throw_info(box.upper[axis] > box.lower[axis], "union cover needs a positive-measure box");
        if (dimension == 2)
            DNDS_check_throw_info(box.lower[2] == 0 && box.upper[2] == 0, "2D union cover uses the XY plane");
        UnionCoverResult result{QueryStatus::Outside, 0, 1};
        const bool common = !cells.empty() && cells.front()._data->pose &&
                            std::all_of(cells.begin(), cells.end(), [&](const auto &cell)
                                        { return cell._data->pose == cells.front()._data->pose && (dimension == 3 || cell._data->materialXY); });
        struct PreparedCell
        {
            const PreparedSimplex::Data *geometry;
            bool material;
            Polyhedron clipped;
            QueryBox bounds;
            mutable std::vector<Plane> worldPlanes;
            const auto &SeparationNodes() const { return material ? geometry->reference : geometry->WorldNodes(); }
            const auto &ClipPlanes() const
            {
                if (!geometry->pose)
                    return geometry->referencePlanes;
                if (worldPlanes.empty())
                    worldPlanes = SimplexPlanes(geometry->WorldNodes(), geometry->type == Elem::Tet4 ? 3 : 2);
                return worldPlanes;
            }
            const auto &SeparationPlanes() const { return material ? geometry->referencePlanes : ClipPlanes(); }
        };
        bool planar = dimension == 2, needsClipping = false;
        for (const auto &cell : cells)
        {
            ++result.processedCells;
            const auto &geometry = *cell._data;
            if (!(dimension == 2 ? geometry.type == Elem::Tri3 || geometry.type == Elem::Quad4 : geometry.type == Elem::Tet4))
            {
                result.status = QueryStatus::Unsupported;
                return result;
            }
            if (dimension == 2 && !geometry.worldXY)
            {
                result.status = QueryStatus::Unsupported;
                return result;
            }
            const auto status = geometry.status;
            if (status != QueryStatus::Inside)
            {
                result.status = status;
                return result;
            }
            planar &= geometry.materialXY;
            if (planar)
                needsClipping |= (geometry.bounds.lower.array() < box.lower.array()).any() ||
                                 (geometry.bounds.upper.array() > box.upper.array()).any();
        }
        if (dimension == 3 && std::fegetround() == FE_TONEAREST && GradualUnderflow())
        {
            std::vector<const Detail::SimplexBoxContact *> represented;
            represented.reserve(cells.size());
            for (const auto &cell : cells)
                if (const auto *contact = cell._data->contact.get())
                    represented.push_back(contact);
            if (represented.size() == cells.size())
            {
                // A residual boundary contact requires the full union proof.
                // In particular do not conflate closed tangency with a hole.
                const auto status = Detail::SimplexBoxContact::InteriorCover(represented, box);
                if (status != QueryStatus::Uncertain)
                {
                    result.status = status;
                    return result;
                }
            }
        }
        // At a moving outer contour, a single uncovered corner can disprove
        // coverage before constructing any rational clipping vertices. Four
        // covered corners alone say nothing about gaps in the interior.
        if (planar && needsClipping)
            for (unsigned code = 0; code < 4; ++code)
            {
                const tPoint corner{code & 1 ? box.upper[0] : box.lower[0], code & 2 ? box.upper[1] : box.lower[1], 0};
                const auto exact = Exact(corner);
                const auto contains = [&](const PreparedSimplex &cell)
                {
                    const auto &g = *cell._data;
                    return (g.bounds.lower.array() <= corner.array()).all() && (corner.array() <= g.bounds.upper.array()).all() &&
                           g.ClassifyXY(exact) != QueryStatus::Outside;
                };
                if (std::none_of(cells.begin(), cells.end(), contains))
                    return result;
            }
        std::vector<PreparedCell> prepared;
        prepared.reserve(cells.size());
        Rational total = 0, target = 1;
        for (int axis = 0; axis < dimension; ++axis)
            target *= Rational(box.upper[axis]) - Rational(box.lower[axis]);
        const auto boxPlanes = BoxPlanes(box, dimension);
        for (const auto &cell : cells)
        {
            const auto &geometry = *cell._data;
            // Only full union queries need a mutable polyhedron.
            auto clipped = dimension == 2 ? Polyhedron{{geometry.WorldNodes()}} : Tetrahedron(geometry.WorldNodes());
            bool complete = true;
            for (int axis = 0; axis < dimension; ++axis)
            {
                if (geometry.bounds.lower[axis] < box.lower[axis])
                {
                    clipped = Clip(clipped, boxPlanes[size_t(2 * axis)], dimension);
                    ++result.boxPlaneClips;
                    complete = false;
                }
                if (geometry.bounds.upper[axis] > box.upper[axis])
                {
                    clipped = Clip(clipped, boxPlanes[size_t(2 * axis + 1)], dimension);
                    ++result.boxPlaneClips;
                    complete = false;
                }
            }
            result.wholeContainedCells += complete;
            const auto measure = complete ? geometry.WholeMeasure() : Measure(clipped, dimension);
            if (measure == 0)
                continue;
            total += measure;
            QueryBox bounds = geometry.bounds;
            if (!complete)
            {
                bounds.lower.setConstant(std::numeric_limits<real>::infinity());
                bounds.upper.setConstant(-std::numeric_limits<real>::infinity());
                for (const auto &face : clipped.faces)
                    for (const auto &point : face)
                    {
                        const auto enclosure = EnclosePoint(point);
                        bounds.lower = bounds.lower.cwiseMin(enclosure.lower);
                        bounds.upper = bounds.upper.cwiseMax(enclosure.upper);
                    }
            }
            prepared.push_back({&geometry, common, std::move(clipped), bounds, {}});
        }
        // Subadditivity proves absence even for overlapping support.
        if (total < target)
            return result;
        if (total == target)
        {
            std::vector<size_t> order(prepared.size());
            for (size_t i = 0; i < order.size(); ++i)
                order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b)
                      { return prepared[a].bounds.lower[0] < prepared[b].bounds.lower[0]; });
            bool disjoint = true;
            for (size_t i = 0; i < order.size() && disjoint; ++i)
                for (size_t j = i + 1; j < order.size(); ++j)
                {
                    const auto &a = prepared[order[i]], &b = prepared[order[j]];
                    ++result.boxPairTests;
                    if (b.bounds.lower[0] >= a.bounds.upper[0])
                        break;
                    bool separated = false;
                    for (int axis = 1; axis < dimension; ++axis)
                        separated |= a.bounds.upper[axis] <= b.bounds.lower[axis] || b.bounds.upper[axis] <= a.bounds.lower[axis];
                    if (separated)
                        continue;
                    result.materialFramePairs += bool(a.material);
                    // A whole simplex lies in the nonpositive halfspace
                    // of this face while the other lies in the nonnegative
                    // halfspace. Their intersection has zero volume even
                    // when they share the face. This exact filter avoids
                    // constructing rational intersection vertices. Face
                    // normals need not be a complete SAT family in 3D:
                    // unresolved pairs still use the original clip test.
                    const auto faceSeparates = [&](const PreparedCell &one, const PreparedCell &other)
                    {
                        for (const auto &plane : one.SeparationPlanes())
                        {
                            ++result.separationTests;
                            const auto &otherNodes = other.SeparationNodes();
                            if (std::all_of(otherNodes.begin(), otherNodes.end(), [&](const auto &point)
                                            { return Evaluate(plane, point) <= 0; }))
                                return true;
                        }
                        return false;
                    };
                    if (faceSeparates(a, b) || faceSeparates(b, a))
                    {
                        ++result.planeSeparatedPairs;
                        continue;
                    }
                    ++result.overlapTests;
                    auto intersection = a.clipped;
                    for (const auto &plane : b.ClipPlanes())
                    {
                        intersection = Clip(intersection, plane, dimension);
                        if (intersection.faces.empty())
                            break;
                    }
                    if (PositiveMeasure(intersection, dimension))
                    {
                        disjoint = false;
                        break;
                    }
                }
            if (disjoint)
            {
                result.status = QueryStatus::Covered;
                result.partitionCertificate = true;
                return result;
            }
        }
        // Duplicates and positive overlap require the generic union path.
        // Reuse prepared exact halfspaces; do not rebuild posed nodes.
        std::vector<Polyhedron> remaining{BoxPolyhedron(box, dimension)};
        for (const auto &cell : prepared)
        {
            ++result.processedCells;
            std::vector<Polyhedron> outside;
            for (const auto &piece : remaining)
            {
                auto inside = piece;
                for (const auto &plane : cell.ClipPlanes())
                {
                    auto rejected = Clip(inside, Negate(plane), dimension);
                    if (PositiveMeasure(rejected, dimension))
                    {
                        if (outside.size() == maxPieces)
                        {
                            result.status = QueryStatus::Uncertain;
                            return result;
                        }
                        outside.push_back(std::move(rejected));
                    }
                    inside = Clip(inside, plane, dimension);
                    if (!PositiveMeasure(inside, dimension))
                        break;
                }
            }
            result.peakPieces = std::max(result.peakPieces, outside.size());
            remaining = std::move(outside);
            if (remaining.empty())
            {
                result.status = QueryStatus::Covered;
                return result;
            }
        }
        return result;
    }
    UnionCoverResult CertifySimplexUnionBox(const std::vector<P1GeometryView> &cells,
                                            const QueryBox &box, int dimension, size_t maxPieces)
    {
        std::vector<PreparedSimplex> prepared;
        prepared.reserve(cells.size());
        for (const auto &cell : cells)
            prepared.push_back(PreparedSimplex::Prepare(cell));
        return CertifySimplexUnionBox(prepared, box, dimension, maxPieces);
    }
    UnionCoverResult CertifySimplexUnionBox(const std::vector<PosedGeometryView> &cells,
                                            const QueryBox &box, int dimension, size_t maxPieces)
    {
        std::vector<PreparedSimplex> prepared;
        prepared.reserve(cells.size());
        for (const auto &cell : cells)
            prepared.push_back(PreparedSimplex::Prepare(cell));
        return CertifySimplexUnionBox(prepared, box, dimension, maxPieces);
    }

    namespace
    {
        bool MappedVolumeType(Elem::ElemType type)
        {
            return Capabilities(type).preparation == P1Backend::Mapped;
        }
        std::array<Rational, 8> MappedWeights(Elem::ElemType type, ExactPoint p, bool collapsedPyramid)
        {
            std::array<Rational, 8> weights{};
            const auto standard = Elem::GetStandardCoord(type);
            if (type == Elem::Hex8)
                for (int node = 0; node < 8; ++node)
                {
                    weights[node] = Rational(1) / 8;
                    for (int axis = 0; axis < 3; ++axis)
                        weights[node] *= 1 + Rational(standard(axis, node)) * p[axis];
                }
            else if (type == Elem::Prism6)
            {
                const std::array<Rational, 3> triangle{1 - p[0] - p[1], p[0], p[1]};
                for (int node = 0; node < 6; ++node)
                    weights[node] = triangle[node % 3] * (1 + Rational(standard(2, node)) * p[2]) / 2;
            }
            else
            {
                DNDS_check_throw_info(type == Elem::Pyramid5, "unsupported exact mapped volume");
                if (!collapsedPyramid)
                {
                    if (p[2] == 1)
                    {
                        weights[4] = 1;
                        return weights;
                    }
                    p[0] /= 1 - p[2];
                    p[1] /= 1 - p[2];
                }
                for (int node = 0; node < 4; ++node)
                    weights[node] = (1 - p[2]) * (1 + Rational(standard(0, node)) * p[0]) *
                                    (1 + Rational(standard(1, node)) * p[1]) / 4;
                weights[4] = p[2];
            }
            return weights;
        }
        ExactPoint MappedPoint(const std::vector<ExactPoint> &nodes, Elem::ElemType type,
                               const ExactPoint &reference, bool collapsedPyramid = false)
        {
            const auto weights = MappedWeights(type, reference, collapsedPyramid);
            ExactPoint point{};
            for (size_t node = 0; node < nodes.size(); ++node)
                for (int axis = 0; axis < 3; ++axis)
                    point[axis] += weights[node] * nodes[node][axis];
            return point;
        }
        ExactMatrix MappedJacobian(const std::vector<ExactPoint> &nodes, Elem::ElemType type, const ExactPoint &p)
        {
            const auto standard = Elem::GetStandardCoord(type);
            std::array<ExactPoint, 8> derivatives{};
            if (type == Elem::Hex8)
                for (int node = 0; node < 8; ++node)
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        derivatives[node][axis] = Rational(standard(axis, node)) / 8;
                        for (int other = 0; other < 3; ++other)
                            if (other != axis)
                                derivatives[node][axis] *= 1 + Rational(standard(other, node)) * p[other];
                    }
            else if (type == Elem::Prism6)
            {
                const std::array<Rational, 3> triangle{1 - p[0] - p[1], p[0], p[1]};
                for (int node = 0; node < 6; ++node)
                {
                    const auto cap = (1 + Rational(standard(2, node)) * p[2]) / 2;
                    derivatives[node][0] = (node % 3 == 0 ? -cap : node % 3 == 1 ? cap
                                                                                 : Rational(0));
                    derivatives[node][1] = (node % 3 == 0 ? -cap : node % 3 == 2 ? cap
                                                                                 : Rational(0));
                    derivatives[node][2] = triangle[node % 3] * Rational(standard(2, node)) / 2;
                }
            }
            else
            {
                // Registry coordinates x=(1-z)u,y=(1-z)v. The derivatives
                // below are with respect to x,y,z, not the collapsed chart.
                DNDS_check_throw_info(type == Elem::Pyramid5 && p[2] != 1, "pyramid apex has no unique Jacobian");
                const Rational u = p[0] / (1 - p[2]), v = p[1] / (1 - p[2]);
                for (int node = 0; node < 4; ++node)
                {
                    const Rational sx = standard(0, node), sy = standard(1, node);
                    derivatives[node][0] = sx * (1 + sy * v) / 4;
                    derivatives[node][1] = sy * (1 + sx * u) / 4;
                    derivatives[node][2] = (sx * sy * u * v - 1) / 4;
                }
                derivatives[4][2] = 1;
            }
            ExactMatrix jacobian{};
            for (int physical = 0; physical < 3; ++physical)
                for (int reference = 0; reference < 3; ++reference)
                    for (size_t node = 0; node < nodes.size(); ++node)
                        jacobian[physical][reference] += nodes[node][physical] * derivatives[node][reference];
            return jacobian;
        }
        bool MappedReferenceContains(Elem::ElemType type, const ExactPoint &p, bool strict = false)
        {
            const auto between = [&](const Rational &x, const Rational &lower, const Rational &upper)
            { return strict ? x > lower && x < upper : x >= lower && x <= upper; };
            if (type == Elem::Hex8)
            {
                for (const auto &coordinate : p)
                    if (!between(coordinate, -1, 1))
                        return false;
                return true;
            }
            if (type == Elem::Prism6)
                return between(p[0], 0, 1) && between(p[1], 0, 1) &&
                       (strict ? p[0] + p[1] < 1 : p[0] + p[1] <= 1) && between(p[2], -1, 1);
            return type == Elem::Pyramid5 && between(p[2], 0, 1) &&
                   between(p[0], p[2] - 1, 1 - p[2]) && between(p[1], p[2] - 1, 1 - p[2]);
        }
        bool MappedReferenceBallInside(Elem::ElemType type, const ExactPoint &p, const Rational &radius)
        {
            for (unsigned corner = 0; corner < 8; ++corner)
            {
                auto q = p;
                for (unsigned axis = 0; axis < 3; ++axis)
                    q[axis] += (corner & (1u << axis)) ? radius : -radius;
                if (!MappedReferenceContains(type, q, true))
                    return false;
            }
            return true;
        }
        PointCellResult MappedPointResult(Elem::ElemType type, const ExactPoint &center, const Rational &radius)
        {
            PointCellResult result;
            result.status = MappedReferenceContains(type, center, true) ? QueryStatus::Inside : QueryStatus::Boundary;
            result.count = Capabilities(type).nodes;
            for (int axis = 0; axis < 3; ++axis)
            {
                result.reference[axis] = center[axis].convert_to<real>();
                result.referenceBounds[axis] = {Enclose(center[axis] - radius).lower, Enclose(center[axis] + radius).upper};
            }
            if (radius == 0)
            {
                const auto weights = MappedWeights(type, center, false);
                for (int node = 0; node < result.count; ++node)
                    result.weights[node] = Enclose(weights[node]);
                return result;
            }
            const auto standard = Elem::GetStandardCoord(type);
            const auto factor = [&](int axis, int sign)
            { return std::array<Rational, 2>{1 + sign * center[axis] - radius, 1 + sign * center[axis] + radius}; };
            for (int node = 0; node < result.count; ++node)
            {
                Rational lower = 1, upper = 1;
                if (type == Elem::Hex8)
                {
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const auto bound = factor(axis, int(standard(axis, node)));
                        lower *= bound[0];
                        upper *= bound[1];
                    }
                    lower /= 8;
                    upper /= 8;
                }
                else if (type == Elem::Prism6)
                {
                    lower = node % 3 == 0 ? 1 - center[0] - center[1] - 2 * radius : center[node % 3 - 1] - radius;
                    upper = node % 3 == 0 ? 1 - center[0] - center[1] + 2 * radius : center[node % 3 - 1] + radius;
                    const auto bound = factor(2, int(standard(2, node)));
                    lower *= bound[0] / 2;
                    upper *= bound[1] / 2;
                }
                else if (node == 4)
                {
                    lower = center[2] - radius;
                    upper = center[2] + radius;
                }
                else
                {
                    const Rational t = 1 - center[2];
                    for (int axis = 0; axis < 2; ++axis)
                    {
                        const Rational value = t + Rational(standard(axis, node)) * center[axis];
                        lower *= value - 2 * radius;
                        upper *= value + 2 * radius;
                    }
                    lower /= 4 * (t + radius);
                    upper /= 4 * (t - radius);
                }
                result.weights[node] = {Enclose(std::max(Rational(0), lower)).lower, Enclose(std::min(Rational(1), upper)).upper};
            }
            return result;
        }
    }
    struct MappedP1Geometry::Data
    {
        Elem::ElemType type;
        std::vector<ExactPoint> nodes;
        QueryBox bounds;
        MappedP1Certificate certificate;
        ExactMatrix inverse{};
        ExactPoint anchor{}, anchorImage{};
        Rational kappa = 0;
        std::optional<Rational> prismTaper;

        // For homothetic triangular end faces, the two tangential
        // derivatives scale by (1 + taper*z) about z = 0. Require exact
        // equality on both edges, including every zero component.
        std::optional<Rational> HomotheticTaper() const
        {
            std::optional<Rational> ratio;
            for (int edge : {1, 2})
                for (int d = 0; d < 3; ++d)
                {
                    const Rational a = nodes[edge][d] - nodes[0][d];
                    const Rational b = nodes[edge + 3][d] - nodes[3][d];
                    if (!ratio && a != 0)
                        ratio = b / a;
                    if (ratio ? b != a * *ratio : b != 0)
                        return {};
                }
            if (!ratio || *ratio <= 0)
                return {};
            return (*ratio - 1) / (*ratio + 1);
        }
    };
    MappedP1Geometry MappedP1Geometry::Prepare(const P1GeometryView &cell, real maximumRelativeJacobianDeviation)
    {
        DNDS_check_throw_info(std::isfinite(maximumRelativeJacobianDeviation) && maximumRelativeJacobianDeviation >= 0 &&
                                  maximumRelativeJacobianDeviation < 1,
                              "invalid mapped P1 regularity budget");
        auto data = std::make_shared<Data>();
        data->type = cell.Type();
        data->nodes = Nodes(cell);
        data->bounds = cell.Bounds();
        if (!MappedVolumeType(data->type))
            return MappedP1Geometry(std::move(data));
        auto &certificate = data->certificate;
        ExactPoint reference{};
        if (data->type == Elem::Prism6)
            reference[0] = reference[1] = Rational(1) / 3;
        const auto anchor = MappedJacobian(data->nodes, data->type, reference);
        const auto determinant = Dot(anchor[0], Cross(anchor[1], anchor[2]));
        certificate.referenceJacobianDeterminant = Enclose(determinant);
        if (determinant <= 0)
        {
            certificate.status = determinant == 0 ? QueryStatus::Degenerate : QueryStatus::Inverted;
            return MappedP1Geometry(std::move(data));
        }
        const auto inverse = InverseExactMatrix(anchor);
        data->inverse = inverse;
        data->anchor = reference;
        data->anchorImage = MappedPoint(data->nodes, data->type, reference);
        const auto standard = Elem::GetStandardCoord(data->type);
        const int count = data->type == Elem::Pyramid5 ? 4 : int(data->nodes.size());
        Rational kappa = 0;
        if (data->type == Elem::Prism6)
            data->prismTaper = data->HomotheticTaper();
        // In anchor coordinates J0^-1 J - I has rows (beta*z, 0,
        // beta*(x-1/3)), (0, beta*z, beta*(y-1/3)) and zero. Its
        // maximum row sum is exactly (1 + 2/3)*abs(beta).
        if (data->prismTaper)
            kappa = 5 * boost::multiprecision::abs(*data->prismTaper) / 3;
        for (int node = 0; !data->prismTaper && node < count; ++node)
        {
            const auto jacobian = MappedJacobian(data->nodes, data->type, Exact(standard.col(node)));
            for (int row = 0; row < 3; ++row)
            {
                Rational sum = 0;
                for (int col = 0; col < 3; ++col)
                {
                    Rational value = row == col ? -1 : 0;
                    for (int axis = 0; axis < 3; ++axis)
                        value += inverse[row][axis] * jacobian[axis][col];
                    sum += value < 0 ? -value : value;
                }
                kappa = std::max(kappa, sum);
            }
        }
        // Hex Jacobians are multi-affine; prism Jacobians are affine over
        // the triangular prism; pyramid Jacobians are bilinear in collapsed
        // u,v and independent of z. Thus each interior matrix is a convex
        // combination of these matrices, and its infinity norm is bounded.
        certificate.jacobianVertices = unsigned(count);
        certificate.relativeJacobianDeviation = Enclose(kappa);
        data->kappa = kappa;
        if (kappa > Rational(maximumRelativeJacobianDeviation))
        {
            certificate.status = QueryStatus::Uncertain;
            return MappedP1Geometry(std::move(data));
        }
        const Rational gap = 1 - kappa;
        certificate.jacobianDeterminantLower = Enclose(determinant * gap * gap * gap).lower;
        Rational inverseSquared = 0;
        for (const auto &row : inverse)
            for (const auto &value : row)
                inverseSquared += value * value;
        certificate.inverseLipschitzUpper = SquareRoot(3 * inverseSquared / (gap * gap)).upper;
        certificate.status = certificate.jacobianDeterminantLower > 0 && std::isfinite(certificate.inverseLipschitzUpper) ? QueryStatus::Inside : QueryStatus::Uncertain;
        return MappedP1Geometry(std::move(data));
    }
    const MappedP1Certificate &MappedP1Geometry::Certificate() const { return _data->certificate; }
    Elem::ElemType MappedP1Geometry::Type() const { return _data->type; }
    QueryBox MappedP1Geometry::Bounds() const { return _data->bounds; }
    GeometryPoint MappedP1Geometry::ReferencePoint(const tPoint &reference) const
    {
        DNDS_check_throw_info(reference.allFinite() && MappedVolumeType(Type()), "invalid exact mapped reference query");
        const auto p = Exact(reference);
        DNDS_check_throw_info(MappedReferenceContains(Type(), p), "point outside mapped P1 reference cell");
        return GeometryPoint(std::make_shared<const GeometryPoint::Data>(MappedPoint(_data->nodes, Type(), p)));
    }
    PointCellResult MappedP1Geometry::PointCell(const GeometryPoint &point, unsigned maximumIterations, real maximumReferenceRadius) const
    {
        DNDS_check_throw_info(maximumIterations <= 64 && std::isfinite(maximumReferenceRadius) && maximumReferenceRadius >= 0,
                              "invalid mapped inverse iteration/error budget");
        PointCellResult uncertain;
        uncertain.status = Certificate().status;
        if (uncertain.status != QueryStatus::Inside)
            return uncertain;
        if (!point.InBox(Bounds()))
        {
            uncertain.status = QueryStatus::Outside;
            return uncertain;
        }
        uncertain.status = QueryStatus::Uncertain;
        const auto &query = point._data->coordinates;
        const auto standard = Elem::GetStandardCoord(Type());
        for (size_t node = 0; node < _data->nodes.size(); ++node)
            if (query == _data->nodes[node])
                return MappedPointResult(Type(), Exact(standard.col(index(node))), 0);
        auto seed = _data->anchor;
        if (_data->kappa == 0 || _data->prismTaper)
        {
            const auto delta = Subtract(query, _data->anchorImage);
            seed[2] += Dot(_data->inverse[2], delta);
            if (_data->prismTaper && (seed[2] < -1 || seed[2] > 1))
            {
                uncertain.status = QueryStatus::Outside;
                return uncertain;
            }
            // Invert the transverse scaling only after proving z is
            // inside the slab. A positive ratio guarantees positive scale.
            const Rational scale = _data->prismTaper ? 1 + *_data->prismTaper * seed[2] : Rational(1);
            for (int axis : {0, 1})
                seed[axis] += Dot(_data->inverse[axis], delta) / scale;
            if (!MappedReferenceContains(Type(), seed))
            {
                uncertain.status = QueryStatus::Outside;
                return uncertain;
            }
            return MappedPointResult(Type(), seed, 0);
        }
        for (unsigned iteration = 0; iteration <= maximumIterations; ++iteration)
        {
            uncertain.inverseIterations = iteration;
            const auto delta = Subtract(query, MappedPoint(_data->nodes, Type(), seed));
            Rational residual = 0;
            for (const auto &row : _data->inverse)
            {
                const auto value = Dot(row, delta);
                residual = std::max(residual, value < 0 ? -value : value);
            }
            const Rational radius = residual / (1 - _data->kappa);
            // G(x)=x+B(q-F(x)) is a contraction on this closed reference ball.
            // |G(seed)-seed|+k*radius<=radius proves an actual root exists.
            // A small Newton residual alone is never a containment proof.
            if (radius == 0 || (radius <= Rational(maximumReferenceRadius) && MappedReferenceBallInside(Type(), seed, radius)))
            {
                auto result = MappedPointResult(Type(), seed, radius);
                result.inverseIterations = iteration;
                return result;
            }
            if (iteration == maximumIterations || (Type() == Elem::Pyramid5 && seed[2] == 1))
                return uncertain;
            const auto inverse = InverseExactMatrix(MappedJacobian(_data->nodes, Type(), seed));
            ExactPoint step;
            for (int axis = 0; axis < 3; ++axis)
                step[axis] = Dot(inverse[axis], delta);
            bool advanced = false;
            for (unsigned damping = 0; damping <= 32; ++damping)
            {
                auto candidate = seed;
                for (int axis = 0; axis < 3; ++axis)
                    candidate[axis] += step[axis];
                if (MappedReferenceContains(Type(), candidate))
                {
                    // Retain a found exact root before rounding a proposal.
                    if (MappedPoint(_data->nodes, Type(), candidate) == query)
                    {
                        auto result = MappedPointResult(Type(), candidate, 0);
                        result.inverseIterations = iteration + 1;
                        return result;
                    }
                    tPoint approximate;
                    for (int axis = 0; axis < 3; ++axis)
                        approximate[axis] = candidate[axis].convert_to<real>();
                    if (approximate.allFinite())
                    {
                        candidate = Exact(approximate);
                        if (MappedReferenceContains(Type(), candidate) && candidate != seed)
                        {
                            seed = std::move(candidate);
                            advanced = true;
                            break;
                        }
                    }
                }
                for (auto &value : step)
                    value /= 2;
            }
            if (!advanced)
                return uncertain;
        }
        return uncertain;
    }
    namespace
    {
        MappedExclusionResult ExcludeMappedBox(Elem::ElemType type, const std::vector<ExactPoint> &nodes,
                                               const ExactMatrix &inverse, const ExactPoint &queryLower,
                                               const ExactPoint &queryUpper, MappedExclusionSettings settings)
        {
            // Affine preconditioning preserves disjointness and reduces loose
            // AABB candidates for rotated/sheared maps. Exact chart images are
            // multi-affine, so every image lies in its corner convex hull.
            std::vector<ExactPoint> transformed(nodes.size());
            for (size_t node = 0; node < nodes.size(); ++node)
                for (int axis = 0; axis < 3; ++axis)
                    transformed[node][axis] = Dot(inverse[axis], nodes[node]);
            ExactPoint lower{}, upper{};
            for (unsigned corner = 0; corner < 8; ++corner)
            {
                ExactPoint point;
                for (unsigned axis = 0; axis < 3; ++axis)
                    point[axis] = (corner & (1u << axis)) ? queryUpper[axis] : queryLower[axis];
                for (int axis = 0; axis < 3; ++axis)
                {
                    const auto value = Dot(inverse[axis], point);
                    lower[axis] = corner ? std::min(lower[axis], value) : value;
                    upper[axis] = corner ? std::max(upper[axis], value) : value;
                }
            }
            struct Box
            {
                ExactPoint lower, upper;
                unsigned depth = 0;
            };
            Box root{{-1, -1, -1}, {1, 1, 1}, 0};
            if (type == Elem::Prism6)
                root.lower[0] = root.lower[1] = 0;
            if (type == Elem::Pyramid5)
                root.lower[2] = 0;
            std::vector<Box> pending{root};
            MappedExclusionResult result;
            result.peakPendingBoxes = 1;
            while (!pending.empty())
            {
                if (result.visitedBoxes == settings.maximumBoxes)
                    return result;
                auto box = std::move(pending.back());
                pending.pop_back();
                ++result.visitedBoxes;
                result.deepestBox = std::max(result.deepestBox, box.depth);
                if (type == Elem::Prism6 && box.lower[0] + box.lower[1] > 1)
                    continue;
                ExactPoint imageLower{}, imageUpper{};
                for (unsigned corner = 0; corner < 8; ++corner)
                {
                    ExactPoint parameter;
                    for (unsigned axis = 0; axis < 3; ++axis)
                        parameter[axis] = (corner & (1u << axis)) ? box.upper[axis] : box.lower[axis];
                    const auto image = MappedPoint(transformed, type, parameter, true);
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        imageLower[axis] = corner ? std::min(imageLower[axis], image[axis]) : image[axis];
                        imageUpper[axis] = corner ? std::max(imageUpper[axis], image[axis]) : image[axis];
                    }
                }
                bool disjoint = false;
                for (int axis = 0; axis < 3; ++axis)
                    disjoint |= upper[axis] < imageLower[axis] || imageUpper[axis] < lower[axis];
                if (disjoint)
                    continue;
                if (box.depth == settings.maximumDepth)
                    return result;
                const auto axis = box.depth % 3;
                const Rational middle = (box.lower[axis] + box.upper[axis]) / 2;
                ++box.depth;
                auto high = box;
                high.lower[axis] = middle;
                box.upper[axis] = middle;
                pending.push_back(std::move(high));
                pending.push_back(std::move(box));
                result.peakPendingBoxes = std::max(result.peakPendingBoxes, pending.size());
            }
            result.status = QueryStatus::Outside;
            return result;
        }
        void ValidateExclusionSettings(MappedExclusionSettings settings)
        {
            DNDS_check_throw_info(settings.maximumDepth <= 90, "mapped exclusion depth exceeds its supported cap");
        }
    }
    MappedExclusionResult MappedP1Geometry::ExcludePoint(const GeometryPoint &point, MappedExclusionSettings settings) const
    {
        ValidateExclusionSettings(settings);
        if (Certificate().status != QueryStatus::Inside)
            return {Certificate().status};
        return ExcludeMappedBox(Type(), _data->nodes, _data->inverse, point._data->coordinates, point._data->coordinates, settings);
    }
    MappedExclusionResult MappedP1Geometry::ExcludeBox(const QueryBox &box, MappedExclusionSettings settings) const
    {
        box.Validate();
        ValidateExclusionSettings(settings);
        if (Certificate().status != QueryStatus::Inside)
            return {Certificate().status};
        return ExcludeMappedBox(Type(), _data->nodes, _data->inverse, Exact(box.lower), Exact(box.upper), settings);
    }
    QueryBox MappedP1Geometry::ParameterImageBounds(const QueryBox &parameters) const
    {
        parameters.Validate();
        DNDS_check_throw_info(MappedVolumeType(Type()), "unsupported mapped parameter enclosure");
        for (int axis = 0; axis < 3; ++axis)
        {
            const real lower = Type() == Elem::Prism6 && axis < 2 ? 0 : Type() == Elem::Pyramid5 && axis == 2 ? 0
                                                                                                              : -1;
            DNDS_check_throw_info(parameters.lower[axis] >= lower && parameters.upper[axis] <= 1,
                                  "mapped parameter box outside its chart");
        }
        if (Type() == Elem::Prism6)
            DNDS_check_throw_info(Rational(parameters.lower[0]) + Rational(parameters.lower[1]) <= 1,
                                  "mapped parameter box misses the prism reference triangle");
        std::array<Rational, 3> lower, upper;
        for (unsigned corner = 0; corner < 8; ++corner)
        {
            ExactPoint parameter;
            for (unsigned axis = 0; axis < 3; ++axis)
                parameter[axis] = Rational((corner & (1u << axis)) ? parameters.upper[axis] : parameters.lower[axis]);
            const auto point = MappedPoint(_data->nodes, Type(), parameter, true);
            for (int axis = 0; axis < 3; ++axis)
            {
                lower[axis] = corner ? std::min(lower[axis], point[axis]) : point[axis];
                upper[axis] = corner ? std::max(upper[axis], point[axis]) : point[axis];
            }
        }
        QueryBox result;
        for (int axis = 0; axis < 3; ++axis)
        {
            result.lower[axis] = Enclose(lower[axis]).lower;
            result.upper[axis] = Enclose(upper[axis]).upper;
        }
        result.Validate();
        return result;
    }

    namespace
    {
        bool ClosedBoxesDisjoint(const QueryBox &a, const QueryBox &b)
        {
            for (int axis = 0; axis < 3; ++axis)
                if (a.upper[axis] < b.lower[axis] || b.upper[axis] < a.lower[axis])
                    return true;
            return false;
        }
        std::pair<std::string, int> OrientedFaceIdentity(const std::vector<std::string> &nodes)
        {
            std::pair<std::string, int> best;
            const int count = int(nodes.size());
            for (int direction : {1, -1})
                for (int first = 0; first < count; ++first)
                {
                    std::string key = std::to_string(count) + ":";
                    for (int i = 0; i < count; ++i)
                        key += nodes[size_t((first + direction * i + count) % count)] + ";";
                    if (best.first.empty() || key < best.first)
                        best = {std::move(key), direction};
                }
            return best;
        }
    }
    PreparedP1Point PreparedP1Point::Prepare(P1GeometryView cell, const P1VolumePreparationSettings &settings)
    {
        const auto backend = cell.GetCapabilities().preparation;
        DNDS_check_throw_info(backend != P1Backend::Unsupported, "unsupported P1 point geometry");
        if (backend == P1Backend::Mapped)
            return PreparedP1Point(MappedP1Geometry::Prepare(cell, settings.maximumRelativeJacobianDeviation), settings.exclusion);
        return PreparedP1Point(PreparedSimplex::Prepare(cell));
    }

    QueryStatus PreparedP1Point::ValidateGeometry() const
    {
        if (const auto *direct = std::get_if<PreparedSimplex>(&_geometry))
            return direct->ValidateGeometry();
        return std::get<MappedP1Geometry>(_geometry).Certificate().status;
    }

    PointCellResult PreparedP1Point::PointCell(const GeometryPoint &point) const
    {
        if (const auto *direct = std::get_if<PreparedSimplex>(&_geometry))
            return direct->PointCell(point);
        return std::get<MappedP1Geometry>(_geometry).PointCell(point, _exclusion);
    }

    PointCellResult PreparedP1Point::ClassifyPoint(const GeometryPoint &point) const
    {
        if (const auto *direct = std::get_if<PreparedSimplex>(&_geometry))
        {
            PointCellResult result;
            result.status = direct->ClassifyPoint(point);
            return result;
        }
        return PointCell(point);
    }

    QueryStatus ValidateP1Geometry(P1GeometryView cell, const P1VolumePreparationSettings &settings)
    {
        if (cell.GetCapabilities().preparation == P1Backend::Mapped)
            return PreparedP1Point::Prepare(cell, settings).ValidateGeometry();
        return cell.ValidateGeometry();
    }

    std::variant<PreparedSimplex, PreparedP1Volume> PrepareP1Cover(const PosedGeometryView &cell,
                                                                   PreparedSimplex::VertexCache &cache,
                                                                   const P1VolumePreparationSettings &settings)
    {
        const auto backend = cell.Reference().GetCapabilities().preparation;
        DNDS_check_throw_info(backend != P1Backend::Unsupported, "unsupported P1 cover geometry");
        if (backend == P1Backend::Mapped)
            return PreparedP1Volume::Prepare(cell, settings);
        return PreparedSimplex::Prepare(cell, cache);
    }

    struct PreparedP1Volume::Data
    {
        struct Face
        {
            std::string identity;
            size_t hash = 0;
            int orientation = 0;
            QueryBox bounds;
            real deviation = 0;
            std::unique_ptr<Detail::SimplexBoxContact> planar;
            std::vector<ExactPoint> vertices;
            std::vector<std::array<size_t, 3>> triangles;
        };
        Elem::ElemType type;
        QueryStatus status = QueryStatus::Unsupported;
        QueryBox bounds;
        RigidPose pose;
        MappedExclusionSettings exclusion;
        std::optional<PreparedSimplex> simplex;
        std::optional<MappedP1Geometry> mapped;
        std::vector<Face> faces;
        size_t triangleCount = 0, vertexCount = 0;
    };
    void P1VolumePreparationSettings::Validate() const
    {
        DNDS_check_throw_info(std::isfinite(maximumRelativeJacobianDeviation) &&
                                  maximumRelativeJacobianDeviation >= 0 && maximumRelativeJacobianDeviation < 1 &&
                                  maximumBoundaryTriangles > 0,
                              "invalid P1 volume preparation limits");
        // Validate face settings even for Tet4, which does not need them.
        (void)NonnegativeSumUpper(faces.maximumDeviation, 0);
        DNDS_check_throw_info(faces.maximumLevel <= 30 && faces.maximumTriangles >= 4,
                              "invalid P1 volume face approximation limits");
        ValidateExclusionSettings(exclusion);
    }
    namespace
    {
        struct ReferenceFace
        {
            Elem::ElemType type;
            int count;
            std::array<int, 4> ids;
        };

        /// Winding follows the registry's reference cell. Neither coordinates
        /// nor pose can affect it. Share the exact sign test across all rows.
        std::vector<ReferenceFace> PrepareReferenceFaces(Elem::ElemType type)
        {
            std::vector<ReferenceFace> result;
            const auto standard = Elem::GetStandardCoord(type);
            ExactPoint referenceCenter{};
            for (index node = 0; node < standard.cols(); ++node)
                for (int axis = 0; axis < 3; ++axis)
                    referenceCenter[axis] += Rational(standard(axis, node)) / standard.cols();
            Elem::Element element{type};
            const std::array<int, 8> identity{0, 1, 2, 3, 4, 5, 6, 7};
            for (int faceIndex = 0; faceIndex < element.GetNumFaces(); ++faceIndex)
            {
                const auto faceType = element.ObtainFace(faceIndex).type;
                const int count = element.ObtainFace(faceIndex).GetNumNodes();
                DNDS_check_throw_info((faceType == Elem::Tri3 && count == 3) || (faceType == Elem::Quad4 && count == 4),
                                      "P1 volume registry has an unsupported boundary face");
                std::array<int, 4> ids{};
                element.ExtractFaceNodes(faceIndex, identity, ids);
                const auto a = Exact(standard.col(ids[0])), b = Exact(standard.col(ids[1])), c = Exact(standard.col(ids[2]));
                const auto sign = Dot(Cross(Subtract(b, a), Subtract(c, a)), Subtract(a, referenceCenter));
                DNDS_check_throw_info(sign != 0, "degenerate registry reference face");
                if (sign < 0)
                    std::reverse(ids.begin(), ids.begin() + count);
                result.push_back({faceType, count, ids});
            }
            return result;
        }

        const std::vector<ReferenceFace> &ReferenceFaces(Elem::ElemType type)
        {
            static const auto faces = []()
            {
                std::array<std::vector<ReferenceFace>, Elem::ElemType_NUM> table;
                for (int id = 1; id < Elem::ElemType_NUM; ++id)
                {
                    const auto element = Elem::ElemType(id);
                    if (element == Elem::Tet4 || MappedVolumeType(element))
                        table[id] = PrepareReferenceFaces(element);
                }
                return table;
            }();
            return faces.at(size_t(type));
        }
    }

    PreparedP1Volume PreparedP1Volume::Prepare(const PosedGeometryView &cell, P1VolumePreparationSettings settings)
    {
        settings.Validate();
        auto data = std::make_shared<Data>();
        data->type = cell.Reference().Type();
        data->bounds = cell.Bounds();
        data->pose = cell.Pose();
        data->exclusion = settings.exclusion;
        if (data->type == Elem::Tet4)
        {
            data->simplex = PreparedSimplex::Prepare(cell);
            data->status = data->simplex->ValidateGeometry();
        }
        else if (MappedVolumeType(data->type))
        {
            data->mapped = MappedP1Geometry::Prepare(cell.Reference(), settings.maximumRelativeJacobianDeviation);
            data->status = data->mapped->Certificate().status;
        }
        if (data->status != QueryStatus::Inside)
            return PreparedP1Volume(std::move(data));
        const auto coordinates = cell.Reference().Coordinates();
        const auto &reference = ReferenceFaces(data->type);
        data->faces.reserve(reference.size());
        for (const auto &[faceType, count, ids] : reference)
        {
            tSmallCoords faceCoordinates(3, count);
            for (int node = 0; node < count; ++node)
                faceCoordinates.col(node) = coordinates.col(ids[node]);
            const P1GeometryView face(faceType, faceCoordinates.data(), count);
            const PosedGeometryView posedFace(face, cell.Pose());
            Data::Face prepared;
            prepared.bounds = posedFace.Bounds();
            std::vector<GeometryPoint> worldNodes;
            std::vector<std::string> encoded;
            worldNodes.reserve(count);
            encoded.reserve(count);
            for (int node = 0; node < count; ++node)
            {
                worldNodes.push_back(cell.Pose().Apply(GeometryPoint::FromCoordinates(faceCoordinates.col(node))));
                encoded.push_back(worldNodes.back().CanonicalEncoding());
            }
            auto key = OrientedFaceIdentity(encoded);
            prepared.identity = std::move(key.first);
            prepared.hash = std::hash<std::string>{}(prepared.identity);
            prepared.orientation = key.second;
            const bool planar = faceType == Elem::Tri3 || face.ValidateGeometry() == QueryStatus::Inside;
            if (faceType == Elem::Tri3)
            {
                for (const auto &point : worldNodes)
                    prepared.vertices.push_back(point._data->coordinates);
                prepared.triangles.push_back({0, 1, 2});
            }
            else if (planar)
            {
                // A planar convex Quad4 has exactly the convex polygon image,
                // even when its bilinear parameterization is not affine. Its
                // physical center fan is an exact set enclosure with zero
                // error; a parameter-map deviation would over-refine it.
                const auto center = cell.Pose().Apply(face.FacePoint({0, 0, 0}));
                for (const auto &point : worldNodes)
                    prepared.vertices.push_back(point._data->coordinates);
                prepared.vertices.push_back(center._data->coordinates);
                for (size_t edge = 0; edge < 4; ++edge)
                    prepared.triangles.push_back({edge, (edge + 1) % 4, 4});
            }
            else
            {
                if (settings.maximumBoundaryTriangles - data->triangleCount < 4)
                {
                    data->status = QueryStatus::Uncertain;
                    data->faces.clear();
                    data->triangleCount = 0;
                    data->vertexCount = 0;
                    return PreparedP1Volume(std::move(data));
                }
                auto faceSettings = settings.faces;
                faceSettings.maximumTriangles = std::min(faceSettings.maximumTriangles, settings.maximumBoundaryTriangles - data->triangleCount);
                const auto approximation = QuadFaceApproximation::Prepare(posedFace, faceSettings);
                if (approximation.Certificate().status != QueryStatus::Inside)
                {
                    data->status = approximation.Certificate().status;
                    data->faces.clear();
                    data->triangleCount = 0;
                    data->vertexCount = 0;
                    return PreparedP1Volume(std::move(data));
                }
                prepared.deviation = approximation.Certificate().parameterDeviation.upper;
                prepared.vertices.reserve(approximation.Vertices().size());
                for (const auto &point : approximation.Vertices())
                    prepared.vertices.push_back(point._data->coordinates);
                prepared.triangles.reserve(approximation.Triangles().size());
                for (const auto &triangle : approximation.Triangles())
                    prepared.triangles.push_back({size_t(triangle[0]), size_t(triangle[1]), size_t(triangle[2])});
            }
            if (data->pose.IsIdentity() && planar)
            {
                prepared.planar = std::make_unique<Detail::SimplexBoxContact>();
                for (int node = 0; node < count; ++node)
                    prepared.planar->vertices[node] = faceCoordinates.col(node);
            }
            if (prepared.triangles.size() > settings.maximumBoundaryTriangles - data->triangleCount)
            {
                data->status = QueryStatus::Uncertain;
                data->faces.clear();
                data->triangleCount = 0;
                data->vertexCount = 0;
                return PreparedP1Volume(std::move(data));
            }
            data->triangleCount += prepared.triangles.size();
            data->vertexCount += prepared.vertices.size();
            data->faces.push_back(std::move(prepared));
        }
        return PreparedP1Volume(std::move(data));
    }
    QueryStatus PreparedP1Volume::ValidateGeometry() const { return _data->status; }
    Elem::ElemType PreparedP1Volume::Type() const { return _data->type; }
    QueryBox PreparedP1Volume::Bounds() const { return _data->bounds; }
    size_t PreparedP1Volume::BoundaryTriangleCount() const { return _data->triangleCount; }
    size_t PreparedP1Volume::BoundaryVertexCount() const { return _data->vertexCount; }
    PointCellResult PreparedP1Volume::PointCell(const GeometryPoint &point) const
    {
        PointCellResult result;
        result.status = ValidateGeometry();
        if (result.status != QueryStatus::Inside)
            return result;
        if (_data->simplex)
            return _data->simplex->PointCell(point);
        const auto reference = _data->pose.Inverse(point);
        return _data->mapped->PointCell(reference, _data->exclusion);
    }
    MappedExclusionResult PreparedP1Volume::ExcludeBox(const QueryBox &box) const
    {
        box.Validate();
        if (ValidateGeometry() != QueryStatus::Inside)
            return {ValidateGeometry()};
        if (_data->simplex)
            return {_data->simplex->ClipCellBox(box).status};
        if (ClosedBoxesDisjoint(Bounds(), box))
            return {QueryStatus::Outside};
        ExactPoint center;
        for (int axis = 0; axis < 3; ++axis)
            center[axis] = (Rational(box.lower[axis]) + Rational(box.upper[axis])) / 2;
        const GeometryPoint witness(std::make_shared<const GeometryPoint::Data>(std::move(center)));
        if (_data->mapped->PointCell(_data->pose.Inverse(witness)).Contained())
        {
            MappedExclusionResult result{QueryStatus::Intersects};
            result.pointTests = 1;
            return result;
        }
        ExactPoint lower{}, upper{};
        for (unsigned corner = 0; corner < 8; ++corner)
        {
            tPoint point;
            for (unsigned axis = 0; axis < 3; ++axis)
                point[axis] = (corner & (1u << axis)) ? box.upper[axis] : box.lower[axis];
            const auto reference = _data->pose.Inverse(GeometryPoint::FromCoordinates(point));
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto &value = reference._data->coordinates[axis];
                lower[axis] = corner ? std::min(lower[axis], value) : value;
                upper[axis] = corner ? std::max(upper[axis], value) : value;
            }
        }
        QueryBox enclosure;
        for (int axis = 0; axis < 3; ++axis)
        {
            enclosure.lower[axis] = Enclose(lower[axis]).lower;
            enclosure.upper[axis] = Enclose(upper[axis]).upper;
        }
        auto result = _data->mapped->ExcludeBox(enclosure, _data->exclusion);
        result.pointTests = 1;
        return result;
    }
    P1VolumeCoverResult PreparedP1Volume::CertifyUnionBox(const std::vector<PreparedP1Volume> &cells,
                                                          const QueryBox &box, size_t maximumCells, unsigned maximumProbes)
    {
        box.Validate();
        DNDS_check_throw_info(maximumCells > 0 && maximumProbes <= 9, "invalid P1 patch coverage limits");
        for (int axis = 0; axis < 3; ++axis)
            DNDS_check_throw_info(box.upper[axis] > box.lower[axis], "P1 volume coverage requires a positive-volume box");
        P1VolumeCoverResult result;
        result.inputCells = cells.size();
        if (cells.size() > maximumCells)
            return result;
        struct Occurrences
        {
            size_t positive = 0, negative = 0;
            const Data::Face *face = nullptr;
        };
        // A patch is short-lived, but a prepared face can participate in
        // hundreds of patches. Probe a flat, half-empty table and traverse
        // the distinct faces in input order. Only exact original cyclic
        // node strings authorize cancellation, even on a hash collision.
        std::vector<Occurrences> faces;
        bool candidate = false;
        for (const auto &cell : cells)
        {
            if (cell.ValidateGeometry() != QueryStatus::Inside)
            {
                result.status = cell.ValidateGeometry();
                return result;
            }
            candidate = candidate || !ClosedBoxesDisjoint(cell.Bounds(), box);
            result.inputFaces += cell._data->faces.size();
        }
        if (!candidate)
        {
            result.status = QueryStatus::Outside;
            return result;
        }
        DNDS_check_throw_info(result.inputFaces <= (std::vector<size_t>().max_size() - 1) / 2, "P1 patch face table overflow");
        std::vector<size_t> slots(result.inputFaces * 2 + 1);
        faces.reserve(result.inputFaces);
        for (const auto &cell : cells)
            for (const auto &face : cell._data->faces)
            {
                size_t slot = face.hash % slots.size();
                while (slots[slot])
                {
                    const auto *other = faces[slots[slot] - 1].face;
                    if (other->hash == face.hash && other->identity == face.identity)
                        break;
                    if (++slot == slots.size())
                        slot = 0;
                }
                if (!slots[slot])
                {
                    faces.push_back({0, 0, &face});
                    slots[slot] = faces.size();
                }
                auto &counts = faces[slots[slot] - 1];
                if (face.orientation > 0)
                    ++counts.positive;
                else
                    ++counts.negative;
                if (face.deviation < counts.face->deviation)
                    counts.face = &face;
            }
        for (const auto &counts : faces)
        {
            result.cancelledFacePairs += std::min(counts.positive, counts.negative);
            if (counts.positive == counts.negative)
                continue;
            ++result.residualFaces;
        }
        for (const auto &counts : faces)
        {
            if (counts.positive == counts.negative)
                continue;
            const auto &face = *counts.face;
            result.maximumBoundaryDeviation = std::max(result.maximumBoundaryDeviation, face.deviation);
            // The original bilinear image is in the convex nodal bounds.
            // A broad rejection here needs no approximation padding at all.
            if (ClosedBoxesDisjoint(face.bounds, box))
                continue;
            if (face.planar && std::fegetround() == FE_TONEAREST && GradualUnderflow())
            {
                const unsigned nodes = face.vertices.size() == 3 ? 3 : 4;
                if (face.planar->IntersectsPlanarFace(box, nodes, result.testedTriangles))
                    return result;
                continue;
            }
            const auto expanded = box.Expanded(face.deviation);
            const auto planes = BoxPlanes(expanded);
            for (const auto &triangle : face.triangles)
            {
                ++result.testedTriangles;
                Polygon clipped{face.vertices[triangle[0]], face.vertices[triangle[1]], face.vertices[triangle[2]]};
                for (const auto &plane : planes)
                {
                    clipped = ClipPolygon(clipped, plane);
                    if (clipped.empty())
                        break;
                }
                // A closed contact is unresolved. It cannot become coverage
                // even if its area is zero or a numerical distance is small.
                if (!clipped.empty())
                    return result;
            }
        }
        for (unsigned probe = 0; probe < maximumProbes; ++probe)
        {
            ExactPoint coordinates;
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                const Rational lower = box.lower[axis], upper = box.upper[axis];
                coordinates[axis] = (lower + upper) / 2;
                if (probe)
                    coordinates[axis] += ((probe - 1) & (1u << axis)) ? (upper - lower) / 4 : (lower - upper) / 4;
            }
            const auto enclosure = EnclosePoint(coordinates);
            const GeometryPoint point(std::make_shared<const GeometryPoint::Data>(std::move(coordinates)));
            for (size_t cell = 0; cell < cells.size(); ++cell)
            {
                if (ClosedBoxesDisjoint(enclosure, cells[cell].Bounds()) || !point.InBox(cells[cell].Bounds()))
                    continue;
                ++result.pointTests;
                PointCellResult located;
                if (const auto &simplex = cells[cell]._data->simplex)
                    located.status = simplex->ClassifyPoint(point);
                else
                    located = cells[cell].PointCell(point);
                result.exclusionBoxes += located.exclusionBoxes;
                if (located.Contained())
                {
                    result.status = QueryStatus::Covered;
                    result.witnessCell = index(cell);
                    result.witnessProbe = probe;
                    return result;
                }
            }
        }
        return result;
    }

    bool AffineBoxesWithinDistance(const QueryBox &a, const QueryBox &b,
                                   const tGPoint &axes, real scale, int dimension, real radius)
    {
        a.Validate();
        b.Validate();
        DNDS_check_throw_info((dimension == 2 || dimension == 3) && axes.allFinite() &&
                                  std::isfinite(scale) && scale > 0 && std::isfinite(radius) && radius >= 0,
                              "invalid affine box-distance input");
        bool touching = true;
        for (int axis = 0; axis < dimension; ++axis)
            touching &= a.lower[axis] <= b.upper[axis] && b.lower[axis] <= a.upper[axis];
        if (touching)
            return true;
        // Cheap outward interval filter for the common unit frame. Include
        // exact threshold contacts; uncertain arithmetic falls through below.
        if (scale == 1 && (axes.array() == tGPoint::Identity().array()).all())
        {
            const real infinity = std::numeric_limits<real>::infinity();
            const auto down = [&](real x)
            { return std::max(real(0), std::nextafter(x, -infinity)); };
            const auto up = [&](real x)
            { return std::nextafter(x, infinity); };
            real lower = 0, upper = 0;
            for (int axis = 0; axis < dimension; ++axis)
            {
                const real delta = std::max({real(0), a.lower[axis] - b.upper[axis], b.lower[axis] - a.upper[axis]});
                const real lo = down(delta), hi = up(delta);
                lower = down(lower + down(lo * lo));
                upper = up(upper + up(hi * hi));
            }
            if (lower > up(radius * radius))
                return false;
            if (upper < down(radius * radius))
                return true;
        }
        std::array<Rational, 3> lo{}, hi{};
        std::array<std::array<Rational, 3>, 3> metric{};
        for (int i = 0; i < dimension; ++i)
        {
            lo[i] = Rational(a.lower[i]) - Rational(b.upper[i]);
            hi[i] = Rational(a.upper[i]) - Rational(b.lower[i]);
            for (int j = 0; j < dimension; ++j)
                for (int row = 0; row < dimension; ++row)
                    metric[i][j] += Rational(axes(row, i)) * Rational(axes(row, j));
        }
        const Rational determinant = dimension == 2 ? metric[0][0] * metric[1][1] - metric[0][1] * metric[1][0] : metric[0][0] * (metric[1][1] * metric[2][2] - metric[1][2] * metric[2][1]) - metric[0][1] * (metric[1][0] * metric[2][2] - metric[1][2] * metric[2][0]) + metric[0][2] * (metric[1][0] * metric[2][1] - metric[1][1] * metric[2][0]);
        DNDS_check_throw_info(determinant > 0, "affine box-distance axes are singular");
        const Rational threshold = Rational(radius) * Rational(radius) / (Rational(scale) * Rational(scale));
        // The difference of the parameter boxes is [lo,hi]. Minimize its
        // positive-definite quadratic metric by enumerating free/lower/upper
        // coordinates: at most 3^3 small exact systems, independent of height.
        const unsigned combinations = dimension == 2 ? 9 : 27;
        for (unsigned code = 0; code < combinations; ++code)
        {
            unsigned state = code;
            std::array<Rational, 3> x{};
            std::array<int, 3> free{};
            int count = 0;
            for (int i = 0; i < dimension; ++i, state /= 3)
                if (state % 3 == 0)
                    free[count++] = i;
                else
                    x[i] = state % 3 == 1 ? lo[i] : hi[i];
            std::array<std::array<Rational, 4>, 3> system{};
            for (int i = 0; i < count; ++i)
            {
                for (int j = 0; j < count; ++j)
                    system[i][j] = metric[free[i]][free[j]];
                for (int j = 0; j < dimension; ++j)
                    system[i][count] -= metric[free[i]][j] * x[j];
            }
            for (int i = 0; i < count; ++i)
            {
                const Rational pivot = system[i][i];
                DNDS_assert(pivot > 0);
                for (int j = i; j <= count; ++j)
                    system[i][j] /= pivot;
                for (int row = 0; row < count; ++row)
                    if (row != i)
                    {
                        const Rational factor = system[row][i];
                        for (int j = i; j <= count; ++j)
                            system[row][j] -= factor * system[i][j];
                    }
            }
            for (int i = 0; i < count; ++i)
                x[free[i]] = system[i][count];
            bool feasible = true;
            for (int i = 0; i < dimension; ++i)
                feasible &= x[i] >= lo[i] && x[i] <= hi[i];
            if (!feasible)
                continue;
            Rational value = 0;
            for (int i = 0; i < dimension; ++i)
                for (int j = 0; j < dimension; ++j)
                    value += x[i] * metric[i][j] * x[j];
            if (value <= threshold)
                return true;
        }
        return false;
    }

    ScalarInterval InterpolateScalar(const PointCellResult &location, const real *values,
                                     const real *nodeErrors, int count, real cellInterpolationError, real *nominal)
    {
        DNDS_check_throw_info(location.Contained() && count == location.count && count > 0 && count <= 8 && values && nodeErrors &&
                                  cellInterpolationError >= 0 && std::isfinite(cellInterpolationError),
                              "invalid certified interpolation input");
        Rational lower = -Rational(cellInterpolationError), upper = Rational(cellInterpolationError);
        Rational nominalValue = 0;
        for (int node = 0; node < count; ++node)
        {
            const auto weights = location.weights[size_t(node)];
            DNDS_check_throw_info(std::isfinite(values[node]) && std::isfinite(nodeErrors[node]) && nodeErrors[node] >= 0 &&
                                      std::isfinite(weights.lower) && std::isfinite(weights.upper) && weights.lower <= weights.upper,
                                  "invalid nodal value/error enclosure");
            const Rational a = Rational(values[node]) - Rational(nodeErrors[node]), b = Rational(values[node]) + Rational(nodeErrors[node]);
            const std::array<Rational, 4> products{Rational(weights.lower) * a, Rational(weights.lower) * b,
                                                   Rational(weights.upper) * a, Rational(weights.upper) * b};
            lower += *std::min_element(products.begin(), products.end());
            upper += *std::max_element(products.begin(), products.end());
            if (nominal)
                nominalValue += (Rational(weights.lower) + Rational(weights.upper)) * Rational(values[node]) / 2;
        }
        if (nominal)
        {
            *nominal = nominalValue.convert_to<real>();
            DNDS_check_throw_info(std::isfinite(*nominal), "nonfinite nominal interpolation");
        }
        return {Enclose(lower).lower, Enclose(upper).upper};
    }
}
