#pragma once
#include "Cauchy/Discretization/FiniteVolume.hpp"

namespace DNDS::Cauchy
{
    struct InterfacePhysics;
    struct InterfaceMetric;
    /// One directed, mean-state face sample. All geometry and grid speeds
    /// use the receiver frame. The donor mean and increment use donor axes.
    struct InterfaceLinearization
    {
        Vector3 normal;
        real measure;
        Vector3 grid;
        Geom::tGPoint donorToReceiver;

        InterfaceMetric Metric() const;
        static InterfacePhysics Parameters(const FiniteVolume &, bool roeDissipation);

        template <int N>
        struct Blocks
        {
            using Matrix = Eigen::Matrix<real, N, N>;
            Matrix diagonal = Matrix::Zero(), other = Matrix::Zero();
        };

        /// Same approximation as an internal row. The compressible
        /// diagonal omits the centered own-state term which cancels
        /// over all faces. The acoustic/diffusive radii are frozen.
        template <int N>
        Blocks<N> Evaluate(const FiniteVolume &fv, const std::array<real, N> &left,
                           std::array<real, N> right, real scale, real convection, real diffusion,
                           bool roeDissipation) const;

        /// Frozen compressible donor derivative in schema order, including
        /// mixture pressure derivatives and all transported scalar rows.
        void CompressibleDonor(PointEvaluator &evaluator, int independent, const std::vector<real> &donor,
                               real scale, real radius, Eigen::MatrixXd &block) const;
    };
}
