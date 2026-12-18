#pragma once

#include "CartesianPolynomialFixture.hpp"

namespace CartesianWBAPTest
{
    namespace P = CartesianPolynomialTest;
    namespace F = P::F;
    namespace G = P::G;
    namespace R = P::R;
    namespace T = P::T;
    using I = DNDS::index;

    F::ReconstructionCapabilities Capabilities();
    F::ReconstructionSettings Settings(int degree);
    R::Device TestDevice();
    template <int dim>
    void Fill(const T::C::CartesianCellSpace<dim> &, F::FVField &, int degree);
    /// Independent binomial substitution and rational scalar WBAP, including
    /// physical vector reflection and the caller's characteristic matrices.
    template <int dim>
    Eigen::MatrixXd Limit(const T::C::CartesianCellSpace<dim> &, const F::ReconstructionSettings &,
                          const F::FVField &, int order, const std::vector<int> &mirrorZones,
                          const std::vector<I> &vectorStarts, const F::FaceCharacteristicTransform * = nullptr,
                          const R::Array<double> *indicator = nullptr, double threshold = .5);
    void SetOwned(F::FVField &, const Eigen::MatrixXd &);
    void FillTransform(F::FaceCharacteristicTransform &);
}
