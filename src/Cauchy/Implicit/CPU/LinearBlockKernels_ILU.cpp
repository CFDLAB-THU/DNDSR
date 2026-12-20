#include "Cauchy/Implicit/CPU/LinearBlockKernels.hpp"
#include "Cauchy/Implicit/CPU/LinearBlockKernels_Impl.hpp"
namespace DNDS::Cauchy::CPU
{
    void FillLinearFactor(LinearDiagonalRows diagonal, OffDiagonalView blocks, Algebra::BlockMatrixView<real> factor,
                          Runtime::ArrayView<const LocalIndex, Runtime::AccessBoundsChecks, Runtime::CSRRows> sourceBlocks,
                          index components, bool fullDiagonal, bool rowMajorBlocks)
    {
        WithLinearMatrixRows(diagonal, rowMajorBlocks, [&](auto rows)
                             {
            const auto d = Algebra::MakeEigenRowMatrices(rows, components, fullDiagonal ? components : 1, Runtime::Device::Host(), rowMajorBlocks);
            blocks.WithBlocks([&](const auto &values)
                              { FillILUBlocks(d, values, factor, sourceBlocks, fullDiagonal); }); });
    }
}
