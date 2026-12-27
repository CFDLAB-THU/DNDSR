#pragma once

#include "Cauchy/Config/SimulationConfig.hpp"
#include "Solver/StateFAS.hpp"

namespace DNDS::Cauchy
{
    /// Configuration admission and FAS execution use exactly the same inherited
    /// counts. The last level has one smoother with the sum of both counts.
    inline Multigrid::FASCycleSettings LevelSweeps(const PolynomialMultigridSettings &control)
    {
        Multigrid::FASCycleSettings sweeps{control.preSmooth, control.postSmooth, control.coarseSmooth, control.updateComponents};
        sweeps.preSmoothByLevel.assign(size_t(control.levels), control.preSmooth);
        sweeps.postSmoothByLevel.assign(size_t(control.levels), control.postSmooth);
        for (const auto &[name, level] : control.coarseLevelSettings)
        {
            const index number = name == "1" ? 1 : 2;
            if (number < control.levels)
            {
                if (level.preSmooth >= 0)
                    sweeps.preSmoothByLevel[number] = level.preSmooth;
                if (level.postSmooth >= 0)
                    sweeps.postSmoothByLevel[number] = level.postSmooth;
            }
            else if (number == control.levels)
                sweeps.coarseSmooth = (level.preSmooth < 0 ? control.coarseSmooth : level.preSmooth) +
                                      (level.postSmooth < 0 ? 0 : level.postSmooth);
        }
        return sweeps;
    }

    /// The only mutable linear controls. All members change them in one
    /// simulation transaction, including on ranks outside domain zero.
    inline bool SameLinearLimits(const ImplicitLinearSettings &a, const ImplicitLinearSettings &b)
    {
        return a.iterations == b.iterations && a.relativeTolerance == b.relativeTolerance &&
               a.absoluteTolerance == b.absoluteTolerance;
    }

    /// Copy only the mutable subset into the prepared configuration. Retain
    /// explicit smoother overrides even when a caller supplied a partial copy.
    void CopyLiveImplicitControls(ImplicitSettings &dest, const ImplicitSettings &source);

    /// The schedule includes inherited coarse settings. It excludes mesh data,
    /// physical coefficients and per-domain nonlinear convergence decisions.
    /// Return an empty string on agreement or the first mismatched field.
    std::string ImplicitScheduleMismatch(const ImplicitSettings &reference, const ImplicitSettings &candidate);
}
