#pragma once

#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/MPI/MPI.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace DNDS::Geom::NativeSmoothingDetail
{
    /// Mesh-local state for the restart-5 smoother. All vectors remain
    /// independent. A depth of zero excludes local interpolation and unchanged
    /// meshes from every Krylov product, regardless of their membership.
    template <class Field>
    struct SmoothingKrylov
    {
        Field rhs, solution, temporary, preconditionedRhs;
        std::array<Field, 6> basis;
        MatrixXR h;
        real scale = 0, beta = 0;
        int columns = 0;
        bool done = false, breakdown = false, finalCheck = false;
        int inputBasis = -1;
        bool active = false;
        Field &Input() { return inputBasis < 0 ? solution : basis.at(size_t(inputBasis)); }
        bool Active() const { return active; }
    };

    /// Match GMRES_LeftPreconditioned's modified Gram-Schmidt and true
    /// residual check after breakdown. MeshGroup has agreed each member's
    /// options. Only members maintain a small dense problem. A control-wide
    /// decision drives each product, even on ranks with no local systems.
    template <class Product, class Batch>
    void Solve(Batch &batch)
    {
        const auto &control = batch.control;
        auto local = [&](auto op)
        {
            MPI::LocalStage(control, [&]
                            {
                for (auto ref:batch.members)
                    if (ref.get().Depth()) op(ref.get()); });
        };
        std::vector<real> values;
        auto sum = [&](auto evaluate)
        {
            // Keep inactive and nonmember slots neutral after a prior reduction.
            std::fill(values.begin(), values.end(), 0);
            local([&](auto &lane)
                  {
                if(lane.active) values[lane.slot]=evaluate(lane); });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<real>{values.data(), values.size()}, control.comm);
        };
        auto product = [&](int column)
        {
            int any = 0;
            for (auto ref : batch.members)
            {
                auto &lane = ref.get();
                lane.active = lane.Depth() && !lane.done && (column < 0 || !lane.breakdown);
                lane.inputBasis = column;
                any |= lane.active;
            }
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(any, control.comm))
                return false;
            Product::Run(batch);
            return true;
        };
        MPI::LocalStage(control, [&]
                        { values.resize(batch.slots.size()); });
        local([](auto &lane)
              {
            const auto rows=lane.rhs.values.RowCount();
            lane.temporary.Init(rows);
            lane.preconditionedRhs.Init(rows);
            for (auto &v:lane.basis) v.Init(rows);
            lane.Precondition(lane.rhs,lane.preconditionedRhs);
            lane.h.setZero(6,5);
            lane.active=true; });
        sum([](auto &l)
            { return l.preconditionedRhs.DotLocal(l.preconditionedRhs); });
        local([&](auto &l)
              { l.scale = std::sqrt(values[l.slot]); });
        for (index restart = 0; product(-1); ++restart)
        {
            sum([](auto &l)
                {
                auto &v=l.basis[0];
                l.Precondition(l.temporary,v);
                v.addTo(l.preconditionedRhs,-1);
                return v.DotLocal(v); });
            local([&](auto &l)
                  {
                if(!l.active) return;
                l.beta=std::sqrt(values[l.slot]);
                l.done=l.finalCheck || l.beta<l.scale*l.Tolerance() || l.beta<verySmallReal || restart>=l.Restarts();
                if(l.done) return;
                l.h.setZero();
                l.columns=0;
                l.basis[0]*=-1/l.beta; });
            for (int j = 0; j < 5 && product(j); ++j)
            {
                sum([&](auto &l)
                    {
                    auto &v=l.basis[j+1];
                    l.Precondition(l.temporary,v);
                    return v.DotLocal(v); });
                local([&](auto &l)
                      { if(l.active) l.h(j+1,j)=std::sqrt(values[l.slot]); });
                for (int i = 0; i <= j; ++i)
                {
                    sum([&](auto &l)
                        { return l.basis[j + 1].DotLocal(l.basis[i]); });
                    local([&](auto &l)
                          {
                        if(!l.active) return;
                        l.h(i,j)=values[l.slot];
                        l.basis[j+1].addTo(l.basis[i],-l.h(i,j)); });
                }
                sum([&](auto &l)
                    { return l.basis[j + 1].DotLocal(l.basis[j + 1]); });
                local([&](auto &l)
                      {
                    if(!l.active) return;
                    const real norm=l.h(j+1,j);
                    l.h(j+1,j)=std::sqrt(values[l.slot]);
                    l.columns=j+1;
                    l.breakdown=l.h(j+1,j)<=std::max(norm*1e-14,verySmallReal);
                    if(!l.breakdown) l.basis[j+1]*=1/l.h(j+1,j); });
            }
            local([](auto &l)
                  {
                if(l.done) return;
                const auto k=l.columns;
                VectorXR b=VectorXR::Zero(k+1);
                b[0]=l.beta;
                MatrixXR part=l.h.topLeftCorner(k+1,k), y;
                DNDS_check_throw_info(k && part.allFinite(),"invalid smoothing Krylov coefficients");
                const auto rank=HardEigen::EigenLeastSquareSolve(part,b,y);
                for(int i=0;i<k;++i) l.solution.addTo(l.basis[i],y(i));
                l.finalCheck=l.breakdown || rank<part.cols(); });
        }
    }
}
